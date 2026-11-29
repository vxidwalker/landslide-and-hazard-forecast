"""
Regional climate inputs for the time-series / seasonal-forecast models.

One source family for training AND live use, so the model sees the same kind
of numbers in both:

  NASA POWER   monthly (training, 2001-2020 normals) and daily (live, ~3-day
               latency) precipitation PRECTOTCORR (mm/day; MERRA-2
               reanalysis, bias-corrected with satellite + gauge data) and
               root-zone soil wetness GWETROOT (0-1, MERRA-2, satellite-
               assimilated). Point API = the 0.5 x 0.625 deg grid cell holding
               the point; the regional API returns those same cells.
  Open-Meteo   the last 3 days POWER has not published yet, plus the daily
               precipitation forecast (up to 16 days); many locations per call.
  OpenWeather  5-day / 3-hour forecast (free 2.5 API) for single regions the
               user opens: it replaces Open-Meteo for the days it covers.

Everything is cached in data/cache/climate.db: monthly history forever,
recent/forecast data for a few hours.
"""
import json
import logging
import math
import sqlite3
import threading
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import requests

from ..core.config import config

logger = logging.getLogger(__name__)

POWER_BASE = "https://power.larc.nasa.gov/api/temporal"
OPEN_METEO = "https://api.open-meteo.com/v1/forecast"
UA = {"User-Agent": "lews-landslide-research/1.0"}
FILL = -900.0  # POWER uses -999 for "no value"
POWER_PARAMS = "PRECTOTCORR,GWETROOT"
TTL_RECENT_S = 6 * 3600
TTL_FORECAST_S = 3 * 3600


class _Cache:
    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.execute("CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT, ts REAL)")

    def _conn(self):
        return sqlite3.connect(self.path, timeout=30)

    def get(self, key: str, max_age_s: Optional[float] = None):
        with self._lock, self._conn() as c:
            r = c.execute("SELECT v, ts FROM kv WHERE k = ?", (key,)).fetchone()
        if not r or (max_age_s is not None and time.time() - r[1] > max_age_s):
            return None
        return json.loads(r[0])

    def put(self, key: str, value) -> None:
        with self._lock, self._conn() as c:
            c.execute("INSERT OR REPLACE INTO kv VALUES (?, ?, ?)", (key, json.dumps(value), time.time()))


_cache = _Cache(Path(config.CACHE_DIR) / "climate.db")

# One in-flight fetch per cache key: a region the user opens and the background
# live-map refresh often want the same POWER tile at the same moment.
_inflight: Dict[str, threading.Lock] = {}
_inflight_guard = threading.Lock()


def _key_lock(key: str) -> threading.Lock:
    with _inflight_guard:
        return _inflight.setdefault(key, threading.Lock())


def _get(url: str, params: Dict, timeout: float = 60, tries: int = 3) -> requests.Response:
    last = None
    for i in range(tries):
        try:
            r = requests.get(url, params=params, headers=UA, timeout=timeout)
            if r.status_code == 429 or r.status_code >= 500:
                last = RuntimeError(f"HTTP {r.status_code}: {r.text[:160]}")
                time.sleep(2 * (i + 1))
                continue
            r.raise_for_status()
            return r
        except requests.RequestException as e:
            last = e
            time.sleep(2 * (i + 1))
    raise RuntimeError(f"{url} failed: {last}")


def _clean(v) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) and f > FILL else None


def _key_pt(lat: float, lon: float) -> str:
    return f"{lat:.3f},{lon:.3f}"


# --------------------------------------------------------------------------- NASA POWER
def power_monthly(lat: float, lon: float, start_year: int, end_year: int) -> Dict[str, Dict[str, Optional[float]]]:
    """{'YYYYMM': {'precip': mm/day, 'wet_root': 0-1}} for every month (annual '13' rows dropped)."""
    key = f"power_m|{_key_pt(lat, lon)}|{start_year}|{end_year}"
    hit = _cache.get(key)
    if hit is not None:
        return hit
    r = _get(f"{POWER_BASE}/monthly/point",
             {"parameters": POWER_PARAMS, "community": "AG", "latitude": round(lat, 4),
              "longitude": round(lon, 4), "start": start_year, "end": end_year, "format": "JSON"})
    p = r.json()["properties"]["parameter"]
    out = {}
    for ym, v in p["PRECTOTCORR"].items():
        if ym.endswith("13"):
            continue
        out[ym] = {"precip": _clean(v), "wet_root": _clean(p["GWETROOT"].get(ym))}
    _cache.put(key, out)
    return out


def power_monthly_tile(lat0: int, lon0: int, start_year: int, end_year: int, size: int = 10) -> List[Dict]:
    """
    Monthly values of every POWER grid cell in a size x size degree tile:
    [{'lat', 'lon', 'months': {'YYYYMM': {'precip', 'wet_root'}}}].
    Build-time only and NOT cached here (~4 MB per tile): the caller keeps
    just the cells it needs.
    """
    params = _regional_params(lat0, lon0, size)
    params.update({"start": start_year, "end": end_year})
    cells = _regional_merge(f"{POWER_BASE}/monthly/regional", params)
    return [{"lat": la, "lon": lo,
             "months": {ym: {"precip": v.get("PRECTOTCORR"), "wet_root": v.get("GWETROOT")}
                        for ym, v in series.items() if not ym.endswith("13")}}
            for (la, lo), series in cells.items()]


def _regional_params(lat0: float, lon0: float, size: int) -> Dict:
    return {"community": "AG", "format": "JSON",
            "latitude-min": max(-90, lat0), "latitude-max": min(90, lat0 + size),
            "longitude-min": max(-180, lon0), "longitude-max": min(180, lon0 + size)}


def _regional_merge(url: str, params: Dict) -> Dict[Tuple[float, float], Dict[str, Dict[str, Optional[float]]]]:
    """The regional API takes ONE parameter per request: fetch each, merge by grid cell and time step."""
    cells: Dict[Tuple[float, float], Dict[str, Dict[str, Optional[float]]]] = {}
    for name in POWER_PARAMS.split(","):
        r = _get(url, {**params, "parameters": name}, timeout=180)
        for f in r.json().get("features", []):
            lon, lat = f["geometry"]["coordinates"][:2]
            series = cells.setdefault((round(lat, 4), round(lon, 4)), {})
            for t, v in f["properties"]["parameter"][name].items():
                series.setdefault(t, {})[name] = _clean(v)
    return cells


def _daily_from_parameter(p: Dict) -> Dict[str, Dict[str, Optional[float]]]:
    return {d: {"precip": _clean(v), "wet_root": _clean(p["GWETROOT"].get(d))}
            for d, v in p["PRECTOTCORR"].items()}


def power_daily_point(lat: float, lon: float, start: date, end: date) -> Dict[str, Dict[str, Optional[float]]]:
    """{'YYYYMMDD': {...}}; days POWER has not published yet are None."""
    key = f"power_d|{_key_pt(lat, lon)}"          # one entry per point, overwritten
    rng = f"{start:%Y%m%d}-{end:%Y%m%d}"
    hit = _cache.get(key, TTL_RECENT_S)
    if hit is not None and hit.get("range") == rng:
        return hit["days"]
    r = _get(f"{POWER_BASE}/daily/point",
             {"parameters": POWER_PARAMS, "community": "AG", "latitude": round(lat, 4),
              "longitude": round(lon, 4), "start": f"{start:%Y%m%d}", "end": f"{end:%Y%m%d}", "format": "JSON"})
    out = _daily_from_parameter(r.json()["properties"]["parameter"])
    _cache.put(key, {"range": rng, "days": out})
    return out


def power_daily_tile(lat0: int, lon0: int, start: date, end: date, size: int = 10) -> List[Dict]:
    """
    Every POWER grid cell in the [lat0, lat0+size] x [lon0, lon0+size] box:
    [{'lat', 'lon', 'days': {'YYYYMMDD': {...}}}].
    """
    key = f"power_t|{lat0}|{lon0}|{size}"          # one entry per tile, overwritten
    rng = f"{start:%Y%m%d}-{end:%Y%m%d}"
    with _key_lock(key):                            # a concurrent caller waits and reuses this fetch
        hit = _cache.get(key, TTL_RECENT_S)
        if hit is not None and hit.get("range") == rng:
            return hit["cells"]
        params = _regional_params(lat0, lon0, size)
        params.update({"start": f"{start:%Y%m%d}", "end": f"{end:%Y%m%d}"})
        cells = _regional_merge(f"{POWER_BASE}/daily/regional", params)
        out = [{"lat": la, "lon": lo,
                "days": {d: {"precip": v.get("PRECTOTCORR"), "wet_root": v.get("GWETROOT")} for d, v in series.items()}}
               for (la, lo), series in cells.items()]
        _cache.put(key, {"range": rng, "cells": out})
        return out


# --------------------------------------------------------------------------- Open-Meteo
def open_meteo_daily(points: List[Tuple[float, float]], past_days: int, forecast_days: int,
                     chunk: int = 50) -> List[Dict[str, Optional[float]]]:
    """Daily precipitation_sum (mm) per point: [{'YYYY-MM-DD': mm}], past + forecast."""
    out: List[Optional[Dict]] = [None] * len(points)
    todo = []
    for i, (la, lo) in enumerate(points):
        hit = _cache.get(f"om|{_key_pt(la, lo)}|{past_days}|{forecast_days}", TTL_FORECAST_S)
        if hit is not None:
            out[i] = hit
        else:
            todo.append(i)
    for s in range(0, len(todo), chunk):
        idx = todo[s:s + chunk]
        r = _get(OPEN_METEO, {
            "latitude": ",".join(f"{points[i][0]:.4f}" for i in idx),
            "longitude": ",".join(f"{points[i][1]:.4f}" for i in idx),
            "daily": "precipitation_sum", "past_days": past_days, "forecast_days": forecast_days,
            "timezone": "UTC"})
        js = r.json()
        js = js if isinstance(js, list) else [js]
        for i, loc in zip(idx, js):
            d = loc.get("daily", {})
            series = {t: _clean(v) for t, v in zip(d.get("time", []), d.get("precipitation_sum", []))}
            out[i] = series
            _cache.put(f"om|{_key_pt(*points[i])}|{past_days}|{forecast_days}", series)
    return [o or {} for o in out]


# --------------------------------------------------------------------------- OpenWeather
def openweather_5day(lat: float, lon: float) -> Optional[Dict]:
    """
    Daily rain totals (mm) from OpenWeather's free 5-day / 3-hour forecast,
    plus current conditions: {'days': {'YYYY-MM-DD': mm}, 'current': {...}}.
    None when no key is configured or the call fails.
    """
    key_api = config.OPENWEATHER_API_KEY
    if not key_api:
        return None
    key = f"ow5|{_key_pt(lat, lon)}"
    hit = _cache.get(key, 3600)
    if hit is not None:
        return hit
    base = config.OPENWEATHER_URL.rstrip("/")
    try:
        fc = requests.get(f"{base}/forecast", params={"lat": lat, "lon": lon, "appid": key_api, "units": "metric"},
                          headers=UA, timeout=15)
        cur = requests.get(f"{base}/weather", params={"lat": lat, "lon": lon, "appid": key_api, "units": "metric"},
                           headers=UA, timeout=15)
        if fc.status_code != 200:
            logger.warning(f"OpenWeather forecast HTTP {fc.status_code}")
            return None
        days: Dict[str, float] = {}
        for item in fc.json().get("list", []):
            day = datetime.fromtimestamp(item["dt"], tz=timezone.utc).strftime("%Y-%m-%d")
            days[day] = days.get(day, 0.0) + float((item.get("rain") or {}).get("3h", 0.0))
        current = None
        if cur.status_code == 200:
            c = cur.json()
            current = {"condition": ((c.get("weather") or [{}])[0].get("description") or "").capitalize() or None,
                       "temperature_c": (c.get("main") or {}).get("temp"),
                       "humidity_pct": (c.get("main") or {}).get("humidity"),
                       "rain_1h_mm": (c.get("rain") or {}).get("1h", 0.0),
                       "observed_at": datetime.fromtimestamp(c.get("dt", 0), tz=timezone.utc).isoformat()}
        out = {"days": {k: round(v, 2) for k, v in days.items()}, "current": current}
        _cache.put(key, out)
        return out
    except Exception as e:  # noqa: BLE001
        logger.warning(f"OpenWeather error: {e}")
        return None


def utc_today() -> date:
    return datetime.now(timezone.utc).date()


def iter_days(start: date, end: date) -> Iterable[date]:
    d = start
    while d <= end:
        yield d
        d += timedelta(days=1)
