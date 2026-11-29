"""
Weather service.

Strategy (keeps paid quotas safe for the demo):
  1. Open-Meteo  — keyless, no rate limit for our volume → PRIMARY source for
     current conditions, 24h rainfall and the multi-day forecast.
  2. OpenWeather 2.5 (free tier) — used ONLY to enrich the human-readable
     `condition` string when a key is present and Open-Meteo is reachable.
  3. Structured fallback — if every network call fails we still return a valid
     dict so prediction can proceed (never None, never raises).

Frontend never calls these providers directly — only this service does.
"""
import asyncio
import logging
import threading
import time
from collections import OrderedDict
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

import requests

from ..core.config import config

logger = logging.getLogger(__name__)

_WMO = {
    0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Fog", 48: "Depositing rime fog", 51: "Light drizzle", 53: "Drizzle",
    55: "Dense drizzle", 61: "Light rain", 63: "Moderate rain", 65: "Heavy rain",
    66: "Freezing rain", 67: "Heavy freezing rain", 71: "Light snow", 73: "Snow",
    75: "Heavy snow", 80: "Rain showers", 81: "Heavy rain showers",
    82: "Violent rain showers", 95: "Thunderstorm", 96: "Thunderstorm w/ hail",
    99: "Severe thunderstorm",
}

_FALLBACK = {
    "temperature": 24.0, "humidity": 70, "pressure": 1009.0, "wind_speed": 6.0,
    "precipitation": 0.0, "rainfall_24h": 0.0, "condition": "Unknown",
    "weather": "Unknown", "source": "fallback",
}

# Sentinel for "not in cache" — distinct from a cached empty list.
_MISS = object()


class WeatherService:
    """
    Process-wide singleton (see `weather_service` at the bottom of this module).

    Three separate instances used to exist — routes.py, PredictionService and
    DataProcessor each built their own — so the same point was fetched up to
    three times and each copy kept its own unbounded cache.
    """

    def __init__(self):
        self.api_key = config.OPENWEATHER_API_KEY
        self.openweather_url = config.OPENWEATHER_URL      # 2.5 free tier
        self.openmeteo_url = config.OPENMETEO_URL
        self.archive_url = "https://archive-api.open-meteo.com/v1"
        # LRU, bounded: this process runs for days and the old plain dict grew
        # without limit (one entry per distinct pointer position).
        self.cache: "OrderedDict[str, tuple]" = OrderedDict()
        self.cache_max = max(64, int(config.WEATHER_CACHE_MAX))
        self.cache_duration = 300  # seconds
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ cache
    def _cache_key(self, lat: float, lon: float, kind: str) -> str:
        return f"{kind}_{lat:.3f}_{lon:.3f}"

    def _cache_get(self, key: str):
        """Returns the cached value, or `_MISS` when absent/stale.

        A sentinel is required because `[]` is a legitimate cached value for the
        historical-window calls — `None` alone cannot distinguish "cached empty"
        from "not cached".
        """
        with self._lock:
            hit = self.cache.get(key)
            if hit is None:
                return _MISS
            ts, value = hit
            if (time.monotonic() - ts) >= self.cache_duration:
                self.cache.pop(key, None)
                return _MISS
            self.cache.move_to_end(key)
            return value

    def _cache_put(self, key: str, data):
        with self._lock:
            self.cache[key] = (time.monotonic(), data)
            self.cache.move_to_end(key)
            while len(self.cache) > self.cache_max:
                self.cache.popitem(last=False)

    # ------------------------------------------------------------ current wx
    def get_current_weather(self, lat: float, lon: float) -> Dict:
        key = self._cache_key(lat, lon, "current")
        cached = self._cache_get(key)
        if cached is not _MISS:
            return cached

        result = self._openmeteo_current(lat, lon)
        if result is None:
            result = dict(_FALLBACK)
        else:
            # Enrich condition text via OpenWeather 2.5 (cheap, optional)
            ow_cond = self._openweather_condition(lat, lon)
            if ow_cond:
                result["condition"] = ow_cond
                result["weather"] = ow_cond

        self._cache_put(key, result)
        return result

    async def get_current_weather_async(self, lat: float, lon: float) -> Dict:
        # In a worker thread: this used to call the blocking requests-based
        # fetch straight on the event loop, so one uncached /geo/live-context
        # (up to 15 s Open-Meteo + 10 s OpenWeather) froze every other request.
        return await asyncio.to_thread(self.get_current_weather, lat, lon)

    def _openmeteo_current(self, lat: float, lon: float) -> Optional[Dict]:
        try:
            r = requests.get(
                f"{self.openmeteo_url}/forecast",
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "current": "temperature_2m,relative_humidity_2m,precipitation,"
                               "weather_code,wind_speed_10m,pressure_msl",
                    "hourly": "precipitation",
                    "past_days": 2,
                    "forecast_days": 1,
                    # UTC throughout so the hourly timestamps can be compared
                    # against `now` without a timezone database round-trip.
                    "timezone": "UTC",
                },
                timeout=15,
            )
            if r.status_code != 200:
                logger.warning(f"Open-Meteo current HTTP {r.status_code}")
                return None
            return self._parse_current(r.json())
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Open-Meteo current error: {e}")
            return None

    def _parse_current(self, data: dict) -> Dict:
        cur = data.get("current", {}) or {}
        code = int(cur.get("weather_code", 0) or 0)
        return {
            "temperature": cur.get("temperature_2m"),
            "humidity": cur.get("relative_humidity_2m"),
            "pressure": cur.get("pressure_msl"),
            "wind_speed": cur.get("wind_speed_10m"),
            "precipitation": cur.get("precipitation", 0.0) or 0.0,
            "rainfall_24h": self._observed_rain_24h(data.get("hourly", {}) or {}),
            "condition": _WMO.get(code, "Unknown"),
            "weather": _WMO.get(code, "Unknown"),
            "observed_at": cur.get("time"),
            "source": "open-meteo",
        }

    def prefetch_live(self, lat: float, lon: float, days: int) -> bool:
        """
        ONE Open-Meteo request that fills both the current-conditions cache and
        today's trailing daily window for (lat, lon) — what a bulk live scan
        reads per block. Done as get_current_weather() + get_historical_window()
        that is two requests per block, which at a 2-hourly scan of every
        district blew through the free daily quota. Returns False on failure;
        the normal per-call paths (with their fallbacks) then take over.
        """
        end = datetime.now(timezone.utc).date()
        cur_key = self._cache_key(lat, lon, "current")
        hist_key = self._cache_key(lat, lon, f"hist_{end.isoformat()}_{days}")
        cur = self._cache_get(cur_key)
        if (cur is not _MISS and cur.get("source") != "fallback"
                and self._cache_get(hist_key) is not _MISS):
            return True
        try:
            r = requests.get(
                f"{self.openmeteo_url}/forecast",
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "current": "temperature_2m,relative_humidity_2m,precipitation,"
                               "weather_code,wind_speed_10m,pressure_msl",
                    "hourly": "precipitation",
                    "daily": self._DAILY_VARS,
                    # the same window get_historical_window() asks for (and >= the
                    # 2 past days the 24 h rainfall needs)
                    "past_days": max(2, days),
                    "forecast_days": 1,
                    "timezone": "UTC",
                },
                timeout=20,
            )
            if r.status_code != 200:
                logger.warning(f"Open-Meteo prefetch HTTP {r.status_code} for {lat},{lon}")
                return False
            data = r.json()
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Open-Meteo prefetch error ({lat},{lon}): {e}")
            return False
        self._cache_put(cur_key, self._parse_current(data))
        rows = self._rows_from_daily(data.get("daily", {}) or {}, end - timedelta(days=days - 1), end)
        if rows:
            self._cache_put(hist_key, rows)
        return True

    @staticmethod
    def _observed_rain_24h(hourly: dict) -> float:
        """
        Rain that has ALREADY fallen in the trailing 24 h.

        This used to be `sum(precipitation[-24:])` over a `past_days=1,
        forecast_days=1` response. That response runs from the start of
        yesterday to the end of today, so the last 24 entries are *today* —
        mostly future forecast hours. A dry morning with rain forecast for the
        evening reported a large "24 h rainfall", which then fed straight into
        the model as an observed precursor.

        Now the hourly timestamps are matched against the current UTC hour and
        only past hours are summed.
        """
        times = hourly.get("time") or []
        values = hourly.get("precipitation") or []
        if not times or not values:
            return 0.0
        now = datetime.now(timezone.utc)
        cutoff = now - timedelta(hours=24)
        total = 0.0
        for t, v in zip(times, values):
            if v is None:
                continue
            try:
                # Open-Meteo hourly stamps look like "2026-09-23T14:00".
                stamp = datetime.fromisoformat(t).replace(tzinfo=timezone.utc)
            except (TypeError, ValueError):
                continue
            if cutoff <= stamp <= now:
                total += float(v)
        return round(total, 2)

    def _openweather_condition(self, lat: float, lon: float) -> Optional[str]:
        if not self.api_key:
            return None
        try:
            r = requests.get(
                f"{self.openweather_url}/weather",
                params={"lat": lat, "lon": lon, "appid": self.api_key, "units": "metric"},
                timeout=10,
            )
            if r.status_code != 200:
                return None
            w = (r.json().get("weather") or [{}])[0]
            desc = w.get("description")
            return desc.capitalize() if desc else None
        except Exception:  # noqa: BLE001
            return None

    # ------------------------------------------------------------ forecast
    def get_forecast(self, lat: float, lon: float, days: int = 7) -> List[Dict]:
        key = self._cache_key(lat, lon, f"fc{days}")
        cached = self._cache_get(key)
        if cached is not _MISS:
            return cached
        out: List[Dict] = []
        try:
            r = requests.get(
                f"{self.openmeteo_url}/forecast",
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,"
                             "rain_sum,weather_code,wind_speed_10m_max",
                    "timezone": "Asia/Kolkata",
                    "forecast_days": max(1, min(16, days)),
                },
                timeout=15,
            )
            if r.status_code == 200:
                d = r.json().get("daily", {})
                times = d.get("time", []) or []
                for i in range(len(times)):
                    code = int((d.get("weather_code") or [0] * len(times))[i] or 0)
                    out.append({
                        "date": times[i],
                        "temperature_max": _idx(d, "temperature_2m_max", i),
                        "temperature_min": _idx(d, "temperature_2m_min", i),
                        "precipitation": _idx(d, "precipitation_sum", i) or 0,
                        "rain": _idx(d, "rain_sum", i) or 0,
                        "wind_speed": _idx(d, "wind_speed_10m_max", i),
                        "condition": _WMO.get(code, "Unknown"),
                    })
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Forecast error: {e}")
        self._cache_put(key, out)
        return out

    async def get_forecast_async(self, lat: float, lon: float, days: int = 7) -> List[Dict]:
        return await asyncio.to_thread(self.get_forecast, lat, lon, days)

    # ------------------------------------------------------ historical window
    _DAILY_VARS = ("precipitation_sum,temperature_2m_max,temperature_2m_min,"
                   "soil_moisture_0_to_7cm_mean,soil_moisture_7_to_28cm_mean")

    def get_historical_window(self, lat: float, lon: float, end_date: str,
                              days: int = 7) -> List[Dict]:
        """
        Daily precipitation / temperature / soil-moisture for the `days` ending on
        `end_date` (YYYY-MM-DD) — the precursor window behind the time-series
        features and the Bahdanau-attention model.

        Three-tier source chain, because no single provider covers everything:

          1. Open-Meteo FORECAST api + `past_days`  — recent windows (<=92d back).
             Near-real-time (no ERA5 reanalysis lag) and on a SEPARATE quota pool
             from the archive endpoint, so live inference keeps working even when
             a bulk archive job has exhausted its budget. Preferred for "today".
          2. Open-Meteo ARCHIVE api (ERA5)          — any historical date. Required
             for the 2007-2017 training events; rate-limits hard under bulk load.
          3. OpenWeather current-conditions synthesis — last resort for a *today*
             window when both Open-Meteo paths fail. Flat, single-observation
             series marked `source='openweather-synth'`; NOT real history, but
             enough to keep a live prediction running instead of returning [].

        Returns [] only if every tier fails. Never raises.
        """
        key = self._cache_key(lat, lon, f"hist_{end_date}_{days}")
        cached = self._cache_get(key)
        if cached is not _MISS:
            return cached

        try:
            end = datetime.strptime(end_date, '%Y-%m-%d').date()
        except Exception:
            logger.warning(f"Bad end_date {end_date!r} for historical window")
            return []
        start = end - timedelta(days=days - 1)
        days_back = (datetime.now(timezone.utc).date() - end).days

        out: List[Dict] = []
        # Tier 1 — forecast endpoint with past_days (recent windows only)
        if -1 <= days_back <= 90:
            out = self._window_via_forecast(lat, lon, start, end, days_back)
        # Tier 2 — ERA5 archive
        if not out:
            out = self._window_via_archive(lat, lon, start, end)
        # Tier 3 — OpenWeather synthesis, today-ish windows only
        if not out and days_back <= 1:
            out = self._window_via_openweather(lat, lon, start, end)

        if not out:
            # Do NOT cache a failure: a transient 429 would otherwise blind this
            # point for the whole cache TTL and silently drop the attention model
            # (which requires `has_real_history`) out of the ensemble.
            logger.warning(f"All weather sources failed for {lat},{lon}@{end_date}")
            return []
        self._cache_put(key, out)
        return out

    @staticmethod
    def _rows_from_daily(d: dict, start, end) -> List[Dict]:
        """Map an Open-Meteo `daily` block into our row dicts, clipped to [start, end]."""
        times = d.get("time", []) or []
        rows = []
        for i, t in enumerate(times):
            try:
                day = datetime.strptime(t, '%Y-%m-%d').date()
            except Exception:
                continue
            if not (start <= day <= end):
                continue
            rows.append({
                "date": t,
                "precipitation": _idx(d, "precipitation_sum", i) or 0.0,
                "temp_max": _idx(d, "temperature_2m_max", i),
                "temp_min": _idx(d, "temperature_2m_min", i),
                "soil_moisture": _idx(d, "soil_moisture_0_to_7cm_mean", i),
                "soil_moisture_deep": _idx(d, "soil_moisture_7_to_28cm_mean", i),
            })
        return rows

    def _window_via_forecast(self, lat, lon, start, end, days_back: int) -> List[Dict]:
        """Tier 1: api.open-meteo.com/v1/forecast with past_days (near-real-time)."""
        span = (end - start).days + 1
        past = min(92, max(1, days_back + span))
        try:
            r = requests.get(
                f"{self.openmeteo_url}/forecast",
                params={
                    "latitude": lat, "longitude": lon,
                    "daily": self._DAILY_VARS,
                    "past_days": past, "forecast_days": 1, "timezone": "UTC",
                },
                timeout=20,
            )
            if r.status_code != 200:
                logger.warning(f"Open-Meteo forecast-window HTTP {r.status_code} for {lat},{lon}")
                return []
            rows = self._rows_from_daily(r.json().get("daily", {}), start, end)
            if rows:
                logger.debug(f"Window via forecast api ({len(rows)}d) for {lat},{lon}@{end}")
            return rows
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Open-Meteo forecast-window error ({lat},{lon}): {e}")
            return []

    def _window_via_archive(self, lat, lon, start, end) -> List[Dict]:
        """Tier 2: ERA5 archive — any date, but rate-limits under bulk load."""
        params = {
            "latitude": lat, "longitude": lon,
            "start_date": start.isoformat(), "end_date": end.isoformat(),
            "daily": self._DAILY_VARS, "timezone": "UTC",
        }
        try:
            r = None
            for attempt in range(4):
                r = requests.get(config.OPENMETEO_ARCHIVE_URL, params=params, timeout=20)
                if r.status_code != 429:
                    break
                wait = 2 ** attempt   # 1, 2, 4, 8s
                logger.warning(f"Open-Meteo archive 429 for {lat},{lon}@{end} — retry in {wait}s")
                time.sleep(wait)
            if r is None or r.status_code != 200:
                logger.warning(f"Open-Meteo archive HTTP {getattr(r, 'status_code', '?')} for {lat},{lon}@{end}")
                return []
            return self._rows_from_daily(r.json().get("daily", {}), start, end)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Open-Meteo archive error ({lat},{lon}@{end}): {e}")
            return []

    def _window_via_openweather(self, lat, lon, start, end) -> List[Dict]:
        """
        Tier 3: synthesise a flat window from OpenWeather's free current-conditions
        endpoint. OpenWeather's historical API (One Call 3.0 timemachine) needs a
        paid subscription and 401s on the free key, so real per-day history is not
        available here — this only keeps a live prediction alive when Open-Meteo is
        unreachable. Soil moisture is a humidity-derived proxy, not a measurement.
        """
        if not self.api_key:
            return []
        try:
            r = requests.get(
                f"{self.openweather_url}/weather",
                params={"lat": lat, "lon": lon, "appid": self.api_key, "units": "metric"},
                timeout=15,
            )
            if r.status_code != 200:
                logger.warning(f"OpenWeather fallback HTTP {r.status_code} for {lat},{lon}")
                return []
            j = r.json()
            main = j.get("main", {}) or {}
            rain = (j.get("rain", {}) or {}).get("1h", 0.0) or 0.0
            temp = main.get("temp")
            humidity = float(main.get("humidity") or 65)
            soil_proxy = round(max(0.05, min(0.5, humidity / 100.0 * 0.45)), 4)

            rows, day = [], start
            while day <= end:
                rows.append({
                    "date": day.isoformat(),
                    "precipitation": float(rain),
                    "temp_max": temp, "temp_min": temp,
                    "soil_moisture": soil_proxy, "soil_moisture_deep": soil_proxy,
                    "source": "openweather-synth",
                })
                day += timedelta(days=1)
            logger.info(f"Weather window synthesised from OpenWeather current obs for {lat},{lon} "
                        "(flat series — Open-Meteo unavailable)")
            return rows
        except Exception as e:  # noqa: BLE001
            logger.warning(f"OpenWeather fallback error ({lat},{lon}): {e}")
            return []

    # ---------------------------------------------------- prediction helpers
    def get_snapshot(self, lat: float, lon: float) -> Dict:
        """Compact block for the predict response `weather_snapshot`."""
        w = self.get_current_weather(lat, lon)
        return {
            "temp": w.get("temperature"),
            "humidity": w.get("humidity"),
            "rainfall": w.get("precipitation", 0.0),
            "rainfall_24h": w.get("rainfall_24h", 0.0),
            "wind_speed": w.get("wind_speed"),
            "condition": w.get("condition", "Unknown"),
            "source": w.get("source", "fallback"),
        }

    def get_weather_features(self, lat: float, lon: float) -> Dict:
        w = self.get_current_weather(lat, lon)
        return {
            "temperature_c": w.get("temperature", 25),
            "precipitation_mm": w.get("precipitation", 0),
            "rainfall_24h_mm": w.get("rainfall_24h", 0),
            "humidity_percent": w.get("humidity", 60),
            "pressure_hpa": w.get("pressure", 1009),
            # Open-Meteo's `wind_speed_10m` is km/h by default — this key used to
            # be named `wind_speed_ms`, which the UI then rendered as km/h.
            "wind_speed_kmh": w.get("wind_speed", 5),
            "source": w.get("source", "fallback"),
        }


def _idx(d: dict, k: str, i: int):
    arr = d.get(k)
    if isinstance(arr, list) and i < len(arr):
        return arr[i]
    return None


# Process-wide singleton. Import this rather than constructing WeatherService,
# so every caller shares one cache and one external-API quota.
weather_service = WeatherService()
