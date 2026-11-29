"""
Site data the model needs beyond weather and seismicity — fetched, cleaned and
cached, by ONE code path used for training rows and for live / replayed
predictions alike:

  vegetation   MODIS Terra MOD13Q1 NDVI (250 m, 16-day composites, 2000-today)
               from the ORNL DAAC MODIS web service (no key).
               Cleaning: fill values (-3000) and out-of-range values dropped,
               scale factor 0.0001 applied, only composites flagged good or
               marginal by the pixel-reliability band (0/1; 2 = snow, 3 = cloud)
               kept, and only composites whose 16-day period ENDS on or before
               the date asked for — a past date never sees later imagery.
               vegetation_cover = fractional cover from NDVI, linear between
               bare ground (NDVI 0.10) and closed canopy (0.85), clipped to 0..1.
  terrain      AWS Terrain Tiles DEM (z12, ~30-38 m): slope and elevation at the
               point, and relief = elevation range over the point and its eight
               neighbours 0.01 deg (~1.1 km) away — the same 0.01 deg lattice the
               district scan uses, so a lattice point and a free point agree.
  satellite    Sentinel-1 GRD VV/VH backscatter (Copernicus Data Space) over a
               64 x 64 patch: no-data pixels masked, at least half the patch must
               be valid, the evalscript's stretch undone and converted to dB.
               Unavailable before Oct 2014 or with no dual-pol scene in the 20
               days before the date (s1_available = 0; the model imputes).

Every value carries a status, so a missing input is visible, never silently
replaced by a constant.
"""
import asyncio
import json
import logging
import math
import sqlite3
import threading
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import requests

from ..core.config import config
from .terrain import TerrainService

logger = logging.getLogger(__name__)

MODIS_URL = "https://modis.ornl.gov/rst/api/v1/MOD13Q1/subset"
MODIS_FILL = -3000
MODIS_SCALE = 1e-4
MODIS_PERIOD_DAYS = 16
MODIS_WINDOW_DAYS = 150          # <= 10 composites per request (the service's limit)
NDVI_BARE, NDVI_FULL = 0.10, 0.85
LATTICE_DEG = 0.01
S1_FIRST_DATE = date(2014, 10, 3)
S1_MIN_VALID = 0.5
UA = {"User-Agent": "LEWS-landslide-early-warning/1.0"}

# Model inputs this module provides (see config.SITE_FEATURE_COLS).
SITE_FEATURES = ["soil_moisture_deep", "ndvi", "elevation_m", "relief_m", "s1_vv_db", "s1_vh_db", "s1_available"]


# ========================================================================= cache
class KVCache:
    """Tiny SQLite key -> JSON store with optional expiry (data/cache/site_data.db)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._ready = False

    def _conn(self) -> sqlite3.Connection:
        if not self._ready:
            self.path.parent.mkdir(parents=True, exist_ok=True)     # before connecting
        c = sqlite3.connect(self.path, timeout=30, check_same_thread=False)
        if not self._ready:
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("CREATE TABLE IF NOT EXISTS kv (key TEXT PRIMARY KEY, value TEXT NOT NULL, "
                      "stored REAL NOT NULL)")
            c.commit()
            self._ready = True
        return c

    def get(self, key: str, max_age_s: Optional[float] = None):
        with self._lock:
            c = self._conn()
            try:
                r = c.execute("SELECT value, stored FROM kv WHERE key = ?", (key,)).fetchone()
            finally:
                c.close()
        if not r or (max_age_s is not None and time.time() - r[1] > max_age_s):
            return None
        return json.loads(r[0])

    def put(self, key: str, value) -> None:
        with self._lock:
            c = self._conn()
            try:
                with c:
                    c.execute("INSERT OR REPLACE INTO kv VALUES (?, ?, ?)", (key, json.dumps(value), time.time()))
            finally:
                c.close()


cache = KVCache(Path(config.CACHE_DIR) / "site_data.db")


def _modis_date(d: date) -> str:
    return f"A{d.year}{d.timetuple().tm_yday:03d}"


def _num(v) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


# ==================================================================== vegetation
def _modis_band(lat: float, lon: float, band: str, start: date, end: date) -> List[Tuple[str, float]]:
    last = None
    for attempt in range(4):
        try:
            r = requests.get(MODIS_URL, params={
                "latitude": round(lat, 5), "longitude": round(lon, 5), "band": band,
                "startDate": _modis_date(start), "endDate": _modis_date(end),
                "kmAboveBelow": 0, "kmLeftRight": 0}, headers=UA, timeout=60)
            if r.status_code == 200:
                return [(s["calendar_date"], s["data"][0]) for s in r.json().get("subset", []) if s.get("data")]
            last = f"HTTP {r.status_code}: {r.text[:120]}"
            if r.status_code not in (429, 500, 502, 503, 504):
                break
        except Exception as e:  # noqa: BLE001
            last = str(e)
        time.sleep(2 ** attempt)
    raise RuntimeError(f"MODIS {band}: {last}")


def clean_composites(lat: float, lon: float, start: date, end: date) -> Optional[List[List]]:
    """
    Cleaned MOD13Q1 composites starting in [start, end] at the point:
    [[period start ISO, ndvi, reliability, n_raw], ...]. Fill / out-of-range
    values and composites not flagged good (0) or marginal (1) are dropped.
    None when the service could not be reached (never cached).
    """
    key = f"modis|{lat:.3f}|{lon:.3f}|{start.isoformat()}|{end.isoformat()}"
    hit = cache.get(key)
    if hit is not None:
        return hit
    try:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=2) as pool:           # both bands at once
            fn = pool.submit(_modis_band, lat, lon, "250m_16_days_NDVI", start, end)
            fr = pool.submit(_modis_band, lat, lon, "250m_16_days_pixel_reliability", start, end)
            ndvi, rel = dict(fn.result()), dict(fr.result())
    except Exception as e:  # noqa: BLE001
        logger.warning(f"MODIS unavailable at {lat:.3f},{lon:.3f}: {e}")
        return None
    out = []
    for d_str, raw in sorted(ndvi.items()):
        r_ = rel.get(d_str)
        if raw is None or raw == MODIS_FILL or not (-2000 <= raw <= 10000):
            continue                                # fill / out of range
        if r_ not in (0, 1):
            continue                                # snow (2), cloud (3) or fill (-1)
        out.append([d_str, round(raw * MODIS_SCALE, 4), int(r_), len(ndvi)])
    if not out:
        out = [[None, None, None, len(ndvi)]]       # reached, but nothing clean
    cache.put(key, out)
    return out


def pick_vegetation(composites: Optional[List[List]], ref: date) -> Dict:
    """The latest clean composite whose 16-day period ENDED by `ref`, within MODIS_WINDOW_DAYS."""
    out = {"ndvi": None, "vegetation_cover": None, "composite": None, "age_days": None, "reliability": None,
           "status": "unavailable", "source": "MODIS MOD13Q1 250 m (ORNL DAAC)"}
    if composites is None:
        out["reason"] = "MODIS service unavailable"
        return out
    usable = []
    for d_str, v, r_, _n in composites:
        if d_str is None:
            continue
        d = date.fromisoformat(d_str)
        if d + timedelta(days=MODIS_PERIOD_DAYS - 1) > ref:
            continue                                # period ends after the date: future data
        if (ref - d).days > MODIS_WINDOW_DAYS:
            continue
        usable.append((d, v, r_))
    if not usable:
        n = composites[0][3] if composites else 0
        out["reason"] = (f"no cloud-free composite in the {MODIS_WINDOW_DAYS} days before {ref} "
                         f"(all {n} composites cloud/snow-flagged or not yet complete)")
        return out
    d, v, r_ = max(usable)
    out.update({
        "ndvi": round(v, 4),
        "vegetation_cover": round(float(np.clip((v - NDVI_BARE) / (NDVI_FULL - NDVI_BARE), 0.0, 1.0)), 4),
        "composite": d.isoformat(), "age_days": (ref - d).days, "reliability": int(r_), "status": "ok",
    })
    return out


def vegetation(lat: float, lon: float, as_of: Optional[date] = None, cached_only: bool = False) -> Dict:
    """
    Latest clean MODIS NDVI composite at the point whose period ended by `as_of`
    (None = today). Live answers are snapped to ~500 m and kept 8 days (a
    composite covers 16). `cached_only` never calls the service (district scan).
    """
    live = as_of is None
    ref = datetime.now(timezone.utc).date() if live else as_of
    if live:
        lat, lon = round(lat * 200) / 200, round(lon * 200) / 200     # 0.005 deg, ~2 MODIS pixels
        key = f"veglive|{lat:.3f}|{lon:.3f}"
        hit = cache.get(key, max_age_s=8 * 86400)
        if hit is not None:
            return hit
        if cached_only:
            return {**pick_vegetation([], ref), "status": "pending",
                    "reason": "not fetched yet — the background prefetch fills it"}
    comps = clean_composites(lat, lon, ref - timedelta(days=MODIS_WINDOW_DAYS), ref)
    out = pick_vegetation(comps, ref)
    if live and comps is not None:
        cache.put(key, out)
    return out


# ======================================================================= terrain
_terrain = TerrainService(cache_tiles=256)


def terrain(lat: float, lon: float) -> Dict:
    """DEM slope / elevation at the point and relief over its 0.01 deg neighbourhood."""
    key = f"ter|{lat:.5f}|{lon:.5f}"
    hit = cache.get(key)
    if hit is not None:
        return hit
    pts = [(lat + i * LATTICE_DEG, lon + j * LATTICE_DEG) for i in (-1, 0, 1) for j in (-1, 0, 1)]
    try:
        s = _terrain.sample(pts)
    except Exception as e:  # noqa: BLE001
        return {"slope_deg": None, "elevation_m": None, "relief_m": None, "status": "unavailable",
                "reason": f"DEM unavailable: {e}", "source": "AWS Terrain Tiles DEM z12"}
    centre = s[4]
    elevs = [p["elevation_m"] for p in s if p is not None]
    if centre is None or len(elevs) < 5:
        return {"slope_deg": None, "elevation_m": None, "relief_m": None, "status": "unavailable",
                "reason": "DEM tiles unavailable", "source": "AWS Terrain Tiles DEM z12"}
    out = {"slope_deg": round(centre["slope_deg"], 2), "elevation_m": round(centre["elevation_m"], 1),
           "relief_m": round(max(elevs) - min(elevs), 1), "status": "ok",
           "source": "AWS Terrain Tiles DEM z12 (~30 m)"}
    cache.put(key, out)
    return out


def lattice_relief(lat: np.ndarray, lon: np.ndarray, elev: np.ndarray) -> np.ndarray:
    """Relief for every point of a 0.01 deg lattice from its neighbours' elevations (district grid)."""
    iy = np.rint(np.asarray(lat) / LATTICE_DEG).astype(np.int64)
    ix = np.rint(np.asarray(lon) / LATTICE_DEG).astype(np.int64)
    index = {(a, b): k for k, (a, b) in enumerate(zip(iy.tolist(), ix.tolist()))}
    e = np.asarray(elev, dtype=float)
    out = np.full(e.size, np.nan)
    for k, (a, b) in enumerate(zip(iy.tolist(), ix.tolist())):
        vals = [e[index[(a + di, b + dj)]] for di in (-1, 0, 1) for dj in (-1, 0, 1)
                if (a + di, b + dj) in index and not np.isnan(e[index[(a + di, b + dj)]])]
        if len(vals) >= 5:
            out[k] = max(vals) - min(vals)
    return out


# ===================================================================== satellite
def s1_from_patch(patch: Optional[np.ndarray]) -> Dict:
    """Clean Sentinel-1 statistics from a (2, H, W) patch in the evalscript's [0, 1] stretch."""
    if patch is None:
        return {"s1_vv_db": None, "s1_vh_db": None, "s1_available": 0, "status": "unavailable"}
    vv, vh = np.asarray(patch[0], float), np.asarray(patch[1], float)
    valid = (vv > 0) | (vh > 0)                      # 0/0 = no data (outside the swath)
    if valid.mean() < S1_MIN_VALID:
        return {"s1_vv_db": None, "s1_vh_db": None, "s1_available": 0, "status": "unavailable",
                "reason": f"only {valid.mean():.0%} of the patch has data"}
    # Undo the evalscript stretch (VV*2.5, VH*5) back to linear backscatter, then dB.
    vv_lin = np.clip(vv[valid] / 2.5, 1e-4, None)
    vh_lin = np.clip(vh[valid] / 5.0, 1e-4, None)
    return {"s1_vv_db": round(float(10 * np.log10(np.median(vv_lin))), 3),
            "s1_vh_db": round(float(10 * np.log10(np.median(vh_lin))), 3),
            "s1_available": 1, "valid_fraction": round(float(valid.mean()), 3), "status": "ok"}


def patch_images(patch: np.ndarray) -> Dict[str, str]:
    """
    PNG data URLs of a (2, H, W) patch — exactly the pixels the CNN-2D scores,
    no resampling or enhancement:
      vv / vh  each input channel as grey (0..1 stretch -> 0..255)
      rgb      false colour: R = VV, G = VH, B = VV/VH ratio (dark = water /
               radar shadow, green = vegetation, red/pink = bare rock, soil,
               buildings). Pixels outside the swath (no data) are transparent.
    """
    import base64
    import io as _io
    from PIL import Image

    vv, vh = np.asarray(patch[0], float), np.asarray(patch[1], float)
    nodata = (vv <= 0) & (vh <= 0)

    def url(arr: np.ndarray) -> str:                 # (H, W, 4) uint8 -> RGBA PNG
        buf = _io.BytesIO()
        Image.fromarray(np.ascontiguousarray(arr)).save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    def grey(c: np.ndarray) -> str:
        a = np.dstack([np.clip(c * 255, 0, 255).astype(np.uint8)] * 3
                      + [np.where(nodata, 0, 255).astype(np.uint8)])
        return url(a)

    ratio = (vv / 2.5) / np.clip(vh / 5.0, 1e-4, None)          # linear VV/VH, ~3-10 on land
    r = np.clip(vv, 0, 1)
    g = np.clip(vh * 2.0, 0, 1)
    b = np.clip(ratio / 20.0, 0, 1) * np.clip(vv * 3, 0, 1)      # damp the ratio where it is all noise
    rgba = np.dstack([r, g, b, np.where(nodata, 0.0, 1.0)])
    return {"rgb": url((rgba * 255).astype(np.uint8)), "vv": grey(vv), "vh": grey(vh)}


async def satellite_async(satellite_service, lat: float, lon: float, as_of: Optional[date] = None,
                          train: bool = False) -> Tuple[Dict, Optional[Dict]]:
    """(cleaned S1 statistics, the raw patch info) for a point as of a date."""
    if as_of is not None and as_of < S1_FIRST_DATE:
        return ({"s1_vv_db": None, "s1_vh_db": None, "s1_available": 0, "status": "unavailable",
                 "reason": f"no Sentinel-1 before {S1_FIRST_DATE}"}, None)
    try:
        info = await satellite_service.get_patch(lat, lon, size_px=64, end_date=as_of, train=train)
    except Exception as e:  # noqa: BLE001
        info = None
        logger.warning(f"Sentinel-1 patch failed at {lat},{lon}: {e}")
    stats = s1_from_patch(info["patch"] if info else None)
    if info:
        stats.update({"scene": info.get("scene_id"), "acquired": info.get("acquired")})
    elif stats.get("status") == "unavailable" and "reason" not in stats:
        stats["reason"] = "no VV+VH scene in the 20 days before, or the satellite service is off"
    stats["source"] = "Sentinel-1 GRD VV/VH (Copernicus Data Space)"
    return stats, info


def satellite_block(satellite_service, lat: float, lon: float, cached_only: bool = False) -> Dict:
    """
    Live S1 statistics for a district-scan block, cached 6 days (the revisit
    time). `cached_only` never calls the service — the scan stays fast and the
    background prefetch fills the cache.
    """
    key = f"s1blk|{lat:.2f}|{lon:.2f}"
    hit = cache.get(key, max_age_s=6 * 86400)
    if hit is not None:
        return hit
    if cached_only:
        return {"s1_vv_db": None, "s1_vh_db": None, "s1_available": 0, "status": "pending",
                "reason": "not fetched yet — the background prefetch fills it"}
    stats, _info = asyncio.run(satellite_async(satellite_service, lat, lon, None))
    cache.put(key, stats)          # also an "unavailable" answer: no scene now means none for days
    return stats
