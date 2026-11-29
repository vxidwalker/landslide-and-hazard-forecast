"""
Seismic activity service — USGS earthquake catalogue (free, public, no key).

Used as the real "tectonic movement" precursor signal: how much seismic energy
was released near a point in the days/weeks before the reference date. A
cluster of small quakes (or one moderate one) shaking already-saturated slopes
is a classic landslide trigger that a same-day weather snapshot misses.
"""
import logging
import math
import threading
import time
from collections import OrderedDict
from datetime import datetime, timedelta
from typing import Dict, List, Optional

import requests

from ..core.config import config

logger = logging.getLogger(__name__)

_MISS = object()


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = math.radians
    a = (math.sin(r(lat2 - lat1) / 2) ** 2
         + math.cos(r(lat1)) * math.cos(r(lat2)) * math.sin(r(lon2 - lon1) / 2) ** 2)
    return 2 * 6371.0 * math.asin(math.sqrt(a))


class SeismicService:
    """Process-wide singleton — see `seismic_service` at the bottom of the module."""

    def __init__(self):
        self.url = config.USGS_EARTHQUAKE_URL
        # Bounded LRU; the old plain dict grew one entry per distinct query and
        # was never pruned.
        self.cache: "OrderedDict[str, tuple]" = OrderedDict()
        self.cache_max = max(64, int(config.SEISMIC_CACHE_MAX))
        self.cache_duration = 3600  # seismic history doesn't change; cache generously
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ cache
    @staticmethod
    def _cache_key(lat, lon, end_date, days, radius_km, min_magnitude, kind="agg") -> str:
        # `min_magnitude` MUST be part of the key: it was omitted, so a query for
        # M>=4.0 returned the cached M>=2.5 result for the same point and date.
        return f"{kind}_{lat:.2f}_{lon:.2f}_{end_date}_{days}_{radius_km}_{min_magnitude}"

    def _cache_get(self, key: str):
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

    def _cache_put(self, key: str, value):
        with self._lock:
            self.cache[key] = (time.monotonic(), value)
            self.cache.move_to_end(key)
            while len(self.cache) > self.cache_max:
                self.cache.popitem(last=False)

    # ------------------------------------------------------------------ query
    def _query(self, lat: float, lon: float, start: datetime, end: datetime,
               radius_km: float, min_magnitude: float) -> Optional[list]:
        """
        One USGS request with backoff on 429. Returns the raw `features` list, or
        None when the query could not be completed (which the callers report as
        `available: False` — distinct from a successful "no quakes" result).
        """
        params = {
            "format": "geojson",
            "starttime": start.strftime('%Y-%m-%d'),
            "endtime": end.strftime('%Y-%m-%d'),
            "latitude": lat, "longitude": lon,
            "maxradiuskm": radius_km, "minmagnitude": min_magnitude,
        }
        for attempt in range(4):
            try:
                r = requests.get(self.url, params=params, timeout=20)
            except Exception as e:  # noqa: BLE001
                logger.warning(f"USGS request error ({lat},{lon}@{end:%Y-%m-%d}): {e}")
                return None
            if r.status_code == 200:
                try:
                    return r.json().get("features", []) or []
                except ValueError as e:
                    logger.warning(f"USGS returned non-JSON: {e}")
                    return None
            if r.status_code != 429:
                logger.warning(f"USGS HTTP {r.status_code} for {lat},{lon}@{end:%Y-%m-%d}")
                return None
            wait = 2 ** attempt   # 1, 2, 4, 8s
            logger.warning(f"USGS 429 for {lat},{lon} — retry in {wait}s")
            time.sleep(wait)
        return None

    def get_events(self, lat: float, lon: float, end_date: str,
                   days: Optional[int] = None, radius_km: Optional[float] = None,
                   min_magnitude: float = 2.5) -> list:
        """
        Raw quake list [{time_ms, mag}, ...] for the window, so a caller can
        re-slice it locally into sub-windows without extra API calls (used by the
        forecast dataset builder, which needs several lead-time offsets per event).
        Returns [] on any failure.
        """
        days = days or config.TEMPORAL_EQ_WINDOW_DAYS
        radius_km = radius_km or config.TEMPORAL_EQ_RADIUS_KM
        key = self._cache_key(lat, lon, end_date, days, radius_km, min_magnitude, "raw")
        cached = self._cache_get(key)
        if cached is not _MISS:
            return cached

        try:
            end = datetime.strptime(end_date, '%Y-%m-%d')
        except ValueError:
            logger.warning(f"Bad end_date {end_date!r} for seismic query")
            return []
        feats = self._query(lat, lon, end - timedelta(days=days), end, radius_km, min_magnitude)
        if feats is None:
            return []          # do not cache a failure

        events = []
        for f in feats:
            p = f.get("properties") or {}
            if p.get("mag") is not None and p.get("time") is not None:
                try:
                    events.append({"time_ms": int(p["time"]), "mag": float(p["mag"])})
                except (TypeError, ValueError):
                    continue
        self._cache_put(key, events)
        return events

    @staticmethod
    def summarise(events: List[Dict]) -> Dict:
        """Collapse a raw event list into the same shape get_activity() returns."""
        mags = [e["mag"] for e in events]
        if not mags:
            return {"count": 0, "max_magnitude": 0.0, "energy_score": 0.0, "available": True}
        # Gutenberg-Richter-style energy sum, log-compressed into [0,1].
        energy = sum(10 ** (1.5 * m) for m in mags)
        return {
            "count": len(mags),
            "max_magnitude": round(max(mags), 2),
            "energy_score": round(min(1.0, math.log10(1 + energy) / 12.0), 4),
            "available": True,
        }

    def prefetch_points(self, points: List[tuple], end_date: str, days: Optional[int] = None,
                        radius_km: Optional[float] = None, min_magnitude: float = 2.5) -> bool:
        """
        Fill get_activity()'s cache for many (lat, lon) points from ONE USGS
        query over their bounding box (padded by the radius), filtering each
        point's events locally by great-circle distance — what the per-point
        `maxradiuskm` query does server-side. A live scan of every district
        used to send one request per weather block (~450 per scan).
        Returns False when the query failed; get_activity() then queries per point.
        """
        if not points:
            return True
        days = days or config.TEMPORAL_EQ_WINDOW_DAYS
        radius_km = radius_km or config.TEMPORAL_EQ_RADIUS_KM
        try:
            end = datetime.strptime(end_date, '%Y-%m-%d')
        except ValueError:
            return False
        lats = [p[0] for p in points]
        lons = [p[1] for p in points]
        pad_lat = radius_km / 111.0
        pad_lon = radius_km / (111.0 * max(0.2, math.cos(math.radians(max(abs(min(lats)), abs(max(lats)))))))
        params = {
            "format": "geojson",
            "starttime": (end - timedelta(days=days)).strftime('%Y-%m-%d'),
            "endtime": end.strftime('%Y-%m-%d'),
            "minlatitude": min(lats) - pad_lat, "maxlatitude": max(lats) + pad_lat,
            "minlongitude": min(lons) - pad_lon, "maxlongitude": max(lons) + pad_lon,
            "minmagnitude": min_magnitude,
        }
        try:
            r = requests.get(self.url, params=params, timeout=30)
            if r.status_code != 200:
                logger.warning(f"USGS regional query HTTP {r.status_code}")
                return False
            feats = r.json().get("features", []) or []
        except Exception as e:  # noqa: BLE001
            logger.warning(f"USGS regional query failed: {e}")
            return False

        quakes = []
        for f in feats:
            p = f.get("properties") or {}
            c = (f.get("geometry") or {}).get("coordinates") or []
            if p.get("mag") is None or p.get("time") is None or len(c) < 2:
                continue
            try:
                quakes.append((float(c[1]), float(c[0]), {"time_ms": int(p["time"]), "mag": float(p["mag"])}))
            except (TypeError, ValueError):
                continue
        for lat, lon in points:
            near = [e for qlat, qlon, e in quakes if _haversine_km(lat, lon, qlat, qlon) <= radius_km]
            self._cache_put(self._cache_key(lat, lon, end_date, days, radius_km, min_magnitude),
                            self.summarise(near))
        logger.info(f"USGS regional query: {len(quakes)} quakes for {len(points)} points")
        return True

    def get_activity(self, lat: float, lon: float, end_date: str,
                     days: Optional[int] = None, radius_km: Optional[float] = None,
                     min_magnitude: float = 2.5) -> Dict:
        """
        Returns {count, max_magnitude, energy_score, available} for M>=min_magnitude
        events within `radius_km` of (lat,lon) in the `days` ending on `end_date`.

        `available` distinguishes "the catalogue says it was quiet" (True, count 0)
        from "the query failed" (False) — downstream feature code must not treat
        those the same. Never raises.
        """
        days = days or config.TEMPORAL_EQ_WINDOW_DAYS
        radius_km = radius_km or config.TEMPORAL_EQ_RADIUS_KM
        key = self._cache_key(lat, lon, end_date, days, radius_km, min_magnitude)
        cached = self._cache_get(key)
        if cached is not _MISS:
            return cached

        unavailable = {"count": 0, "max_magnitude": 0.0, "energy_score": 0.0, "available": False}
        try:
            end = datetime.strptime(end_date, '%Y-%m-%d')
        except ValueError:
            logger.warning(f"Bad end_date {end_date!r} for seismic query")
            return unavailable

        feats = self._query(lat, lon, end - timedelta(days=days), end, radius_km, min_magnitude)
        if feats is None:
            return unavailable          # do not cache a failure

        events = []
        for f in feats:
            p = f.get("properties") or {}
            if p.get("mag") is not None and p.get("time") is not None:
                try:
                    events.append({"time_ms": int(p["time"]), "mag": float(p["mag"])})
                except (TypeError, ValueError):
                    continue
        result = self.summarise(events)
        self._cache_put(key, result)
        return result


# Process-wide singleton.
seismic_service = SeismicService()
