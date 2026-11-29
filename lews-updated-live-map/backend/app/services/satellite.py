"""
Satellite data service — Copernicus Data Space Ecosystem (CDSE) Sentinel-1.

Responsibilities
----------------
* get_access_token()          -> OAuth2 client-credentials token (cached until expiry)
* search_scenes(lat, lon)     -> recent Sentinel-1 GRD scenes covering the point (STAC)
* get_patch(lat, lon, size)   -> small VV+VH array (C,H,W) float32 in [0,1], or None
* get_sentinel1_data(...)     -> debug/metadata endpoint payload

Design rules
------------
* Sentinel-1 (SAR) is preferred for NER — it sees through monsoon cloud.
* Hard timeout on every network call (config.SATELLITE_TIMEOUT_S). On any failure
  the method returns None / an "available: false" payload — prediction then runs
  tabular-only. Nothing here ever raises to the caller.
* Server-side crop only. We fetch a tiny (default 64x64) PNG rendered by the CDSE
  Process API — never a full SAFE product — and cache it under
  data/satellite_cache/{live,train}/.
"""
import io
import json
import logging
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
import numpy as np

from ..core.config import config

logger = logging.getLogger(__name__)

# Evalscript: return VV + VH backscatter, gently stretched into [0,1] for an 8-bit PNG.
_EVALSCRIPT_VVVH = """//VERSION=3
function setup() {
  return { input: ["VV", "VH"], output: { bands: 2, sampleType: "AUTO" } };
}
function evaluatePixel(s) {
  return [Math.min(1, s.VV * 2.5), Math.min(1, s.VH * 5.0)];
}
"""


class SatelliteService:
    def __init__(self):
        self.client_id = config.CDSE_CLIENT_ID
        self.client_secret = config.CDSE_CLIENT_SECRET
        self.enabled = config.SATELLITE_ENABLED and bool(self.client_id and self.client_secret)
        self.timeout = config.SATELLITE_TIMEOUT_S

        self._token: Optional[str] = None
        self._token_exp: float = 0.0

        self.live_dir = Path(config.SATELLITE_CACHE_LIVE_DIR)
        self.train_dir = Path(config.SATELLITE_CACHE_TRAIN_DIR)
        for d in (self.live_dir, self.train_dir):
            d.mkdir(parents=True, exist_ok=True)

        if not self.enabled:
            logger.info("SatelliteService: disabled (no CDSE creds or SATELLITE_ENABLED=false) — tabular-only mode")

    # ------------------------------------------------------------------ token
    async def get_access_token(self) -> Optional[str]:
        """Client-credentials OAuth token, cached in-process until ~60s before expiry."""
        if not (self.client_id and self.client_secret):
            return None
        if self._token and time.time() < self._token_exp - 60:
            return self._token
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.post(
                    config.CDSE_TOKEN_URL,
                    data={
                        "grant_type": "client_credentials",
                        "client_id": self.client_id,
                        "client_secret": self.client_secret,
                    },
                    headers={"Content-Type": "application/x-www-form-urlencoded"},
                )
            if resp.status_code != 200:
                logger.warning(f"CDSE token HTTP {resp.status_code}: {resp.text[:200]}")
                return None
            payload = resp.json()
            self._token = payload["access_token"]
            self._token_exp = time.time() + float(payload.get("expires_in", 600))
            logger.info("CDSE OAuth token acquired")
            return self._token
        except Exception as e:  # noqa: BLE001 — degrade, never raise
            logger.warning(f"CDSE token error: {e}")
            return None

    # ------------------------------------------------------------------ search
    @staticmethod
    def _bbox(lat: float, lon: float, half_deg: float = 0.03) -> List[float]:
        return [lon - half_deg, lat - half_deg, lon + half_deg, lat + half_deg]

    async def search_scenes(self, lat: float, lon: float, days_back: int = 20,
                            end_date: Optional[date] = None,
                            dual_pol_only: bool = False) -> List[Dict[str, Any]]:
        """
        Sentinel-1 GRD scene metadata over the point for the `days_back` window
        ending on `end_date` (default today), via the CDSE OData catalogue (no
        auth required). Metadata only — the actual pixels come from the Process
        API in get_patch(). Non-fatal: returns [] on any error.
        """
        found = await self._search(lat, lon, days_back, end_date, dual_pol_only)
        return found or []

    async def _search(self, lat: float, lon: float, days_back: int, end_date: Optional[date],
                      dual_pol_only: bool) -> Optional[List[Dict[str, Any]]]:
        """search_scenes(), but None when the catalogue could not be asked (vs [] = no scenes)."""
        end = end_date or datetime.now(timezone.utc).date()
        until = datetime(end.year, end.month, end.day, 23, 59, 59, tzinfo=timezone.utc)
        since = until - timedelta(days=days_back)
        flt = (
            "Collection/Name eq 'SENTINEL-1' "
            f"and OData.CSC.Intersects(area=geography'SRID=4326;POINT({lon} {lat})') "
            f"and ContentDate/Start gt {since:%Y-%m-%dT%H:%M:%S}.000Z "
            f"and ContentDate/Start lt {until:%Y-%m-%dT%H:%M:%S}.000Z "
            "and contains(Name,'GRD')"
            # VV+VH products only: the evalscript reads both bands, and the
            # single-pol (1SSV) scenes common before ~2016 have no VH.
            + (" and contains(Name,'_1SDV_')" if dual_pol_only else "")
        )
        params = {"$filter": flt, "$orderby": "ContentDate/Start desc", "$top": 5}
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.get(config.CDSE_CATALOGUE_URL, params=params)
            if resp.status_code != 200:
                logger.warning(f"CDSE OData HTTP {resp.status_code}: {resp.text[:160]}")
                return None
            out = []
            for v in resp.json().get("value", []):
                cd = v.get("ContentDate", {}) or {}
                out.append({
                    "id": v.get("Name"),
                    "datetime": cd.get("Start"),
                    "datetime_end": cd.get("End"),
                    "platform": "sentinel-1",
                    # The pass's ground footprint (GeoJSON) — drawn on the map as
                    # proof of which acquisition covered the point.
                    "footprint": v.get("GeoFootprint"),
                })
            return out
        except Exception as e:  # noqa: BLE001
            logger.warning(f"CDSE OData error: {e}")
            return None

    # ------------------------------------------------------------------ patch
    def _cache_path(self, lat: float, lon: float, size_px: int, train: bool,
                    end_date: date) -> Path:
        base = self.train_dir if train else self.live_dir
        # `end_date` MUST be in the key. It used to be `datetime.now()`, so a
        # patch fetched for a 2015 training event was filed under today's date
        # and later served to a *live* request for the same point — and every
        # historical event on the same day shared one cache slot.
        key = f"s1_{lat:.3f}_{lon:.3f}_{size_px}_{end_date:%Y%m%d}"
        return base / f"{key}.npy"

    @staticmethod
    def _read_meta(cache_path: Path) -> Optional[Dict[str, Any]]:
        """The acquisition record saved beside a cached patch (None for older caches)."""
        try:
            return json.loads(cache_path.with_suffix(".json").read_text())
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    def _write_meta(cache_path: Path, meta: Dict[str, Any]) -> None:
        try:
            cache_path.with_suffix(".json").write_text(json.dumps(meta))
        except OSError as e:
            logger.warning(f"Could not write satellite metadata {cache_path.name}: {e}")

    @staticmethod
    def _scene_meta(scene: Optional[Dict[str, Any]], fetched_at: str,
                    from_dt: datetime, to_dt: datetime) -> Dict[str, Any]:
        scene = scene or {}
        return {"scene_id": scene.get("id"), "acquired": scene.get("datetime"),
                "acquired_end": scene.get("datetime_end"), "footprint": scene.get("footprint"),
                "fetched_at": fetched_at,
                "window": [from_dt.isoformat(), to_dt.isoformat()]}

    async def scene_meta(self, lat: float, lon: float, size_px: int = 64, *, train: bool = False,
                         days_back: int = 20, end_date: Optional[date] = None) -> Optional[Dict[str, Any]]:
        """
        Acquisition record of the patch cached for this point/date, looked up in
        the catalogue (and saved) if the patch predates metadata recording.
        Only for past dates — that imagery can no longer change; a live patch
        without a record is refetched by get_patch() instead.
        """
        end = end_date or datetime.now(timezone.utc).date()
        path = self._cache_path(lat, lon, size_px, train, end)
        meta = self._read_meta(path)
        if meta is not None or not path.exists():
            return meta
        scenes = await self._search(lat, lon, days_back, end, dual_pol_only=True)
        if not scenes:
            return None
        to_dt = datetime(end.year, end.month, end.day, 23, 59, 59, tzinfo=timezone.utc)
        fetched = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()
        meta = self._scene_meta(scenes[0], fetched, to_dt - timedelta(days=days_back), to_dt)
        self._write_meta(path, meta)
        return meta

    @staticmethod
    def _load_cached(path: Path, max_age_h: Optional[float] = 24.0) -> Optional[np.ndarray]:
        if not path.exists():
            return None
        # Historical (training) patches never go stale — the imagery for a past
        # date does not change. Only the live cache expires.
        if max_age_h is not None:
            age_h = (time.time() - path.stat().st_mtime) / 3600.0
            if age_h > max_age_h:
                return None
        try:
            return np.load(path)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Corrupt satellite cache {path.name}: {e}")
            return None

    async def get_patch(
        self,
        lat: float,
        lon: float,
        size_px: int = 64,
        *,
        train: bool = False,
        days_back: int = 20,
        end_date: Optional[date] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Return {'patch': np.ndarray(C,H,W) float32 [0,1], 'sensor', 'scene_id',
        'acquired', 'cached', 'bbox'} or None if unavailable.

        `end_date` is the date the imagery should be current AS OF — required for
        training/backfill so a historical event is not scored against imagery
        captured years later. Defaults to today (live inference).
        """
        end = end_date or datetime.now(timezone.utc).date()
        historical = end < datetime.now(timezone.utc).date()

        cache_path = self._cache_path(lat, lon, size_px, train, end)
        cached = self._load_cached(cache_path, max_age_h=None if historical else 24.0)
        meta = self._read_meta(cache_path) if cached is not None else None
        # A live patch cached before acquisition records were kept can't say
        # which pass it came from (a newer one may have flown since) — refetch.
        if cached is not None and meta is None and not historical and self.enabled:
            cached = None
        if cached is not None:
            meta = meta or {}
            return {
                "patch": cached.astype(np.float32),
                "sensor": "Sentinel-1",
                "scene_id": meta.get("scene_id"),
                "acquired": meta.get("acquired"),
                "acquired_end": meta.get("acquired_end"),
                "footprint": meta.get("footprint"),
                "fetched_at": meta.get("fetched_at"),
                "window": meta.get("window"),
                "cached": True,
                "bbox": self._bbox(lat, lon),
                "end_date": end.isoformat(),
                "reason": "loaded from local cache",
            }

        if not self.enabled:
            return None

        token = await self.get_access_token()
        if not token:
            return None

        scenes = await self._search(lat, lon, days_back, end, dual_pol_only=True)
        if scenes == []:
            # The catalogue answered: no VV+VH scene in the window. The Process
            # API would render an empty (all-zero) patch, which the CNN-2D would
            # then score as if it were imagery.
            logger.info(f"No dual-pol Sentinel-1 scene within {days_back} d before {end} at {lat:.3f},{lon:.3f}")
            return None
        scenes = scenes or []
        # Search window ends on `end`, not on "now".
        to_dt = datetime(end.year, end.month, end.day, 23, 59, 59, tzinfo=timezone.utc)
        from_dt = to_dt - timedelta(days=days_back)
        body = {
            "input": {
                "bounds": {
                    "bbox": self._bbox(lat, lon),
                    "properties": {"crs": "http://www.opengis.net/def/crs/EPSG/0/4326"},
                },
                "data": [{
                    "type": "sentinel-1-grd",
                    "dataFilter": {
                        "timeRange": {
                            "from": from_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                            "to": to_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        },
                        # VV+VH tiles only (the evalscript reads both); a
                        # single-pol tile made the whole request fail with 400.
                        "polarization": "DV",
                        # The latest pass wins (the API default, stated so the
                        # catalogue's newest scene is the one reported).
                        "mosaickingOrder": "mostRecent",
                    },
                    "processing": {"backCoeff": "GAMMA0_TERRAIN", "orthorectify": True},
                }],
            },
            "output": {
                "width": size_px,
                "height": size_px,
                "responses": [{"identifier": "default", "format": {"type": "image/png"}}],
            },
            "evalscript": _EVALSCRIPT_VVVH,
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.post(
                    config.CDSE_PROCESS_URL,
                    json=body,
                    headers={"Authorization": f"Bearer {token}", "Accept": "image/png"},
                )
                if resp.status_code == 401:
                    # The token expired while the request was in flight (they
                    # live ~10 min): get a fresh one and retry once.
                    self._token, self._token_exp = None, 0.0
                    token = await self.get_access_token()
                    if token:
                        resp = await client.post(
                            config.CDSE_PROCESS_URL, json=body,
                            headers={"Authorization": f"Bearer {token}", "Accept": "image/png"})
            if resp.status_code != 200:
                logger.warning(f"CDSE Process HTTP {resp.status_code}: {resp.text[:200]}")
                return None
            arr = self._png_to_array(resp.content)
            if arr is None:
                return None
            if not np.any(arr):
                logger.info(f"Sentinel-1 patch at {lat:.3f},{lon:.3f} as of {end} is empty — no data")
                return None
            meta = self._scene_meta(scenes[0] if scenes else None,
                                    datetime.now(timezone.utc).isoformat(), from_dt, to_dt)
            try:
                np.save(cache_path, arr)
                self._write_meta(cache_path, meta)
            except OSError as e:
                logger.warning(f"Could not write satellite cache {cache_path.name}: {e}")
            return {
                "patch": arr,
                "sensor": "Sentinel-1",
                **meta,
                "cached": False,
                "bbox": self._bbox(lat, lon),
                "end_date": end.isoformat(),
                "reason": "fetched from CDSE Process API",
            }
        except httpx.TimeoutException:
            logger.warning(f"CDSE Process timeout after {self.timeout}s")
            return None
        except Exception as e:  # noqa: BLE001
            logger.warning(f"CDSE Process error: {e}")
            return None

    @staticmethod
    def _png_to_array(content: bytes) -> Optional[np.ndarray]:
        """Decode a 2-band (VV,VH) PNG into float32 (C,H,W) in [0,1]."""
        try:
            from PIL import Image
        except Exception:
            logger.warning("Pillow not available — cannot decode satellite patch")
            return None
        try:
            img = Image.open(io.BytesIO(content))
            a = np.asarray(img).astype(np.float32) / 255.0
            if a.ndim == 2:                       # single band -> duplicate
                a = np.stack([a, a], axis=0)
            elif a.ndim == 3:                     # (H,W,C) -> (C,H,W), keep first 2
                a = np.transpose(a, (2, 0, 1))[:2]
            if a.shape[0] == 1:
                a = np.concatenate([a, a], axis=0)
            return np.ascontiguousarray(a[:2], dtype=np.float32)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Patch decode error: {e}")
            return None

    # ------------------------------------------------------------------ misc
    async def get_sentinel1_data(self, bbox: str, start_date: str, end_date: str) -> Dict[str, Any]:
        """Debug endpoint payload — lists matching scene metadata."""
        try:
            parts = [float(x) for x in bbox.split(",")]
            lon = (parts[0] + parts[2]) / 2.0
            lat = (parts[1] + parts[3]) / 2.0
        except Exception:
            lat, lon = 26.0, 93.0
        scenes = await self.search_scenes(lat, lon)
        return {
            "source": "Copernicus CDSE Sentinel-1",
            "enabled": self.enabled,
            "bbox": bbox,
            "start_date": start_date,
            "end_date": end_date,
            "scenes": scenes,
            "status": "ok" if scenes else "no-scenes-or-unavailable",
            "queried_at": datetime.now(timezone.utc).isoformat(),
        }

    def status(self) -> Dict[str, Any]:
        return {
            "provider": "Copernicus Data Space Ecosystem",
            "sensor": "Sentinel-1 GRD (VV+VH)",
            "enabled": self.enabled,
            "credentials_present": bool(self.client_id and self.client_secret),
            "timeout_s": self.timeout,
            "token_cached": bool(self._token and time.time() < self._token_exp),
            "live_cache": str(self.live_dir),
            "train_cache": str(self.train_dir),
        }

    # `get_terrain_features()` was removed. It returned a fixed
    # {slope_proxy: 28.0, elevation_m: 450.0, aspect_deg: 180.0} for every point
    # on earth, labelled "fallback", and nothing called it. Real terrain comes
    # from TerrainService (AWS Terrain Tiles DEM, ~30 m).
