"""
Fine-resolution terrain (elevation + slope) from the AWS Terrain Tiles
(Terrarium PNG encoding) — the same keyless DEM the frontend drapes in 3D.

Why this exists: the risk grid carries one slope value per ~18 km cell, so every
point inside a district got the same slope and therefore the same ensemble
score. Slope is the input the ensemble is most sensitive to after the
weather/precursor block (≈0.25 on flat ground → ≈0.55 on a 55° face for the same
weather), so sampling the DEM at zoom 12 (~30 m/px in NER) is what lets the
model separate a valley floor from the hillside above it.
"""
import io
import logging
import math
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import requests
from PIL import Image

logger = logging.getLogger(__name__)

TILE_URL = "https://elevation-tiles-prod.s3.amazonaws.com/terrarium/{z}/{x}/{y}.png"
TILE_PX = 256
EARTH_CIRCUMFERENCE_M = 40075016.686
MAX_TILES_PER_REQUEST = 36


class TerrainService:
    def __init__(self, zoom: int = 12, cache_tiles: int = 96, timeout_s: float = 10.0):
        self.zoom = zoom
        self.timeout_s = timeout_s
        self._cache: "OrderedDict[Tuple[int, int], np.ndarray]" = OrderedDict()
        self._cache_size = cache_tiles
        self._lock = threading.Lock()
        self._session = requests.Session()

    # ------------------------------------------------------------ projection
    def _pixel(self, lat: float, lon: float) -> Tuple[float, float]:
        """Global Web-Mercator pixel coordinates at self.zoom."""
        n = TILE_PX * 2 ** self.zoom
        lat_r = math.radians(max(min(lat, 85.0511), -85.0511))
        x = (lon + 180.0) / 360.0 * n
        y = (1.0 - math.log(math.tan(lat_r) + 1.0 / math.cos(lat_r)) / math.pi) / 2.0 * n
        return x, y

    def resolution_m(self, lat: float) -> float:
        return EARTH_CIRCUMFERENCE_M * math.cos(math.radians(lat)) / (TILE_PX * 2 ** self.zoom)

    # ----------------------------------------------------------------- tiles
    def _fetch_tile(self, tx: int, ty: int) -> Optional[np.ndarray]:
        key = (tx, ty)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        try:
            r = self._session.get(TILE_URL.format(z=self.zoom, x=tx, y=ty), timeout=self.timeout_s)
            r.raise_for_status()
            rgb = np.asarray(Image.open(io.BytesIO(r.content)).convert("RGB"), dtype=np.float64)
        except Exception as e:  # noqa: BLE001
            # Not cached: a transient S3 hiccup should not poison the tile.
            logger.warning(f"DEM tile {self.zoom}/{tx}/{ty} unavailable: {e}")
            return None
        elev = rgb[..., 0] * 256.0 + rgb[..., 1] + rgb[..., 2] / 256.0 - 32768.0
        with self._lock:
            self._cache[key] = elev
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        return elev

    # ---------------------------------------------------------------- sample
    def sample(self, points: Sequence[Tuple[float, float]]) -> List[Optional[Dict[str, float]]]:
        """
        Elevation (m) and slope (deg, Horn 3x3) for each (lat, lon).
        Returns None for points whose DEM neighbourhood could not be loaded.
        """
        if not points:
            return []
        px = np.array([self._pixel(lat, lon) for lat, lon in points])
        x0, x1 = int(math.floor(px[:, 0].min())) - 2, int(math.floor(px[:, 0].max())) + 2
        y0, y1 = int(math.floor(px[:, 1].min())) - 2, int(math.floor(px[:, 1].max())) + 2
        tx0, tx1, ty0, ty1 = x0 // TILE_PX, x1 // TILE_PX, y0 // TILE_PX, y1 // TILE_PX
        tiles = [(tx, ty) for ty in range(ty0, ty1 + 1) for tx in range(tx0, tx1 + 1)]
        if len(tiles) > MAX_TILES_PER_REQUEST:
            # Degrade instead of raising: this used to propagate out of
            # district_surface() (which does not catch it) as a 500.
            logger.warning(
                f"Fine terrain skipped — area needs {len(tiles)} DEM tiles "
                f"(max {MAX_TILES_PER_REQUEST})"
            )
            return [None] * len(points)

        with ThreadPoolExecutor(max_workers=min(8, len(tiles))) as pool:
            fetched = list(pool.map(lambda t: self._fetch_tile(*t), tiles))

        mosaic = np.full(((ty1 - ty0 + 1) * TILE_PX, (tx1 - tx0 + 1) * TILE_PX), np.nan)
        for (tx, ty), arr in zip(tiles, fetched):
            if arr is not None:
                r, c = (ty - ty0) * TILE_PX, (tx - tx0) * TILE_PX
                mosaic[r:r + TILE_PX, c:c + TILE_PX] = arr

        ox, oy = tx0 * TILE_PX, ty0 * TILE_PX
        rows, cols = mosaic.shape
        out: List[Optional[Dict[str, float]]] = []
        for (lat, _lon), (x, y) in zip(points, px):
            # math.floor, not int(): int() truncates toward zero, which is off by
            # one for any negative pixel coordinate (longitudes west of the
            # antimeridian tile origin).
            c, r = math.floor(x) - ox, math.floor(y) - oy
            # A negative index would silently wrap to the far edge of the mosaic
            # and return a plausible-looking elevation from the wrong place.
            if r < 1 or c < 1 or r + 1 >= rows or c + 1 >= cols:
                out.append(None)
                continue
            w = mosaic[r - 1:r + 2, c - 1:c + 2]
            if w.shape != (3, 3) or np.isnan(w).any():
                out.append(None)
                continue
            res = self.resolution_m(lat)
            dzdx = ((w[0, 2] + 2 * w[1, 2] + w[2, 2]) - (w[0, 0] + 2 * w[1, 0] + w[2, 0])) / (8 * res)
            dzdy = ((w[2, 0] + 2 * w[2, 1] + w[2, 2]) - (w[0, 0] + 2 * w[0, 1] + w[0, 2])) / (8 * res)
            out.append({
                "elevation_m": float(w[1, 1]),
                "slope_deg": float(math.degrees(math.atan(math.hypot(dzdx, dzdy)))),
            })
        return out

    def point(self, lat: float, lon: float) -> Optional[Dict[str, float]]:
        return self.sample([(lat, lon)])[0]
