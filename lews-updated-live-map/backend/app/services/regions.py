"""
Which part of the covered region (if any) a point is actually in.

State comes from real boundary polygons (data/raw/ner_states.geojson, built by
scripts/00_fetch_ner_boundaries.py) — not from the nearest town, and not from
the inventory's `state` column, which labels Myanmar, Bhutan, Tibet,
Bangladesh and Kolkata events as NER states. West Bengal counts only near the
Darjeeling/Kalimpong/Kurseong hill districts, the part this system covers.
"""
import json
import logging
import math
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..core.config import config

logger = logging.getLogger(__name__)

WB_POLYGON = "West Bengal"
WB_HILLS = "West Bengal Hills"
# The WB hill districts are ~20-30 km across; Siliguri's plains start ~35 km out.
WB_HILLS_RADIUS_KM = 40.0


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = math.radians
    a = (math.sin(r(lat2 - lat1) / 2) ** 2
         + math.cos(r(lat1)) * math.cos(r(lat2)) * math.sin(r(lon2 - lon1) / 2) ** 2)
    return 2 * 6371.0 * math.asin(math.sqrt(a))


def _odd_crossings(x: float, y: float, ring: np.ndarray) -> bool:
    xs, ys = ring[:, 0], ring[:, 1]
    xj, yj = np.roll(xs, 1), np.roll(ys, 1)
    straddles = (ys > y) != (yj > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        x_cross = (xj - xs) * (y - ys) / (yj - ys) + xs
    return bool(np.count_nonzero(straddles & (x < x_cross)) % 2)


def _odd_crossings_many(x: np.ndarray, y: np.ndarray, ring: np.ndarray) -> np.ndarray:
    """_odd_crossings for many points at once (bool per point)."""
    out = np.zeros(x.size, dtype=bool)
    # A point outside the ring's bbox crosses it an even number of times.
    m = np.flatnonzero((x >= ring[:, 0].min()) & (x <= ring[:, 0].max())
                       & (y >= ring[:, 1].min()) & (y <= ring[:, 1].max()))
    if not m.size:
        return out
    xs, ys = ring[:, 0], ring[:, 1]
    xj, yj = np.roll(xs, 1), np.roll(ys, 1)
    chunk = max(256, 4_000_000 // len(ring))       # bound the (points x edges) temporaries
    with np.errstate(divide="ignore", invalid="ignore"):
        for a in range(0, m.size, chunk):
            idx = m[a:a + chunk]
            px, py = x[idx, None], y[idx, None]
            straddles = (ys > py) != (yj > py)
            x_cross = (xj - xs) * (py - ys) / (yj - ys) + xs
            out[idx] = np.count_nonzero(straddles & (px < x_cross), axis=1) % 2 == 1
    return out


def _haversine_km_many(lat: np.ndarray, lon: np.ndarray, lat2: float, lon2: float) -> np.ndarray:
    la, lo, la2, lo2 = np.radians(lat), np.radians(lon), math.radians(lat2), math.radians(lon2)
    a = np.sin((la2 - la) / 2) ** 2 + np.cos(la) * math.cos(la2) * np.sin((lo2 - lo) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


class RegionIndex:
    def __init__(self, states_path: Path, districts_path: Path):
        # name -> list of polygons; each polygon is a list of (N,2) lon/lat rings
        self._states: List[Tuple[str, Tuple[float, float, float, float], List[List[np.ndarray]]]] = []
        for f in _read(states_path).get("features", []):
            name = (f.get("properties") or {}).get("name")
            geom = f.get("geometry") or {}
            polys = geom.get("coordinates") or []
            if geom.get("type") == "Polygon":
                polys = [polys]
            rings = [[np.asarray(r, dtype=float) for r in poly] for poly in polys]
            if not name or not rings:
                continue
            pts = np.vstack([r for poly in rings for r in poly])
            bbox = (pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max())
            self._states.append((name, bbox, rings))
        self._hqs = [
            {"name": d.get("hq") or d["name"], "district": d["name"], "state": s["name"],
             "lat": float(d["lat"]), "lon": float(d["lon"])}
            for s in _read(districts_path).get("states", [])
            for d in s.get("districts", [])
            if d.get("name") and d.get("lat") is not None and d.get("lon") is not None
        ]
        if not self._states:
            logger.warning(f"No state polygons at {states_path} — run scripts/00_fetch_ner_boundaries.py")

    @property
    def available(self) -> bool:
        return bool(self._states)

    @property
    def bounds(self) -> Optional[Tuple[float, float, float, float]]:
        """(min_lon, min_lat, max_lon, max_lat) over every state polygon."""
        if not self._states:
            return None
        boxes = np.array([b for _, b, _ in self._states])
        return (float(boxes[:, 0].min()), float(boxes[:, 1].min()),
                float(boxes[:, 2].max()), float(boxes[:, 3].max()))

    @property
    def hqs(self) -> List[Dict]:
        """Every covered district HQ: {name, district, state, lat, lon}."""
        return list(self._hqs)

    def _polygon_state(self, lat: float, lon: float) -> Optional[str]:
        for name, (x0, y0, x1, y1), polys in self._states:
            if not (x0 <= lon <= x1 and y0 <= lat <= y1):
                continue
            for rings in polys:
                # even-odd over outer ring + holes
                if sum(_odd_crossings(lon, lat, r) for r in rings) % 2:
                    return name
        return None

    def nearest_hq(self, lat: float, lon: float, state: Optional[str] = None) -> Optional[Dict]:
        pool = [h for h in self._hqs if state is None or h["state"] == state]
        if not pool:
            return None
        best = min(pool, key=lambda h: _haversine_km(lat, lon, h["lat"], h["lon"]))
        return {**best, "distance_km": round(_haversine_km(lat, lon, best["lat"], best["lon"]), 1)}

    def locate(self, lat: float, lon: float) -> Dict:
        """
        {'in_region', 'state', 'nearest_hq': {name, district, state, distance_km}}.
        `state` is None outside the covered region; nearest_hq is always the
        closest covered district HQ, so the UI can say how far away it is.
        """
        state = self._polygon_state(lat, lon)
        if state == WB_POLYGON:
            hills = self.nearest_hq(lat, lon, WB_HILLS)
            state = WB_HILLS if hills and hills["distance_km"] <= WB_HILLS_RADIUS_KM else None
        nearest = self.nearest_hq(lat, lon, state) if state else self.nearest_hq(lat, lon)
        return {"in_region": state is not None, "state": state, "nearest_hq": nearest}

    def assign_many(self, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
        """
        locate() for many points at once: index into `self.hqs` of each point's
        district (the nearest HQ within its state), or -1 outside the region.
        Same rules — first matching state polygon, even-odd over the rings, and
        West Bengal only within WB_HILLS_RADIUS_KM of a hill-district HQ.
        """
        lat = np.asarray(lat, dtype=float)
        lon = np.asarray(lon, dtype=float)
        state = np.full(lat.size, None, dtype=object)
        for name, (x0, y0, x1, y1), polys in self._states:
            cand = np.flatnonzero((lon >= x0) & (lon <= x1) & (lat >= y0) & (lat <= y1)
                                  & (state == None))  # noqa: E711 — elementwise on an object array
            if not cand.size:
                continue
            inside = np.zeros(cand.size, dtype=bool)
            for rings in polys:
                parity = np.zeros(cand.size, dtype=bool)
                for ring in rings:
                    parity ^= _odd_crossings_many(lon[cand], lat[cand], ring)
                inside |= parity
            state[cand[inside]] = name

        wb = np.flatnonzero(state == WB_POLYGON)
        if wb.size:
            hills = [h for h in self._hqs if h["state"] == WB_HILLS]
            near = np.full(wb.size, np.inf)
            for h in hills:
                near = np.minimum(near, _haversine_km_many(lat[wb], lon[wb], h["lat"], h["lon"]))
            state[wb] = np.where(near <= WB_HILLS_RADIUS_KM, WB_HILLS, None)

        out = np.full(lat.size, -1, dtype=np.int32)
        for s in {h["state"] for h in self._hqs}:
            pts = np.flatnonzero(state == s)
            hq_idx = [i for i, h in enumerate(self._hqs) if h["state"] == s]
            if not pts.size or not hq_idx:
                continue
            d = np.stack([_haversine_km_many(lat[pts], lon[pts], self._hqs[i]["lat"], self._hqs[i]["lon"])
                          for i in hq_idx])
            out[pts] = np.asarray(hq_idx)[np.argmin(d, axis=0)]
        return out


def _read(path: Path) -> Dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception as e:  # noqa: BLE001
        logger.warning(f"Could not read {path}: {e}")
        return {}


_lock = threading.Lock()
_index: Optional[RegionIndex] = None


def region_index() -> RegionIndex:
    global _index
    with _lock:
        if _index is None:
            _index = RegionIndex(Path(config.NER_STATES_GEOJSON_PATH), Path(config.NER_DISTRICTS_PATH))
        return _index
