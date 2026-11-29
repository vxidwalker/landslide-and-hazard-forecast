"""
Routing service.

* check_connectivity(lat, lon)      -> is the point near a usable road corridor?
* get_best_route(s_lat,s_lon,e_lat,e_lon) -> safest suggested route as GeoJSON.

Bhuvan (ISRO) routing is attempted first when BHUVAN_API_TOKEN is set. On any
failure we fall back to a corridor-based heuristic: snap both endpoints to the
nearest NER highway corridor (data/raw/corridors.geojson) and route along it,
preferring corridors whose `status` is `open`. Never raises.
"""
import json
import logging
import math
from math import atan2, cos, radians, sin, sqrt
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

from ..core.config import config

logger = logging.getLogger(__name__)

_TOWNS = [
    {"name": "Gangtok", "lat": 27.33, "lon": 88.62}, {"name": "Shillong", "lat": 25.58, "lon": 91.88},
    {"name": "Aizawl", "lat": 23.73, "lon": 92.72}, {"name": "Itanagar", "lat": 27.10, "lon": 93.62},
    {"name": "Imphal", "lat": 24.82, "lon": 93.95}, {"name": "Guwahati", "lat": 26.14, "lon": 91.74},
    {"name": "Kohima", "lat": 25.67, "lon": 94.11}, {"name": "Agartala", "lat": 23.83, "lon": 91.29},
    {"name": "Dimapur", "lat": 25.91, "lon": 93.73}, {"name": "Silchar", "lat": 24.82, "lon": 92.80},
]

# Multiplier applied to a corridor's snap-in + snap-out distance when choosing
# which corridor to route along. Higher = less preferred.
#
# `closed`/`blocked` were MISSING from this table, so they fell through to the
# old 1.5 default — cheaper than `seasonal` (1.8) and far cheaper than `high`
# (3.0). An impassable road was therefore ranked safer than a seasonally
# restricted one, on an evacuation-routing endpoint.
_STATUS_PENALTY = {
    "open": 1.0,
    "watch": 1.4,
    "seasonal": 1.8,
    "restricted": 2.5,
    "high": 3.0,
    "closed": float("inf"),
    "blocked": float("inf"),
}
# Unknown statuses are treated as worse than `watch` but usable.
_UNKNOWN_STATUS_PENALTY = 2.0


def _haversine(lat1, lon1, lat2, lon2) -> float:
    R = 6371.0
    dlat, dlon = radians(lat2 - lat1), radians(lon2 - lon1)
    a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    return 2 * R * atan2(sqrt(a), sqrt(1 - a))


class RoutingService:
    def __init__(self):
        self.token = config.BHUVAN_API_TOKEN
        self.base_url = config.BHUVAN_ROUTING_URL
        self._corridors: Optional[dict] = None

    # ------------------------------------------------------------- corridors
    def load_corridors(self) -> dict:
        if self._corridors is not None:
            return self._corridors
        path = Path(config.CORRIDORS_GEOJSON_PATH)
        empty = {"type": "FeatureCollection", "features": []}
        if path.exists():
            try:
                # Explicit encoding: the default is the ANSI code page on
                # Windows, which fails on non-ASCII corridor names.
                self._corridors = json.loads(path.read_text(encoding='utf-8'))
                logger.info(f"Loaded {len(self._corridors.get('features', []))} corridors")
            except Exception as e:  # noqa: BLE001
                logger.error(f"corridors.geojson is unreadable ({e}) — continuing without corridors")
                self._corridors = empty
        else:
            logger.warning(f"corridors.geojson not found at {path}")
            self._corridors = empty
        return self._corridors

    def list_corridors(self) -> List[Dict[str, Any]]:
        out = []
        for feat in self.load_corridors().get("features", []):
            props = feat.get("properties", {})
            out.append({
                "id": props.get("id"),
                "name": props.get("name"),
                "status": (props.get("status") or "open").lower(),
                "coordinates": feat.get("geometry", {}).get("coordinates", []),
            })
        return out

    def corridor_status_near(self, lat: float, lon: float, max_km: float = 25.0) -> List[Dict[str, Any]]:
        hits = []
        for c in self.list_corridors():
            nearest, nidx = None, 0
            for i, (lon2, lat2) in enumerate(c.get("coordinates") or []):
                d = _haversine(lat, lon, lat2, lon2)
                if nearest is None or d < nearest:
                    nearest, nidx = d, i
            if nearest is not None and nearest <= max_km:
                hits.append({**c, "distance_km": round(nearest, 2), "nearest_vertex_idx": nidx})
        hits.sort(key=lambda x: x["distance_km"])
        return hits

    # ---------------------------------------------------------- connectivity
    async def check_connectivity(self, lat: float, lon: float) -> Dict:
        town = self._nearest_town(lat, lon)
        nearby = self.corridor_status_near(lat, lon, max_km=40.0)
        nearest = nearby[0] if nearby else None
        return {
            "connected": bool(nearby),
            "nearest_town": town["name"],
            "nearest_town_km": town["distance_km"],
            "distance_km": nearest["distance_km"] if nearest else None,
            "nearest_road_km": nearest["distance_km"] if nearest else None,
            "nearest_corridor": nearest["name"] if nearest else None,
            "status": nearest["status"] if nearest else "isolated",
            "road_type": "National Highway" if nearest else None,
            "nearby_corridors": nearby[:5],
        }

    # ---------------------------------------------------------------- route
    async def get_best_route(self, s_lat: float, s_lon: float,
                             e_lat: float, e_lon: float) -> Dict:
        if self.token:
            bhuvan = await self._bhuvan_route(s_lat, s_lon, e_lat, e_lon)
            if bhuvan:
                return bhuvan
        return self._corridor_route(s_lat, s_lon, e_lat, e_lon)

    # Backwards-compatible alias
    async def get_shortest_path(self, lat1, lon1, lat2, lon2) -> Dict:
        return await self.get_best_route(lat1, lon1, lat2, lon2)

    async def _bhuvan_route(self, s_lat, s_lon, e_lat, e_lon) -> Optional[Dict]:
        try:
            async with httpx.AsyncClient(timeout=15) as client:
                resp = await client.get(self.base_url, params={
                    "lat1": s_lat, "lon1": s_lon, "lat2": e_lat, "lon2": e_lon,
                    "token": self.token,
                })
            if resp.status_code != 200:
                logger.warning(f"Bhuvan routing HTTP {resp.status_code}: {resp.text[:150]}")
                return None
            try:
                data = resp.json()
            except Exception:
                logger.warning("Bhuvan routing returned non-JSON — using fallback")
                return None
            geom = _extract_bhuvan_geometry(data)
            if not geom:
                return None
            dist = _line_length_km(geom)
            return {
                "provider": "bhuvan",
                "connected": True,
                "summary": f"ISRO Bhuvan route · ~{dist:.1f} km",
                "distance_km": round(dist, 2),
                "corridor_used": None,
                "geojson": _line_feature(geom, {"provider": "bhuvan"}),
                "raw": data,
            }
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Bhuvan routing error: {e}")
            return None

    def _corridor_route(self, s_lat, s_lon, e_lat, e_lon) -> Dict:
        def direct(reason: str) -> Dict:
            geom = [[s_lon, s_lat], [e_lon, e_lat]]
            dist = _haversine(s_lat, s_lon, e_lat, e_lon)
            return {
                "provider": "direct",
                "connected": False,
                "summary": f"{reason} — direct bearing ~{dist:.1f} km",
                "distance_km": round(dist, 2),
                "corridor_used": None,
                "geojson": _line_feature(geom, {"provider": "direct"}),
            }

        corridors = self.list_corridors()
        if not corridors:
            return direct("No corridor data")

        # Pick the corridor that minimises (snap-in + snap-out) distance, weighted
        # by a status penalty so `open` roads win over restricted ones. A closed
        # corridor has an infinite penalty and is never selected.
        best = None
        for c in corridors:
            coords = c.get("coordinates") or []
            if len(coords) < 2:
                continue
            penalty = _STATUS_PENALTY.get(c.get("status"), _UNKNOWN_STATUS_PENALTY)
            if not math.isfinite(penalty):
                continue                      # closed / blocked — not an option
            si, sd = _nearest_vertex(coords, s_lat, s_lon)
            ei, ed = _nearest_vertex(coords, e_lat, e_lon)
            cost = (sd + ed) * penalty
            if best is None or cost < best["cost"]:
                best = {"c": c, "si": si, "ei": ei, "sd": sd, "ed": ed, "cost": cost}

        if best is None:
            # Every corridor was degenerate (<2 vertices) or closed. `best["c"]`
            # on the None here used to raise TypeError out of the endpoint.
            return direct("No usable corridor (all closed or degenerate)")

        c = best["c"]
        coords = c["coordinates"]
        lo, hi = sorted((best["si"], best["ei"]))
        spine = coords[lo:hi + 1]
        if best["si"] > best["ei"]:
            spine = list(reversed(spine))
        geom = [[s_lon, s_lat], *spine, [e_lon, e_lat]]
        dist = _line_length_km(geom)
        return {
            "provider": "corridor-heuristic",
            "connected": True,
            "summary": (f"Via {c['name']} ({c['status']}) · ~{dist:.1f} km · "
                        f"{best['sd']:.1f} km to join, {best['ed']:.1f} km from exit"),
            "distance_km": round(dist, 2),
            "corridor_used": {"id": c["id"], "name": c["name"], "status": c["status"]},
            "join_distance_km": round(best["sd"], 2),
            "exit_distance_km": round(best["ed"], 2),
            "geojson": _line_feature(geom, {
                "provider": "corridor-heuristic",
                "corridor": c["name"], "status": c["status"],
            }),
        }

    # --------------------------------------------------------------- helpers
    @staticmethod
    def _nearest_town(lat: float, lon: float) -> Dict:
        best = None
        for t in _TOWNS:
            d = _haversine(lat, lon, t["lat"], t["lon"])
            if best is None or d < best["distance_km"]:
                best = {"name": t["name"], "distance_km": round(d, 2)}
        return best or {"name": "Unknown", "distance_km": 0.0}

    _haversine = staticmethod(_haversine)


# ---------------------------------------------------------------- module utils
def _nearest_vertex(coords: List[List[float]], lat: float, lon: float):
    best_i, best_d = 0, float("inf")
    for i, (lon2, lat2) in enumerate(coords):
        d = _haversine(lat, lon, lat2, lon2)
        if d < best_d:
            best_i, best_d = i, d
    return best_i, best_d


def _line_length_km(coords: List[List[float]]) -> float:
    return sum(
        _haversine(coords[i][1], coords[i][0], coords[i + 1][1], coords[i + 1][0])
        for i in range(len(coords) - 1)
    )


def _line_feature(coords: List[List[float]], props: dict) -> dict:
    return {
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "geometry": {"type": "LineString", "coordinates": coords},
            "properties": props,
        }],
    }


def _extract_bhuvan_geometry(data: Any) -> Optional[List[List[float]]]:
    """Best-effort pull of a coordinate list out of whatever Bhuvan returns."""
    if isinstance(data, dict):
        if data.get("type") == "FeatureCollection":
            for f in data.get("features", []):
                g = f.get("geometry", {})
                if g.get("type") == "LineString":
                    return g["coordinates"]
        g = data.get("geometry")
        if isinstance(g, dict) and g.get("type") == "LineString":
            return g["coordinates"]
        for k in ("route", "coordinates", "path", "points"):
            v = data.get(k)
            if isinstance(v, list) and v and isinstance(v[0], (list, tuple)) and len(v[0]) == 2:
                return [[float(p[0]), float(p[1])] for p in v]
    return None
