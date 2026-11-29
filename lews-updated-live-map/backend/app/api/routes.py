import asyncio
import json
import logging
import math
import threading
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator

from ..core.config import config
from ..services.alerts import alert_service
from ..services.data_processor import data_processor
from ..services.district_monitor import DistrictMonitor
from ..services.prediction import PredictionService
from ..services.regions import region_index
from ..services.risk_store import risk_store
from ..services.routing import RoutingService
from ..services.satellite import SatelliteService
from ..services.weather import weather_service
from ..utils.helpers import calculate_distance as _haversine_km
from ..utils.helpers import risk_bands_payload, risk_level

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["api"])

# Risk bands that warrant paging a real phone — from config, so this cannot
# drift away from PredictionService's scale.
ALERT_LEVELS = set(config.ALERT_LEVELS)

# Services (shared singletons where one instance must be reused).
prediction_service = PredictionService()
# Live district-wise site prediction + alert mode (the map's pins and the globe).
district_monitor = DistrictMonitor(prediction_service)
satellite_service = SatelliteService()
routing_service = RoutingService()

# Nearest-cell lookup structures, built once from the risk grid.
_grid_lock = threading.Lock()
_grid_cells: Optional[List[dict]] = None
_grid_coords: Optional[np.ndarray] = None
_grid_source: Optional[dict] = None
GRID_NOTE = ('nearest ~18 km grid cell, rescored against live weather on a timer '
             '(slope is a coarse terrain class) — call /predict/location for a point score')


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def _ok(data: Any) -> dict:
    return {"status": "success", "data": data, "timestamp": _utcnow()}


# ============================================
# REQUEST MODELS
# ============================================

def _check_as_of(v: Optional[date]) -> Optional[date]:
    """A replay date must be in the past (today is live mode) and not before REPLAY_MIN_DATE."""
    if v is None:
        return v
    lo = date.fromisoformat(config.REPLAY_MIN_DATE)
    today = datetime.now(timezone.utc).date()
    if v < lo:
        raise ValueError(f"as_of must be on or after {lo.isoformat()}")
    if v >= today:
        raise ValueError("as_of must be a past date — leave it out for a live prediction")
    return v


class LocationRequest(BaseModel):
    latitude: float = Field(..., ge=-90.0, le=90.0)
    longitude: float = Field(..., ge=-180.0, le=180.0)
    user_id: Optional[str] = Field(None, max_length=64)
    # Score this exact point's DEM slope (~30 m) instead of the ~18 km grid cell's.
    fine_terrain: bool = False
    # With fine_terrain: read weather/precursors/Sentinel-1 here (e.g. the
    # district centre, to match /predict/district-surface) instead of the point.
    context_latitude: Optional[float] = Field(None, ge=-90.0, le=90.0)
    context_longitude: Optional[float] = Field(None, ge=-180.0, le=180.0)
    # Replay: score the conditions as of the end of this past day (YYYY-MM-DD)
    # from archived weather, the USGS catalogue and that date's Sentinel-1.
    as_of: Optional[date] = None

    @field_validator('latitude', 'longitude', 'context_latitude', 'context_longitude')
    @classmethod
    def _finite(cls, v):
        # Pydantic's ge/le accept NaN (every comparison with NaN is False), and a
        # NaN coordinate propagates all the way into the model as a silent 0.
        if v is not None and not math.isfinite(v):
            raise ValueError("coordinate must be a finite number")
        return v

    @field_validator('as_of')
    @classmethod
    def _past_date(cls, v):
        return _check_as_of(v)


class DistrictSurfaceRequest(BaseModel):
    latitude: float = Field(..., ge=-90.0, le=90.0)
    longitude: float = Field(..., ge=-180.0, le=180.0)
    radius_km: float = Field(5.0, gt=0.0, le=15.0)
    spacing_m: float = Field(300.0, ge=100.0, le=1000.0)
    as_of: Optional[date] = None

    @field_validator('as_of')
    @classmethod
    def _past_date(cls, v):
        return _check_as_of(v)


class RouteRequest(BaseModel):
    start_lat: float = Field(..., ge=-90.0, le=90.0)
    start_lon: float = Field(..., ge=-180.0, le=180.0)
    end_lat: float = Field(..., ge=-90.0, le=90.0)
    end_lon: float = Field(..., ge=-180.0, le=180.0)


class AlertRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1500)
    risk_level: str = "MODERATE"
    include_call: bool = True
    include_sms: bool = True
    location: Optional[str] = Field(None, max_length=200)
    latitude: Optional[float] = Field(None, ge=-90.0, le=90.0)
    longitude: Optional[float] = Field(None, ge=-180.0, le=180.0)


class FieldReportRequest(BaseModel):
    location: str = Field(..., min_length=1, max_length=200)
    description: str = Field(..., min_length=1, max_length=4000)
    severity: str = "MODERATE"
    latitude: Optional[float] = Field(None, ge=-90.0, le=90.0)
    longitude: Optional[float] = Field(None, ge=-180.0, le=180.0)


class SettingsPatch(BaseModel):
    auto_alerts: Optional[bool] = None
    voice_alerts: Optional[bool] = None
    high_risk_threshold: Optional[float] = Field(None, ge=0.0, le=1.0)
    refresh_interval_s: Optional[int] = Field(None, ge=15, le=3600)
    dark_map: Optional[bool] = None


# ============================================
# PREDICTION ENDPOINTS
# ============================================

@router.post("/predict/location")
async def predict_location(request: LocationRequest):
    """
    Predict landslide risk for a specific location — live, or as of a past
    date with `as_of` (replay).
    """
    try:
        context = None
        if request.context_latitude is not None and request.context_longitude is not None:
            context = (request.context_latitude, request.context_longitude)
        result = await prediction_service.predict(
            request.latitude, request.longitude,
            fine_terrain=request.fine_terrain, context=context, as_of=request.as_of,
        )
        return _ok(result)
    except Exception as e:
        logger.exception("Prediction error")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/predict/district-surface")
async def predict_district_surface(request: DistrictSurfaceRequest):
    """
    Ensemble scored on a grid across a district footprint (slope per cell from
    the DEM, weather/precursors shared), split into within-district highest /
    moderate / lowest zones. `as_of` replays a past date.
    """
    try:
        result = await prediction_service.district_surface(
            request.latitude, request.longitude, request.radius_km, request.spacing_m,
            as_of=request.as_of,
        )
        return _ok(result)
    except Exception as e:
        logger.exception("District surface error")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/predict/user-location")
async def predict_user_location(request: LocationRequest):
    """
    Predict risk for the user's GPS position, and auto-dispatch an alert on the
    top bands.
    """
    if request.as_of is not None:
        # This endpoint pages a real phone; a replayed past date must never do that.
        raise HTTPException(status_code=400, detail="as_of (replay) is not accepted here — "
                                                    "this endpoint dispatches live alerts; "
                                                    "use /predict/location for a replay")
    try:
        result = await prediction_service.predict_user_location(
            request.latitude, request.longitude, request.user_id or "anonymous"
        )

        # Auto-alert only on SEVERE/CRITICAL, only when enabled, and only once
        # per cooldown window per ~5 km cell. Without the cooldown a client
        # polling its GPS placed a phone call on every fix.
        level = result.get('risk_level')
        settings = data_processor.get_settings()
        if (level in ALERT_LEVELS
                and config.AUTO_ALERT_ON_HIGH_RISK
                and settings.get('auto_alerts', True)):
            alert = await alert_service.send_alert(
                f"{level} landslide risk at {request.latitude:.4f}, {request.longitude:.4f} "
                f"(score {result.get('ensemble_score', 0):.2f}). {result.get('recommendation', '')}",
                risk_level=level,
                include_call=bool(settings.get('voice_alerts', False)) or level == "CRITICAL",
                latitude=request.latitude,
                longitude=request.longitude,
                respect_cooldown=True,
            )
            result['alert_dispatched'] = alert
            if not alert.get('skipped'):
                stored = data_processor.push_alert({
                    "level": level,
                    "title": f"{level} risk @ {request.latitude:.3f},{request.longitude:.3f}",
                    "message": result.get('recommendation', 'Elevated landslide risk detected'),
                    "location": f"{request.latitude:.4f}, {request.longitude:.4f}",
                    "latitude": request.latitude, "longitude": request.longitude,
                    "dispatch": {"mode": alert.get("mode"), "success": alert.get("success")},
                })
                await _push_ws({"type": "alert", "alert": stored})

        return _ok(result)
    except Exception as e:
        logger.exception("User prediction error")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/predict/forecast")
async def predict_forecast(request: LocationRequest):
    """
    Forward risk curve — P(landslide in L days) from a lead-time conditioned
    attention model. Answers "will this become dangerous?", not just "is it now?".
    With `as_of`: the curve issued at the end of that past day, plus the rain
    that actually fell afterwards (`observed_after`).
    """
    try:
        return _ok(await prediction_service.forecast(request.latitude, request.longitude,
                                                     as_of=request.as_of))
    except Exception as e:
        logger.exception("Forecast error")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/predict/high-risk-areas")
async def get_high_risk_areas(limit: int = Query(2000, ge=1, le=2000)):
    """
    Each district's riskiest, moderate and safest live point, riskiest first —
    picked from a scan of every lat/long in the district, repeated every 2 h.
    These used to be the recorded landslide inventory's lat/longs.
    """
    try:
        areas = await asyncio.to_thread(district_monitor.ranked_areas)
        return _ok({"areas": areas[:limit], "count": min(len(areas), limit),
                    "total": len(areas), "timestamp": _utcnow()})
    except Exception as e:
        logger.exception("High risk areas error")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/predict/high-risk-areas/refresh")
async def refresh_high_risk_areas():
    """
    Force an immediate live rescore of every district's lattice (with alert
    mode) and the risk grid instead of waiting for the background loop's next
    tick (main.py's `_live_risk_refresh_loop`, every RISK_GRID_REFRESH_S).
    Synchronous — it takes minutes, not something to trigger from polling;
    POST /districts/live/refresh starts the same thing in the background.
    """
    try:
        result = await district_monitor.refresh_all()
        if not result.get("available"):
            reasons = "; ".join(f"{k}: {result[k].get('reason')}" for k in ("districts", "grid"))
            raise HTTPException(status_code=503, detail=reasons or "refresh unavailable")
        return _ok(result)
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Live refresh error")
        raise HTTPException(status_code=500, detail=str(e))


# ============================================
# REPLAY — recorded landslides to replay
# ============================================

_replay_lock = threading.Lock()
_replay_events: Optional[List[Dict]] = None


def _load_replay_events() -> List[Dict]:
    """
    Recorded NER landslides (ner_landslides.csv, NASA GLC 2007-2017) inside the
    real state polygons (the file's "NER" also covers Bangladesh / Myanmar),
    deadliest first, each flagged `in_training` when the same event (point and
    date) is a positive row of the attention model's training set.
    """
    global _replay_events
    with _replay_lock:
        if _replay_events is not None:
            return _replay_events
        import pandas as pd

        def text(v):
            return None if v is None or (isinstance(v, float) and math.isnan(v)) else (str(v).strip() or None)

        inv = pd.read_csv(config.NER_LANDSLIDES_CSV_PATH)
        positives = set()
        tpath = Path(config.TEMPORAL_DATASET_PATH)
        if tpath.exists():
            t = pd.read_csv(tpath, usecols=['latitude', 'longitude', 'date', 'landslide_occurred'])
            t = t[t['landslide_occurred'] == 1]
            positives = {(round(float(a), 3), round(float(b), 3), str(d)[:10])
                         for a, b, d in zip(t['latitude'], t['longitude'], t['date'])}
        regions = region_index()
        lo = date.fromisoformat(config.REPLAY_MIN_DATE)
        out = []
        for r in inv.to_dict('records'):
            try:
                lat, lon = float(r['latitude']), float(r['longitude'])
                day = date.fromisoformat(str(r['date'])[:10])
            except (TypeError, ValueError):
                continue
            if day < lo:
                continue
            where = regions.locate(lat, lon)
            if not where['in_region']:
                continue
            fat = r.get('fatalities')
            fat = None if fat is None or (isinstance(fat, float) and math.isnan(fat)) else int(fat)
            out.append({
                "id": text(r.get('id')),
                "date": day.isoformat(),
                "title": text(r.get('location')) or text(r.get('title')) or f"{where['state']} landslide",
                "state": where['state'],
                "nearest_district": (where.get('nearest_hq') or {}).get('district'),
                "trigger": text(r.get('trigger')),
                "size": text(r.get('size')),
                "fatalities": fat,
                "latitude": round(lat, 5), "longitude": round(lon, 5),
                "in_training": (round(lat, 3), round(lon, 3), day.isoformat()) in positives,
            })
        out.sort(key=lambda e: e['date'], reverse=True)
        out.sort(key=lambda e: e['fatalities'] or 0, reverse=True)
        _replay_events = out
        return out


@router.get("/predict/replay-events")
async def get_replay_events(limit: int = Query(80, ge=1, le=1000),
                            unseen_only: bool = False):
    """Recorded landslides to replay with `as_of`, deadliest first."""
    try:
        events = await asyncio.to_thread(_load_replay_events)
    except Exception as e:
        logger.exception("Replay events error")
        raise HTTPException(status_code=500, detail=f"could not read the landslide inventory: {e}")
    if unseen_only:
        events = [e for e in events if not e['in_training']]
    return _ok({
        "events": events[:limit], "total": len(events),
        "in_training": sum(e['in_training'] for e in events),
        "min_date": config.REPLAY_MIN_DATE,
        "note": ("in_training = the event is a positive row of the attention model's training "
                 "set; replaying it is in-sample. The others were never seen in training."),
    })


# ============================================
# RISK DATABASE (services/risk_store.py)
# ============================================

@router.get("/risk-db/status")
async def risk_db_status():
    """Size, coverage and retention of the risk index database."""
    return _ok(await asyncio.to_thread(risk_store.status))


@router.get("/risk-db/scans")
async def risk_db_scans(layer: Optional[str] = Query(None, pattern='^(district|grid)$'),
                        limit: int = Query(100, ge=1, le=2000)):
    """Stored scans, newest first (`has_point_scores`: per-point rows still on disk)."""
    return _ok({"scans": await asyncio.to_thread(risk_store.scans, layer, limit)})


@router.get("/risk-db/point")
async def risk_db_point(lat: float = Query(..., ge=-90.0, le=90.0),
                        lon: float = Query(..., ge=-180.0, le=180.0),
                        layer: str = Query('district', pattern='^(district|grid)$'),
                        days: float = Query(30, gt=0, le=3650)):
    """Every stored risk index of the stored point nearest to (lat, lon): per scan and per day."""
    if not (math.isfinite(lat) and math.isfinite(lon)):
        raise HTTPException(status_code=400, detail="Coordinates must be finite numbers")
    return _ok(await asyncio.to_thread(risk_store.point_history, lat, lon, layer, days))


@router.get("/risk-db/district")
async def risk_db_district(state: str, district: str, days: float = Query(30, gt=0, le=3650)):
    """One district's stored per-scan stats (max / median / min / mean / p90 / level)."""
    name = _known_state(state)
    return _ok(await asyncio.to_thread(risk_store.district_history, name, district, days))


def _csv_response(rows, filename: str) -> StreamingResponse:
    return StreamingResponse(rows, media_type='text/csv',
                             headers={'Content-Disposition': f'attachment; filename="{filename}"'})


@router.get("/risk-db/scans/{scan_id}/export.csv")
async def risk_db_export_scan(scan_id: int, state: Optional[str] = None, district: Optional[str] = None):
    """Every point's risk index in one scan, as CSV (optionally one state / district)."""
    scan = await asyncio.to_thread(risk_store.scan, scan_id)
    if not scan:
        raise HTTPException(status_code=404, detail=f"no scan {scan_id}")
    if not scan['points'] or scan['pruned']:
        raise HTTPException(status_code=404, detail=(
            f"scan {scan_id} has no per-point scores on disk — "
            + ("pruned after the retention window; use the daily export"
               if scan['pruned'] else "it is a summary-only import")))
    name = _known_state(state) if state else None
    stamp = scan['scanned_at'][:16].replace(':', '').replace('-', '')
    return _csv_response(risk_store.export_scan_csv(scan_id, name, district),
                         f"risk_{scan['layer']}_scan{scan_id}_{stamp}.csv")


@router.get("/risk-db/daily/{day}/export.csv")
async def risk_db_export_daily(day: date, state: Optional[str] = None, district: Optional[str] = None):
    """Every point's peak / low / last risk index on one UTC day, as CSV."""
    name = _known_state(state) if state else None
    return _csv_response(risk_store.export_daily_csv(day, name, district),
                         f"risk_daily_{day.isoformat()}.csv")


# ============================================
# LIVE DISTRICT MONITOR (lattice sites + alert mode)
# ============================================

def _known_state(state: Optional[str]) -> Optional[str]:
    """Canonical state name (case-insensitive name or code), 404 when unknown."""
    if state is None:
        return None
    for s in _load_districts()['states']:
        if state.lower() in (s['name'].lower(), (s.get('code') or '').lower()):
            return s['name']
    raise HTTPException(status_code=404, detail=f"Unknown state: {state}")


@router.get("/districts/live")
async def get_districts_live(state: Optional[str] = None):
    """
    Per-district live summary: the riskiest / moderate / safest point (each
    with its change since the previous scan), stats over every scored point,
    a 48 h history, freshness (`stale`) and alert state; plus the scan cadence.
    """
    name = _known_state(state)
    return _ok(await asyncio.to_thread(district_monitor.snapshot, name))


@router.get("/districts/live/hotspots")
async def get_districts_live_hotspots(state: Optional[str] = None, district: Optional[str] = None):
    """Each district's riskiest / moderate / safest live point, riskiest first."""
    name = _known_state(state)
    points = await asyncio.to_thread(district_monitor.hotspots, name, district)
    return _ok({"count": len(points), "hotspots": points})


@router.get("/districts/live/points")
async def get_districts_live_points(state: str, district: str):
    """Every scanned lat/long of one district with its latest live score."""
    name = _known_state(state)
    data = await asyncio.to_thread(district_monitor.points, name, district)
    if not data.get("available"):
        raise HTTPException(status_code=404, detail=data.get("reason"))
    return _ok(data)


@router.get("/districts/live/field")
async def get_districts_live_field(cell: float = Query(0.05, ge=0.02, le=0.5)):
    """
    Live risk field: the riskiest scanned point of every `cell` x `cell` degree
    cell with its latest score and its percentile among all scored points.
    """
    data = await asyncio.to_thread(district_monitor.live_field, cell)
    if not data.get("available"):
        raise HTTPException(status_code=503, detail=data.get("reason"))
    return _ok(data)


@router.post("/districts/live/refresh")
async def refresh_districts_live(state: Optional[str] = None):
    """
    Start a live rescan of every district (or one state's) in the background,
    alert mode included. It also runs by itself every DISTRICT_REFRESH_S (2 h).
    Poll /districts/live `refresh.running` or listen for the `district_live`
    WebSocket message for completion.
    """
    return _ok(district_monitor.start_refresh(_known_state(state)))


# ============================================
# WEATHER ENDPOINTS
# ============================================

@router.get("/weather/current")
async def get_current_weather(
    lat: float = Query(..., ge=-90.0, le=90.0),
    lon: float = Query(..., ge=-180.0, le=180.0),
):
    try:
        return _ok(await weather_service.get_current_weather_async(lat, lon))
    except Exception as e:
        logger.exception("Weather error")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/weather/forecast")
async def get_weather_forecast(
    lat: float = Query(..., ge=-90.0, le=90.0),
    lon: float = Query(..., ge=-180.0, le=180.0),
    days: int = Query(7, ge=1, le=16),
):
    try:
        return _ok(await weather_service.get_forecast_async(lat, lon, days))
    except Exception as e:
        logger.exception("Forecast error")
        raise HTTPException(status_code=500, detail=str(e))


# ============================================
# ROUTING ENDPOINTS
# ============================================

@router.get("/routing/connectivity")
async def check_road_connectivity(
    lat: float = Query(..., ge=-90.0, le=90.0),
    lon: float = Query(..., ge=-180.0, le=180.0),
):
    try:
        return _ok(await routing_service.check_connectivity(lat, lon))
    except Exception as e:
        logger.exception("Connectivity error")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/routing/shortest-path")
async def get_shortest_path(request: RouteRequest):
    """Best safe route between two coordinates (Bhuvan → corridor heuristic)."""
    try:
        return _ok(await routing_service.get_best_route(
            request.start_lat, request.start_lon, request.end_lat, request.end_lon
        ))
    except Exception as e:
        logger.exception("Routing error")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/routing/best-route")
async def get_best_route(request: RouteRequest):
    """Alias of /routing/shortest-path — 'best safe route' wording used by the UI."""
    return await get_shortest_path(request)


@router.get("/routing/corridors")
async def list_road_corridors(include_geometry: bool = Query(False)):
    """
    NER highway corridors. Geometry is opt-in: the full vertex list per corridor
    is a large payload and most callers only need id/name/status.
    """
    try:
        corridors = routing_service.list_corridors()
        if not include_geometry:
            corridors = [{k: v for k, v in c.items() if k != 'coordinates'} for c in corridors]
        return _ok({"corridors": corridors, "count": len(corridors)})
    except Exception as e:
        logger.exception("Corridors error")
        raise HTTPException(status_code=500, detail=str(e))


# ============================================
# SATELLITE ENDPOINTS
# ============================================

@router.get("/satellite/sentinel1")
async def get_sentinel1_data(
    bbox: str = Query(..., description="min_lon,min_lat,max_lon,max_lat"),
    start_date: str = Query(..., description="YYYY-MM-DD"),
    end_date: str = Query(..., description="YYYY-MM-DD"),
):
    try:
        return _ok(await satellite_service.get_sentinel1_data(bbox, start_date, end_date))
    except Exception as e:
        logger.exception("Satellite error")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/satellite/status")
async def get_satellite_status():
    """CDSE Sentinel-1 configuration + token cache state (debug)."""
    return _ok(satellite_service.status())


@router.get("/satellite/snapshot")
async def get_satellite_snapshot(
    lat: float = Query(..., ge=-90.0, le=90.0),
    lon: float = Query(..., ge=-180.0, le=180.0),
    as_of: Optional[date] = Query(None, description="past date YYYY-MM-DD (replay); omit for live"),
):
    """
    The Sentinel-1 image the CNN-2D scores at a point (exactly its input), the
    CNN-2D score, and the acquisition record: satellite, scene ID, acquisition
    time, pass footprint, when LEWS fetched it, and ESA's catalogue link.
    """
    if not (math.isfinite(lat) and math.isfinite(lon)):
        raise HTTPException(status_code=422, detail="coordinates must be finite numbers")
    try:
        as_of = _check_as_of(as_of)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    try:
        return _ok(await prediction_service.satellite_snapshot(lat, lon, as_of))
    except Exception as e:
        logger.exception("Satellite snapshot error")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/satellite/patch-meta")
async def get_satellite_patch_meta(
    lat: float = Query(..., ge=-90.0, le=90.0),
    lon: float = Query(..., ge=-180.0, le=180.0),
):
    """Fetch (or load cached) a Sentinel-1 patch and return its metadata only."""
    info = await satellite_service.get_patch(lat, lon, size_px=64)
    if not info:
        return _ok({"available": False,
                    "reason": "no patch (disabled, no scene, or network failure)"})
    patch = info.pop("patch", None)
    if patch is not None:
        info["shape"] = list(patch.shape)
        info["available"] = True
    return _ok(info)


# ============================================
# ALERT ENDPOINTS
# ============================================

async def _push_ws(payload: dict):
    """Broadcast without letting a WebSocket problem fail the HTTP request."""
    try:
        from .websocket import websocket_manager
        await websocket_manager.broadcast_json(payload)
    except Exception as e:  # noqa: BLE001
        logger.debug(f"WebSocket broadcast skipped: {e}")


@router.get("/alerts")
async def list_alerts(limit: int = Query(100, ge=1, le=200)):
    try:
        return _ok(data_processor.list_alerts(limit=limit))
    except Exception as e:
        logger.exception("List alerts error")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/alerts/trigger")
async def trigger_alert(request: AlertRequest):
    """
    Manually dispatch an alert via Twilio (or mock) and store it in the log.

    Manual dispatch is deliberately NOT rate limited — an operator pressing the
    button means it.
    """
    try:
        loc = request.location
        if not loc and request.latitude is not None and request.longitude is not None:
            loc = f"{request.latitude:.4f}, {request.longitude:.4f}"
        body = request.message if not loc else f"{request.message} @ {loc}"

        result = await alert_service.send_alert(
            body, request.risk_level, include_call=request.include_call,
            include_sms=request.include_sms,
            latitude=request.latitude, longitude=request.longitude,
        )
        sent = bool(result.get("success"))
        stored = data_processor.push_alert({
            "level": request.risk_level,
            "title": request.message[:120],
            "message": body,
            "location": loc or "NER",
            "latitude": request.latitude, "longitude": request.longitude,
            "dispatch": {"mode": result.get("mode"), "success": sent},
        })
        await _push_ws({"type": "alert", "alert": stored})
        return _ok({
            # `sent` is the truth of whether a channel actually succeeded. The UI
            # used to report "Alert dispatched" unconditionally.
            "sent": sent,
            "mode": result.get("mode"),
            "dispatch": result,
            "alert": stored,
        })
    except Exception as e:
        logger.exception("Alert error")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/alerts/{alert_id}/acknowledge")
async def acknowledge_alert(alert_id: str):
    updated = data_processor.acknowledge_alert(alert_id)
    if not updated:
        raise HTTPException(status_code=404, detail=f"No alert with id {alert_id}")
    await _push_ws({"type": "alert_ack", "alert": updated})
    return _ok(updated)


@router.post("/alerts/restore-dismissed")
async def restore_dismissed_alerts():
    """Bring every alert removed from the dashboard feed back into it."""
    restored = data_processor.restore_dismissed_alerts()
    if restored:
        await _push_ws({"type": "alert_feed", "restored": restored})
    return _ok({"restored": restored})


@router.post("/alerts/{alert_id}/dismiss")
async def dismiss_alert(alert_id: str):
    """Remove an alert from the dashboard feed. It stays in the log (Alert Hub)."""
    updated = data_processor.set_alert_dismissed(alert_id, True)
    if not updated:
        raise HTTPException(status_code=404, detail=f"No alert with id {alert_id}")
    await _push_ws({"type": "alert_feed", "alert": updated})
    return _ok(updated)


@router.post("/alerts/{alert_id}/restore")
async def restore_alert(alert_id: str):
    """Undo a dismiss: put the alert back in the dashboard feed."""
    updated = data_processor.set_alert_dismissed(alert_id, False)
    if not updated:
        raise HTTPException(status_code=404, detail=f"No alert with id {alert_id}")
    await _push_ws({"type": "alert_feed", "alert": updated})
    return _ok(updated)


@router.get("/alerts/status")
async def get_alert_status():
    """Alert channel status — live (Twilio) vs mock."""
    return _ok(alert_service.status())


# ============================================
# FIELD REPORTS
# ============================================

@router.get("/reports")
async def list_field_reports(limit: int = Query(100, ge=1, le=500)):
    return _ok(data_processor.list_field_reports(limit=limit))


@router.post("/reports")
async def submit_field_report(request: FieldReportRequest):
    """
    Persist a field observation. The Reports page used to drop these on the
    floor while telling the surveyor the report had been queued.
    """
    stored = data_processor.push_field_report(request.model_dump())
    return _ok(stored)


# ============================================
# SETTINGS
# ============================================

@router.get("/settings")
async def get_settings():
    return _ok(data_processor.get_settings())


@router.patch("/settings")
async def update_settings(patch: SettingsPatch):
    """Persist operator settings. The Settings page used to only show a toast."""
    changes = {k: v for k, v in patch.model_dump().items() if v is not None}
    return _ok(data_processor.save_settings(changes))


# ============================================
# DASHBOARD / MODEL
# ============================================

@router.get("/dashboard/summary")
async def get_dashboard_summary():
    try:
        summary = await data_processor.get_dashboard_summary()
        # The same live scan the map shows — one number, one source.
        totals = await asyncio.to_thread(district_monitor.totals)
        summary['monitored_points'] = totals['points']
        summary['scored_points'] = totals['scored']
        summary['point_bands'] = totals['bands']
        summary['districts_in_alert'] = await asyncio.to_thread(district_monitor.alerting_count)
        return _ok(summary)
    except Exception as e:
        logger.exception("Dashboard error")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/models/status")
async def get_model_status():
    try:
        return _ok(prediction_service.get_model_status())
    except Exception as e:
        logger.exception("Model status error")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/models/metrics")
async def get_model_metrics():
    """
    Real held-out metrics from the last training run, or available=False.

    The Analytics page used to render invented precision/recall/AUC numbers for
    every member; this is where the true ones come from.
    """
    metrics = data_processor.model_metrics()
    if not metrics:
        return _ok({
            "available": False,
            "reason": "no metrics.json — run backend/scripts/03_train_model.py",
        })
    return _ok({"available": True, **metrics})


@router.get("/models/risk-bands")
async def get_risk_bands():
    """The canonical 5-tier scale, so the frontend mirrors rather than copies it."""
    return _ok({"bands": risk_bands_payload()})


# ============================================
# GEO
# ============================================

_DISTRICTS_CACHE: Dict[str, Any] = {}


def _load_districts() -> dict:
    """NER state -> district hierarchy (data/raw/ner_districts.json), cached."""
    if _DISTRICTS_CACHE:
        return _DISTRICTS_CACHE
    path = config.RAW_DIR / 'ner_districts.json'
    if not path.exists():
        logger.warning(f"ner_districts.json missing at {path}")
        return {"states": [], "default_radius_km": 5, "state_count": 0, "total_districts": 0}
    try:
        raw = json.loads(path.read_text(encoding='utf-8'))
    except Exception as e:  # noqa: BLE001
        logger.error(f"ner_districts.json unreadable: {e}")
        return {"states": [], "default_radius_km": 5, "state_count": 0, "total_districts": 0}

    radius = raw.get('default_radius_km', 5)
    states = []
    for st in raw.get('states', []):
        name = st.get('name')
        if not name:
            continue
        districts = []
        for d in st.get('districts', []):
            if not d.get('name'):
                continue
            districts.append({
                **d,
                "state": name,
                "radius_km": d.get('radius_km', radius),
                "address": f"{d.get('hq', d['name'])}, {d['name']} District, {name}, India",
            })
        states.append({
            "name": name, "code": st.get('code'),
            "center": st.get('center'),
            "district_count": len(districts),
            "districts": sorted(districts, key=lambda x: x['name']),
        })
    _DISTRICTS_CACHE.update({
        "states": sorted(states, key=lambda s: s['name']),
        "default_radius_km": radius,
        "state_count": len(states),
        "total_districts": sum(s['district_count'] for s in states),
    })
    return _DISTRICTS_CACHE


@router.get("/geo/regions")
async def get_regions(state: Optional[str] = None):
    """NER administrative hierarchy for the map drill-down."""
    try:
        data = _load_districts()
        if state:
            match = next((s for s in data['states']
                          if s['name'].lower() == state.lower()
                          or (s.get('code') or '').lower() == state.lower()), None)
            if not match:
                raise HTTPException(status_code=404, detail=f"Unknown state: {state}")
            return _ok(match)
        return _ok(data)
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Regions error")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/geo/risk-grid")
async def get_risk_grid_summary(
    min_risk: float = Query(0.3, ge=0.0, le=1.0),
    limit: int = Query(500, ge=1, le=5000),
):
    """Subset of risk_grid cells for map overlays."""
    try:
        grid = data_processor.load_risk_grid()
        cells = []
        for c in grid.get('cells', []):
            try:
                r = float(c.get('risk', 0))
            except (TypeError, ValueError):
                continue
            if r >= min_risk:
                cells.append(c)
        cells.sort(key=lambda c: float(c.get('risk', 0)), reverse=True)
        return {
            "bbox": grid.get("bbox"),
            "cellSize": grid.get("cellSize"),
            "count": len(cells[:limit]),
            "total": len(cells),
            "cells": cells[:limit],
        }
    except Exception as e:
        logger.exception("Risk grid error")
        raise HTTPException(status_code=500, detail=str(e))


def _ensure_grid_loaded():
    global _grid_cells, _grid_coords, _grid_source
    grid = data_processor.load_risk_grid()
    with _grid_lock:
        # Rebuild whenever data_processor hands back a different grid object
        # (TTL expiry, or invalidated by a risk-grid refresh). This used to
        # build once per process, so the inspector's spatial prior never moved.
        if grid is _grid_source:
            return
        cells = [c for c in grid.get('cells', []) if c.get('lat') is not None
                 and c.get('lon') is not None]
        _grid_cells = cells
        _grid_coords = (np.array([[c['lat'], c['lon']] for c in cells], dtype=np.float64)
                        if cells else None)
        _grid_source = grid


@router.get("/geo/live-context")
async def get_live_context(
    lat: float = Query(..., ge=-90.0, le=90.0),
    lon: float = Query(..., ge=-180.0, le=180.0),
    radius_km: float = Query(30.0, ge=1.0, le=200.0),
    include_geometry: bool = Query(False, description="Return full corridor vertex lists"),
):
    """
    Unified geo-hazard, road connectivity and weather context for pointer drags.

    Fast path: nearest risk-grid cell + cached weather. No model inference.
    """
    if not math.isfinite(lat) or not math.isfinite(lon):
        raise HTTPException(status_code=400, detail="Coordinates must be finite numbers")
    try:
        _ensure_grid_loaded()

        risk_data = {
            'risk_score': None,
            'risk_level': 'UNKNOWN',
            'slope_deg': None,
            'factor_of_safety': None,
            'is_unstable': None,
            'distance_to_cell_km': None,
            'as_of': None,
            'source': 'none',
            # This endpoint reads the precomputed grid; it does not run the
            # ensemble. The old response carried rf_score/cnn_score keys that
            # were always 0.0, which read as "the models scored this zero".
            'note': GRID_NOTE,
        }

        if _grid_coords is not None and len(_grid_coords) > 0:
            # cos(lat) scaling so "nearest" is nearest on the ground; raw squared
            # degrees over-weighted longitude by ~11% at NER latitudes.
            k = math.cos(math.radians(lat))
            d2 = ((_grid_coords[:, 0] - lat) ** 2
                  + ((_grid_coords[:, 1] - lon) * k) ** 2)
            cell = _grid_cells[int(np.argmin(d2))]
            score = float(cell.get('risk', 0.0) or 0.0)
            fs = cell.get('fs')
            risk_data = {
                'risk_score': round(score, 3),
                # One scale for the whole system. This block used its own
                # 0.70/0.45/0.25 thresholds, so a 0.72 cell read CRITICAL here
                # and HIGH in the predict panel.
                'risk_level': risk_level(score),
                'slope_deg': round(float(cell.get('slope', 0.0) or 0.0), 1),
                'factor_of_safety': round(float(fs), 3) if fs is not None else None,
                'is_unstable': (float(fs) < 1.0) if fs is not None else None,
                'cell_center': {'lat': cell['lat'], 'lon': cell['lon']},
                'distance_to_cell_km': round(_haversine_km(lat, lon, cell['lat'], cell['lon']), 2),
                # None = this cell still holds the original static snapshot.
                'as_of': cell.get('scored_at'),
                'source': 'risk_grid',
                'note': GRID_NOTE,
            }

        # Corridors within the radius.
        nearby = []
        for c in routing_service.list_corridors():
            coords = c.get('coordinates') or []
            if not coords:
                continue
            min_d, closest_v = float('inf'), None
            for v in coords:
                try:
                    d = _haversine_km(lat, lon, v[1], v[0])
                except (TypeError, IndexError):
                    continue
                if d < min_d:
                    min_d, closest_v = d, v
            if closest_v is not None and min_d <= radius_km:
                entry = {
                    'id': c.get('id', 'Unknown'),
                    'name': c.get('name', 'Highway Corridor'),
                    'status': (c.get('status') or 'open').lower(),
                    'distance_km': round(min_d, 2),
                    'closest_point': closest_v,
                }
                # Full geometry is opt-in — this endpoint is called on every
                # pointer drag, and shipping every vertex of every nearby
                # corridor each time dominated the payload.
                if include_geometry:
                    entry['coordinates'] = coords
                nearby.append(entry)
        nearby.sort(key=lambda x: x['distance_km'])

        # State from real boundaries; nearest place from the 130 district HQs.
        # This was the nearest of 12 hardcoded towns with no distance limit, so
        # a point in Kolkata or the Sundarbans reported "Agartala, Tripura".
        where = region_index().locate(lat, lon)
        hq = where['nearest_hq'] or {}

        # The weather service owns its own bounded, shared cache — routes.py used
        # to keep a second, unbounded one keyed at a different resolution.
        try:
            weather = await weather_service.get_current_weather_async(lat, lon) or {}
        except Exception as e:  # noqa: BLE001
            logger.warning(f"live-context weather unavailable: {e}")
            weather = {}

        nearest_road = nearby[0] if nearby else None
        return _ok({
            "location": {
                "latitude": lat, "longitude": lon,
                # Was a bounding box that took in Bangladesh and Kolkata.
                "in_ner_bounds": where['in_region'],
                "nearest_town": hq.get('name'),
                "state": where['state'],
                "distance_to_town_km": hq.get('distance_km'),
            },
            "risk": risk_data,
            "weather": {
                "precipitation_rate": weather.get('precipitation'),
                "rainfall_24h": weather.get('rainfall_24h'),
                "temperature_c": weather.get('temperature'),
                "humidity_pct": weather.get('humidity'),
                # Open-Meteo reports wind in km/h.
                "wind_speed_kmh": weather.get('wind_speed'),
                "condition": weather.get('condition'),
                "source": weather.get('source', 'unavailable'),
            },
            "road_connectivity": {
                "connected": bool(nearby),
                "nearest_corridor_name": nearest_road['name'] if nearest_road else None,
                "nearest_corridor_status": nearest_road['status'] if nearest_road else None,
                "nearest_corridor_distance_km": nearest_road['distance_km'] if nearest_road else None,
                "nearby_count": len(nearby),
                "corridors": nearby,
            },
        })
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Live context error")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/geo/corridors-geojson")
async def get_corridors_geojson():
    """Raw GeoJSON FeatureCollection of road corridors for MapLibre line layers."""
    try:
        return routing_service.load_corridors()
    except Exception as e:
        logger.exception("Corridors GeoJSON error")
        raise HTTPException(status_code=500, detail=str(e))
