"""
SDMA directory + rerouted calls, and the recorded-landslide layer of the main map.

Every call rings the configured ALERT_PHONE_NUMBER (Twilio) and announces the
authority it was meant for; LEWS never dials an SDMA itself.
"""
import logging
import math
from datetime import datetime, timezone
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field, field_validator

from ..services.alerts import alert_service
from ..services.data_processor import data_processor
from ..services.sdma import sdma_service

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1", tags=["emergency"])


def _ok(data: Any) -> dict:
    return {"status": "success", "data": data, "timestamp": datetime.now(timezone.utc).isoformat()}


class SdmaCallRequest(BaseModel):
    contact_id: str = Field(..., min_length=1, max_length=40)
    latitude: Optional[float] = Field(None, ge=-90.0, le=90.0)
    longitude: Optional[float] = Field(None, ge=-180.0, le=180.0)
    site_name: Optional[str] = Field(None, max_length=160)
    risk_level: Optional[str] = Field(None, max_length=20)
    probability: Optional[float] = Field(None, ge=0.0, le=1.0)

    @field_validator("latitude", "longitude", "probability")
    @classmethod
    def _finite(cls, v):
        if v is not None and not math.isfinite(v):
            raise ValueError("must be a finite number")
        return v


@router.get("/sdma/directory")
def sdma_directory():
    """Every NE state's disaster-management contacts, with source links."""
    return _ok(sdma_service.directory())


@router.get("/sdma/for-point")
def sdma_for_point(lat: float = Query(..., ge=-90.0, le=90.0), lon: float = Query(..., ge=-180.0, le=180.0)):
    """The state / district holding a map dot and the contacts that cover it."""
    if not (math.isfinite(lat) and math.isfinite(lon)):
        raise HTTPException(status_code=422, detail="coordinates must be finite numbers")
    return _ok({**sdma_service.for_point(lat, lon), "twilio": alert_service.status()})


@router.post("/sdma/call")
async def sdma_call(req: SdmaCallRequest):
    """
    'Call' a directory contact: a Twilio voice call to the configured phone that
    says which authority / number it was meant for and where the risk is.
    """
    try:
        plan = sdma_service.prepare_call(req.contact_id, req.latitude, req.longitude,
                                         req.site_name, req.risk_level, req.probability)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    wait = sdma_service.cooldown_remaining(req.contact_id)
    if wait > 0:
        raise HTTPException(status_code=429, detail=f"This contact was just called - wait {wait:.0f} s")
    sdma_service.mark_called(req.contact_id)
    result = await alert_service.call_rerouted(plan["spoken"], {"intended": plan["intended"],
                                                                "risk_level": req.risk_level})
    who = plan["intended"]["short"] or plan["intended"]["label"]
    w = plan["where"]
    stored = data_processor.push_alert({
        "level": (req.risk_level or "INFO").upper(),
        "title": f"Rerouted call: {who} ({plan['intended']['number']})",
        "message": plan["spoken"],
        "location": ", ".join(x for x in (w["site_name"], w["district"], w["state"]) if x) or "NER",
        "latitude": req.latitude, "longitude": req.longitude,
        "dispatch": {"mode": result.get("mode"), "success": bool(result.get("success")),
                     "rerouted_to": result.get("rerouted_to")},
    })
    try:
        from .websocket import websocket_manager
        await websocket_manager.broadcast_json({"type": "alert", "alert": stored})
    except Exception as e:  # noqa: BLE001
        logger.debug(f"WebSocket broadcast skipped: {e}")
    return _ok({"sent": bool(result.get("success")), "mode": result.get("mode"), "dispatch": result,
                "intended": plan["intended"], "spoken": plan["spoken"], "alert": stored})


@router.get("/geo/recorded-landslides")
def recorded_landslides():
    """Recorded NE-India landslides: GSI field-validated inventory + NASA catalogue events (GeoJSON)."""
    return sdma_service.recorded_landslides()
