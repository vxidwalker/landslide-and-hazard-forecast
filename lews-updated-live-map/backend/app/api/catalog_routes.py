"""
Endpoints for the catalog fatality-risk model (second Risk Map tab).
Kept apart from routes.py: a separate model with its own data and lifecycle.
"""
import logging
import math
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, HTTPException, Query

from ..services.glc_model import ModelUnavailable, glc_model

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/catalog-model", tags=["catalog-model"])

TRACK = Query("pre", pattern="^(pre|post)$", description="pre = pre-impact triage, post = adds landslide size")


def _ok(data: Any) -> dict:
    return {"status": "success", "data": data, "timestamp": datetime.now(timezone.utc).isoformat()}


def _scenario(month: int, trigger: str, setting: str, size: str, track: str) -> dict:
    s = {"month": month, "trigger": trigger, "setting": setting}
    if track == "post":
        s["size"] = size
    return s


def _run(fn, *args):
    try:
        return _ok(fn(*args))
    except ModelUnavailable as e:
        raise HTTPException(status_code=503, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:  # noqa: BLE001
        logger.exception("catalog model error")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/status")
def catalog_status():
    """Model card: target, chronological splits, test metrics vs baselines, tiers, scenario options."""
    return _run(glc_model.status)


@router.get("/grid")
def catalog_grid(
    track: str = TRACK,
    month: int = Query(..., ge=1, le=12),
    trigger: str = Query("downpour", max_length=40),
    setting: str = Query("unknown", max_length=40),
    size: str = Query("medium", max_length=40),
):
    """Fatality probability of every 0.5 degree catalog cell for one scenario."""
    return _run(glc_model.grid, track, _scenario(month, trigger, setting, size, track))


@router.get("/point")
def catalog_point(
    lat: float = Query(..., ge=-90.0, le=90.0),
    lon: float = Query(..., ge=-180.0, le=180.0),
    track: str = TRACK,
    month: int = Query(..., ge=1, le=12),
    trigger: str = Query("downpour", max_length=40),
    setting: str = Query("unknown", max_length=40),
    size: str = Query("medium", max_length=40),
    radius_km: float = Query(150.0, ge=10.0, le=500.0),
):
    """One location: probability, risk tier, SHAP drivers, local support, regional history."""
    if not (math.isfinite(lat) and math.isfinite(lon)):
        raise HTTPException(status_code=422, detail="coordinates must be finite numbers")
    return _run(glc_model.point, lat, lon, track, _scenario(month, trigger, setting, size, track), radius_km)
