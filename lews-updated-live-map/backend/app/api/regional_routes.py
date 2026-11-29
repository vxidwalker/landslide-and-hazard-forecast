"""
Regional time-series / seasonal-forecast endpoints, for the global catalogue
(2-degree regions) and north-eastern India (states). Live inputs: NASA POWER,
Open-Meteo and OpenWeather (services/regional_forecast.py).
"""
import logging
import math
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, HTTPException, Query

from ..services.regional_forecast import RegionalUnavailable, regional_forecast

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/regional", tags=["regional-forecast"])
DATASET = Query("global", pattern="^(global|ner)$", description="global = 2-degree catalogue regions, ner = NE-India states")


def _ok(data: Any) -> dict:
    return {"status": "success", "data": data, "timestamp": datetime.now(timezone.utc).isoformat()}


def _run(fn, *args, **kw):
    try:
        return _ok(fn(*args, **kw))
    except RegionalUnavailable as e:
        raise HTTPException(status_code=503, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:  # noqa: BLE001
        logger.exception("regional forecast error")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/status")
def regional_status():
    """Both datasets' model cards (test vs baselines, interval coverage) and the live-map state."""
    return _run(regional_forecast.status)


@router.get("/point")
def regional_point(lat: float = Query(..., ge=-90.0, le=90.0), lon: float = Query(..., ge=-180.0, le=180.0),
                   dataset: str = DATASET):
    """The region holding the point: history, 2016-17 backtest, live inputs, this-month nowcast, 12-month outlook."""
    if not (math.isfinite(lat) and math.isfinite(lon)):
        raise HTTPException(status_code=422, detail="coordinates must be finite numbers")
    return _run(regional_forecast.point, dataset, lat, lon)


@router.get("/live-map")
def regional_live_map(dataset: str = DATASET, refresh: bool = Query(False)):
    """Every region's live nowcast for this month (cached; refreshed in the background when stale)."""
    return _run(regional_forecast.live_map, dataset, force=refresh)
