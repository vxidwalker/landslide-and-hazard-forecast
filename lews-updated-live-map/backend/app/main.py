import asyncio
import contextlib
import json
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware

from .api.catalog_routes import router as catalog_router
from .api.regional_routes import router as regional_router
from .api.emergency_routes import router as emergency_router
from .api.routes import district_monitor, prediction_service, router
from .api.websocket import MAX_CLIENT_MESSAGE_BYTES, websocket_manager
from .core.config import config
from .services.risk_store import risk_store

logging.basicConfig(
    # getattr(logging, "BOGUS") would raise at import time; a bad LOG_LEVEL now
    # falls back to INFO instead of taking the whole app down.
    level=getattr(logging, config.LOG_LEVEL, logging.INFO),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
)
logger = logging.getLogger(__name__)


async def _district_scan_loop():
    """
    Rescans every lat/long of every district (with alert mode) every
    DISTRICT_REFRESH_S — 2 h — so the district points never go stale.

    Due-time is taken from the last full scan on disk, so a restart doesn't
    rescan early (or wait a full cycle late), and a manual "rescore all" pushes
    the next automatic one back. A failed scan is retried after 10 min. Each
    iteration is guarded: one bad run logs and the loop carries on.
    """
    while True:
        wait = district_monitor.seconds_until_due()
        if wait > 0:
            await asyncio.sleep(min(wait, 300))    # re-check: a manual scan moves the due time
            continue
        try:
            r = await district_monitor.refresh(only_if_due=True)
            if r.get("available"):
                logger.info(f"live district scan: {r['points']} points / {r['blocks']} blocks "
                            f"({r['blocks_failed']} kept previous values) in {r['seconds']}s")
                if r.get("alerting"):
                    logger.warning(f"alert mode: {len(r['alerting'])} district(s) in alert: {r['alerting']}")
            elif not r.get("skipped"):
                logger.warning(f"live district scan failed: {r.get('reason')}")
        except Exception as e:  # noqa: BLE001
            logger.warning(f"live district scan failed: {e}")


def _bootstrap_risk_db() -> None:
    """Create the risk database; on its first start, copy the pre-database history in."""
    if not risk_store.ensure():
        return
    if risk_store.get_meta('imported_at'):
        return
    summary = district_monitor.backfill_store()
    summary['grid_scans'] = risk_store.import_grid_file()
    risk_store.set_meta('imported_at', datetime.now(timezone.utc).replace(microsecond=0).isoformat())
    risk_store.set_meta('import_summary', json.dumps(summary))
    logger.info(f"risk database: imported existing history {summary}")


async def _site_data_prefetch_loop():
    """
    Keeps every scan block's vegetation (MODIS) and Sentinel-1 readings cached
    — the district scan reads only the cache, so slow services never hold it
    up. Composites change every 16 days and S1 revisits every ~6, so every 6 h
    is plenty; cached blocks cost nothing.
    """
    await asyncio.sleep(60)
    while True:
        try:
            r = await district_monitor.prefetch_site_data()
            logger.info(f"site-data prefetch: {r}")
        except Exception as e:  # noqa: BLE001
            logger.warning(f"site-data prefetch failed: {e}")
        await asyncio.sleep(6 * 3600)


async def _risk_grid_refresh_loop():
    """Rescores the inspector's ~18 km risk grid every RISK_GRID_REFRESH_S."""
    await asyncio.sleep(300)      # let the district scan have the weather quota first
    while True:
        try:
            r = await prediction_service.regenerate_risk_grid()
            if r.get("available"):
                logger.info(f"live grid refreshed: {r['cells']} cells / {r['blocks']} blocks "
                            f"({r['blocks_failed']} kept previous values)")
            else:
                logger.info(f"live grid refresh skipped: {r.get('reason')}")
        except Exception as e:  # noqa: BLE001
            logger.warning(f"live grid refresh failed: {e}")
        await asyncio.sleep(config.RISK_GRID_REFRESH_S)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # `@app.on_event("startup")` is deprecated; lifespan is the supported hook.
    logger.info("Starting Landslide Early Warning System...")
    logger.info(f"Data directory: {config.DATA_DIR}")
    for d in (config.SATELLITE_CACHE_LIVE_DIR, config.SATELLITE_CACHE_TRAIN_DIR,
              config.PROCESSED_DIR, config.MODEL_DIR):
        Path(d).mkdir(parents=True, exist_ok=True)
    model_ok = Path(config.OUTPUT_MODEL_PATH).exists()
    logger.info(f"Model package: {'FOUND' if model_ok else 'MISSING — run scripts/03_train_model.py'}")
    logger.info(f"Satellite (CDSE): {'enabled' if config.SATELLITE_ENABLED and config.CDSE_CLIENT_ID else 'disabled'}")
    logger.info(f"Twilio alerts: {'configured' if config.TWILIO_ACCOUNT_SID and config.ALERT_PHONE_NUMBER else 'mock mode'}")
    logger.info(f"CORS origins: {config.CORS_ORIGINS}")
    try:
        # Before the scan loops, so imported history precedes the first live scan.
        await asyncio.to_thread(_bootstrap_risk_db)
        logger.info(f"Risk database: {config.RISK_DB_PATH if risk_store.enabled else 'disabled'}")
    except Exception:  # noqa: BLE001 — the app runs without it
        logger.exception("risk database bootstrap failed")

    tasks = []
    if config.RISK_GRID_AUTO_REFRESH:
        logger.info(f"live district scan: every {config.DISTRICT_REFRESH_S:.0f}s "
                    f"(next in {district_monitor.seconds_until_due():.0f}s); "
                    f"risk grid: every {config.RISK_GRID_REFRESH_S:.0f}s")
        tasks = [asyncio.create_task(_district_scan_loop()),
                 asyncio.create_task(_risk_grid_refresh_loop()),
                 asyncio.create_task(_site_data_prefetch_loop())]
    else:
        logger.info("live auto-refresh: disabled (RISK_GRID_AUTO_REFRESH=false)")

    logger.info("System ready.")
    yield
    logger.info("Shutting down.")
    for t in tasks:
        t.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await t
    # Drop queued live-refresh reads so shutdown doesn't wait for a whole
    # refresh's worth of weather calls; in-flight ones end at their timeouts.
    prediction_service._refresh_pool.shutdown(wait=False, cancel_futures=True)


app = FastAPI(
    title="Landslide Early Warning System",
    description="AI-powered platform for landslide prediction in NER, India",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# `allow_origins=["*"]` together with `allow_credentials=True` is rejected by
# every browser (the spec forbids the wildcard on credentialed requests), so the
# old configuration silently broke cross-origin calls while looking permissive.
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PATCH", "OPTIONS"],
    allow_headers=["*"],
)
# The live lattice payloads (~9.7k sites) are ~2-3 MB of JSON; gzip cuts ~85%.
app.add_middleware(GZipMiddleware, minimum_size=2048)

app.include_router(router)
# Second Risk Map tab: the separate catalog fatality-risk model (scripts/10-12).
app.include_router(catalog_router)
# Regional time series + seasonal forecast (global regions, NE-India states), live weather inputs.
app.include_router(regional_router)
# SDMA directory + rerouted calls, recorded-landslide layer (main map).
app.include_router(emergency_router)


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """
    Server -> client push channel.

    Client messages are NOT rebroadcast. The previous implementation piped any
    received text straight to every connected dashboard, so an anonymous client
    could fabricate alerts for every operator watching.
    """
    if not await websocket_manager.connect(websocket):
        return
    try:
        await websocket.send_text(json.dumps({
            "type": "hello",
            "server_time": datetime.now(timezone.utc).isoformat(),
            "clients": websocket_manager.count,
        }))
        while True:
            raw = await websocket.receive_text()
            if len(raw) > MAX_CLIENT_MESSAGE_BYTES:
                await websocket.close(code=1009)   # message too big
                break
            try:
                msg = json.loads(raw)
                kind = msg.get("type") if isinstance(msg, dict) else None
            except (ValueError, AttributeError):
                kind = raw.strip().lower() or None

            if kind == "ping":
                await websocket.send_text(json.dumps({
                    "type": "pong",
                    "server_time": datetime.now(timezone.utc).isoformat(),
                }))
            else:
                await websocket.send_text(json.dumps({
                    "type": "error",
                    "detail": "This channel is receive-only; only {\"type\":\"ping\"} is accepted.",
                }))
    except WebSocketDisconnect:
        pass
    except Exception as e:  # noqa: BLE001
        # Anything other than a clean disconnect used to leave the socket in the
        # active set forever.
        logger.warning(f"WebSocket error: {e}")
    finally:
        await websocket_manager.disconnect(websocket)


@app.get("/")
async def root():
    return {
        "name": "Landslide Early Warning System",
        "version": "1.0.0",
        "status": "running",
        "region": "North Eastern Region, India",
    }


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "model_loaded": Path(config.OUTPUT_MODEL_PATH).exists(),
        "websocket_clients": websocket_manager.count,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host=config.HOST, port=config.PORT, reload=config.DEBUG)
