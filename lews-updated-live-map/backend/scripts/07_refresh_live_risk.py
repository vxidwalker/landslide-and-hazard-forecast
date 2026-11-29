#!/usr/bin/env python3
"""
Rescan every lat/long of every district (data/processed/district_scores.npz +
the per-district riskiest/moderate/safest summary in district_live.json, with
alert mode) and the risk grid (data/raw/risk_grid.json) against current
weather/precursor/seismic conditions.

The server already does this on timers (app/main.py: the district scan every
DISTRICT_REFRESH_S — 2 h — and the grid every RISK_GRID_REFRESH_S — 3 h).
This script is the same call for driving it from an external scheduler
(cron / Windows Task Scheduler), or for a one-off refresh. The first run also
builds the district grid (data/processed/district_grid.npz), sampling the DEM once.

Alert mode runs here too: a district reaching SEVERE/CRITICAL is written to the
alert log and — when AUTO_ALERT_ON_HIGH_RISK and the Settings toggle allow —
dispatched to the configured phone.

Usage:
    python scripts/07_refresh_live_risk.py [--state "Sikkim"]
"""
import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.core.config import config
from app.services.district_monitor import DistrictMonitor
from app.services.prediction import PredictionService


async def run(state):
    print("=" * 70)
    print("REFRESH LIVE RISK" + (f" — {state}" if state else ""))
    print("=" * 70)

    service = PredictionService()
    if not service.model_loaded:
        print("\nModel not loaded — nothing to score with.")
        print(f"  expected at: {config.OUTPUT_MODEL_PATH}")
        print("  train with:  python scripts/03_train_model.py")
        return 1

    monitor = DistrictMonitor(service)
    if state:
        result = {"districts": await monitor.refresh(state), "grid": {"available": False,
                                                                     "reason": "skipped (--state)"}}
        result["available"] = result["districts"].get("available")
    else:
        result = await monitor.refresh_all()

    for layer, unit, path, block in (
        ("districts", "points", config.DISTRICT_LIVE_PATH, config.DISTRICT_BLOCK_DEG),
        ("grid", "cells", config.RISK_GRID_PATH, config.RISK_GRID_BLOCK_DEG),
    ):
        r = result[layer]
        print(f"\n[{layer}] {path}  (one live read per {block} deg block)")
        if not r.get("available"):
            print(f"  SKIPPED: {r.get('reason')}")
            continue
        print(f"  {r[unit]} {unit} rescored across {r['blocks']} blocks")
        if r["blocks_failed"]:
            print(f"  {r['blocks_failed']} block(s) had no live read and kept their previous values")
        print(f"  generated_at: {r['generated_at']}")

    d = result["districts"]
    if d.get("available"):
        alerts = d.get("alerts") or {}
        print(f"\n[alert mode] in alert: {d.get('alerting') or 'none'}")
        if alerts.get("raised"):
            print(f"  raised: {alerts['raised']}  dispatch: {alerts.get('dispatch')}")
        if alerts.get("cleared"):
            print(f"  cleared: {alerts['cleared']}")
    return 0 if result.get("available") else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", help="rescore one state only (e.g. Sikkim)")
    sys.exit(asyncio.run(run(ap.parse_args().state)))
