"""
Fill the training datasets with REAL vegetation, terrain and satellite inputs.

scripts/05 and 06 build temporal_dataset.csv / forecast_dataset.csv with real
rainfall, soil moisture, temperature and seismic windows, but with placeholders
for the rest (vegetation_cover 0.40, proximity_to_water 0.40, soil types 0, and
coarse slope classes). This script replaces / adds, per row, from the same
fetchers predictions use (services/site_data.py):

  vegetation   ndvi, vegetation_cover   MODIS MOD13Q1 composite that ENDED by the row's date
  terrain      slope_angle_deg (DEM), elevation_m, relief_m
  soil         soil_moisture_deep       ERA5 7-28 cm, last day of the row's own window
  satellite    s1_vv_db, s1_vh_db, s1_available   Sentinel-1 by the row's date (from Oct 2014)

and DROPS the placeholder columns that have no reliable source here
(proximity_to_water, soil_type_*). Cleaning: physically implausible values
become missing, missing stays missing (NaN) — the trainer imputes from the
training medians and records them, so nothing is silently invented.

Also writes Sentinel-1 training patches + manifest for the satellite CNN-2D,
and data/processed/enrichment_report.json (coverage per input).

Run after 05 and 06, before 03:
  py -3.13 scripts/09_enrich_training_data.py [--workers 6]
"""
import argparse
import asyncio
import json
import logging
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.config import config  # noqa: E402
from app.services import site_data  # noqa: E402
from app.services.satellite import SatelliteService  # noqa: E402

logging.basicConfig(level=logging.WARNING, format='%(levelname)s %(name)s: %(message)s')
log = logging.getLogger("enrich")
log.setLevel(logging.INFO)

PLACEHOLDERS = ["proximity_to_water", "soil_type_gravel", "soil_type_sand", "soil_type_silt"]
# Physically plausible ranges; anything outside becomes missing.
RANGES = {"ndvi": (-0.2, 1.0), "vegetation_cover": (0.0, 1.0), "slope_angle_deg": (0.0, 85.0),
          "elevation_m": (-50.0, 8000.0), "relief_m": (0.0, 3000.0), "soil_moisture_deep": (0.0, 0.7),
          "s1_vv_db": (-35.0, 5.0), "s1_vh_db": (-40.0, 0.0)}


def _backup(path: Path):
    bak = path.with_name(path.stem + ".pre-enrich" + path.suffix)
    if not bak.exists():
        shutil.copy2(path, bak)
        log.info(f"backup: {bak.name}")


def _soil_deep(seq_json) -> float:
    try:
        last = json.loads(seq_json)[-1]
        v = float(last[2])                 # daily vars: precip, soil 0-7, soil 7-28, tmax, tmin
        return v if v == v else np.nan
    except Exception:  # noqa: BLE001
        return np.nan


def enrich(workers: int, s1_concurrency: int = 4):
    tpath, fpath = Path(config.TEMPORAL_DATASET_PATH), Path(config.FORECAST_DATASET_PATH)
    t = pd.read_csv(tpath)
    f = pd.read_csv(fpath)
    _backup(tpath); _backup(fpath)
    t['_date'] = pd.to_datetime(t['date']).dt.date
    f['_date'] = pd.to_datetime(f['window_end']).dt.date
    t['_cluster'] = [f"T{i}" for i in range(len(t))]
    f['_cluster'] = (f['latitude'].round(4).astype(str) + '_' + f['longitude'].round(4).astype(str) + '_'
                     + f['event_date'].astype(str) + '_' + f['is_synthetic_negative'].astype(str))
    rows = pd.concat([t.assign(_ds='temporal'), f.assign(_ds='forecast')], ignore_index=True)

    # ---- terrain: one DEM read per distinct point ------------------------------
    pts = rows[['latitude', 'longitude']].round(5).drop_duplicates().values.tolist()
    log.info(f"terrain: {len(pts)} points")
    ter = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(site_data.terrain, la, lo): (la, lo) for la, lo in pts}
        for fu in as_completed(futs):
            ter[futs[fu]] = fu.result()

    # ---- vegetation: one composite list per (point, date cluster) --------------
    clusters = (rows.groupby('_cluster').agg(lat=('latitude', 'first'), lon=('longitude', 'first'),
                                             d0=('_date', 'min'), d1=('_date', 'max'))
                .reset_index().rename(columns={'_cluster': 'cl'}))
    log.info(f"vegetation: {len(clusters)} point/date clusters")
    comps, t0 = {}, time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(site_data.clean_composites, c.lat, c.lon,
                            c.d0 - timedelta(days=site_data.MODIS_WINDOW_DAYS), c.d1): c.cl
                for c in clusters.itertuples()}
        for i, fu in enumerate(as_completed(futs), 1):
            comps[futs[fu]] = fu.result()
            if i % 50 == 0 or i == len(futs):
                log.info(f"  vegetation {i}/{len(futs)} ({time.time() - t0:.0f}s)")

    # ---- satellite: one Sentinel-1 patch per cluster from Oct 2014 -------------
    sat = SatelliteService()
    s1, patches = {}, {}
    need = clusters[clusters['d0'] >= site_data.S1_FIRST_DATE]
    log.info(f"satellite: {len(need)} clusters in the Sentinel-1 era "
             f"(service {'on' if sat.enabled else 'OFF — no CDSE credentials'})")

    async def run_s1():
        sem = asyncio.Semaphore(max(1, s1_concurrency))

        async def one(c):
            async with sem:
                # The cluster's EARLIEST date: imagery every row of it could have had.
                stats, info = await site_data.satellite_async(sat, c.lat, c.lon, c.d0, train=True)
                s1[c.cl] = stats
                if info is not None and stats.get('s1_available'):
                    patches[c.cl] = sat._cache_path(c.lat, c.lon, 64, True, c.d0).name
                if len(s1) % 50 == 0:
                    log.info(f"  satellite {len(s1)}/{len(need)}")
        await asyncio.gather(*(one(c) for c in need.itertuples()))
    t0 = time.time()
    asyncio.run(run_s1())
    log.info(f"  satellite done in {time.time() - t0:.0f}s: "
             f"{sum(1 for v in s1.values() if v.get('s1_available'))} with a usable dual-pol patch")

    # ---- assemble ---------------------------------------------------------------
    def fill(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        tr = [ter.get((round(a, 5), round(b, 5))) or {} for a, b in zip(df['latitude'], df['longitude'])]
        df['slope_angle_deg'] = [x.get('slope_deg', np.nan) if x.get('status') == 'ok' else np.nan for x in tr]
        df['elevation_m'] = [x.get('elevation_m', np.nan) if x.get('status') == 'ok' else np.nan for x in tr]
        df['relief_m'] = [x.get('relief_m', np.nan) if x.get('status') == 'ok' else np.nan for x in tr]
        veg = [site_data.pick_vegetation(comps.get(c), d) for c, d in zip(df['_cluster'], df['_date'])]
        df['ndvi'] = [v['ndvi'] if v['ndvi'] is not None else np.nan for v in veg]
        df['vegetation_cover'] = [v['vegetation_cover'] if v['vegetation_cover'] is not None else np.nan for v in veg]
        df['ndvi_age_days'] = [v['age_days'] if v['age_days'] is not None else np.nan for v in veg]
        df['soil_moisture_deep'] = [_soil_deep(s) for s in df['daily_sequence']]
        st = [s1.get(c) or {} for c in df['_cluster']]
        df['s1_vv_db'] = [x['s1_vv_db'] if x.get('s1_available') else np.nan for x in st]
        df['s1_vh_db'] = [x['s1_vh_db'] if x.get('s1_available') else np.nan for x in st]
        df['s1_available'] = [int(bool(x.get('s1_available'))) for x in st]
        for col, (lo, hi) in RANGES.items():
            bad = df[col].notna() & ~df[col].between(lo, hi)
            if bad.any():
                log.warning(f"{col}: {int(bad.sum())} implausible value(s) set to missing")
                df.loc[bad, col] = np.nan
        return df.drop(columns=[c for c in PLACEHOLDERS if c in df.columns] + ['_date', '_cluster', '_ds'],
                       errors='ignore')

    t_out, f_out = fill(t), fill(f)
    t_out.to_csv(tpath, index=False)
    f_out.to_csv(fpath, index=False)

    # Satellite CNN-2D training set: the temporal rows' own patches with their labels.
    manifest = [{"npy": patches[c], "label": int(y)} for c, y in zip(t['_cluster'], t['landslide_occurred'])
                if c in patches]
    mpath = Path(config.SATELLITE_CACHE_TRAIN_DIR) / 'manifest.json'
    mpath.parent.mkdir(parents=True, exist_ok=True)
    mpath.write_text(json.dumps(manifest, indent=1))

    cols = ['vegetation_cover', 'ndvi', 'slope_angle_deg', 'elevation_m', 'relief_m', 'soil_moisture_deep',
            's1_vv_db', 's1_vh_db']
    report = {"datasets": {}}
    for name, df in (("temporal", t_out), ("forecast", f_out)):
        report["datasets"][name] = {
            "rows": int(len(df)),
            "coverage": {c: round(float(df[c].notna().mean()), 3) for c in cols},
            "s1_available_share": round(float(df['s1_available'].mean()), 3),
            "ranges": {c: [round(float(df[c].min()), 3), round(float(df[c].max()), 3)]
                       for c in cols if df[c].notna().any()},
            "ndvi_age_days_median": float(df['ndvi_age_days'].median()) if df['ndvi_age_days'].notna().any() else None,
        }
    report["cnn2d_patches"] = {"n": len(manifest), "positives": sum(m['label'] for m in manifest)}
    report["dropped_placeholders"] = PLACEHOLDERS
    Path(config.PROCESSED_DIR, 'enrichment_report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--s1-concurrency", type=int, default=4,
                    help="parallel Copernicus requests (lower it if the catalogue times out)")
    a = ap.parse_args()
    enrich(a.workers, a.s1_concurrency)
