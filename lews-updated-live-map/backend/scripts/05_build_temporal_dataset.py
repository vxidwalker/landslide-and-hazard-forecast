#!/usr/bin/env python3
"""
Build a time-series-aware training set: for each real landslide event
(data/raw/ner_landslides.csv — 665 events, 2007-2017, real lat/lon/date) fetch
the trailing rainfall / soil-moisture / temperature window (Open-Meteo archive)
and seismic activity (USGS) ending on the event date, then engineer the
precursor features in config.TEMPORAL_FEATURE_COLS.

This is the "Nepal case" the model was missing: a same-day snapshot can look
calm while the prior week's rainfall accumulation, soil saturation trend,
thermal anomaly or seismic activity were already spiking.

For every positive event we also synthesize a matched NEGATIVE: same location
(so slope/terrain is held constant) but a date shifted by 90-270 days, clear of
every known event at that location, run through the identical feature pipeline.
This gives the model genuine "same place, no trigger" contrast instead of only
"different place" negatives.

Usage:
    py -3.13 scripts/05_build_temporal_dataset.py --limit 150
    py -3.13 scripts/05_build_temporal_dataset.py --limit 665   # full inventory

Network calls are cached in data/processed/temporal_cache.json — re-runs (or a
bigger --limit) only fetch what's missing. Open-Meteo archive + USGS are both
free/keyless with no daily cap for this volume.
"""
import argparse
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from threading import Lock

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.core.config import config
from app.services.weather import WeatherService
from app.services.seismic import SeismicService
from app.services.temporal_features import build_daily_sequence, compute_temporal_features

RANDOM_SEED = 42
MIN_DATE = datetime(1979, 1, 2)
MAX_DATE = datetime.now() - timedelta(days=2)


def load_events(limit: int) -> pd.DataFrame:
    path = Path(config.NER_LANDSLIDES_CSV_PATH)
    df = pd.read_csv(path)
    df = df.dropna(subset=['latitude', 'longitude', 'date'])
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df = df.dropna(subset=['date'])
    df = df[(df['date'] >= MIN_DATE) & (df['date'] <= MAX_DATE)]
    if len(df) > limit:
        df = df.sample(n=limit, random_state=RANDOM_SEED)
    return df.reset_index(drop=True)


SEASON_TOLERANCE_DAYS = 30
MIN_SEPARATION_DAYS = 45


def pick_negative_date(lat: float, lon: float, event_date: datetime,
                       all_events: pd.DataFrame, tries: int = 40):
    """
    A quiet date at the SAME location and in the SAME part of the calendar year.

    The old rule offset by +/- 90-270 days. NER landslides are concentrated in
    the Jun-Sep monsoon, so that offset put essentially every negative in the dry
    season: positives were wet windows, negatives were dry ones, and the model
    could separate them on seasonality alone while appearing to have learned
    precursor dynamics.

    Offsetting by whole years keeps the day-of-year within
    SEASON_TOLERANCE_DAYS, so both classes share a rainfall climatology.

    Returns None when no clean same-season date exists — the caller drops the
    pair instead of falling back to a contaminated one.
    """
    nearby = all_events[
        (all_events['latitude'].sub(lat).abs() < 0.1) &
        (all_events['longitude'].sub(lon).abs() < 0.1)
    ]['date'].tolist()

    candidates = []
    for years in (1, 2, 3, 4, 5, 6, 7, 8):
        for sign in (-1, 1):
            jitter = random.randint(-SEASON_TOLERANCE_DAYS, SEASON_TOLERANCE_DAYS)
            candidates.append(event_date + timedelta(days=sign * 365 * years + jitter))
    random.shuffle(candidates)

    for candidate in candidates[:tries]:
        if not (MIN_DATE <= candidate <= MAX_DATE):
            continue
        if all(abs((candidate - d).days) > MIN_SEPARATION_DAYS for d in nearby):
            return candidate
    return None


def _cache_key(lat: float, lon: float, date_str: str) -> str:
    return f"{lat:.3f}_{lon:.3f}_{date_str}"


def load_disk_cache() -> dict:
    p = Path(config.TEMPORAL_CACHE_PATH)
    if p.exists():
        try:
            return json.loads(p.read_text(encoding='utf-8'))
        except Exception as e:  # noqa: BLE001
            print(f"  ! cache unreadable ({e}) — starting empty")
            return {}
    return {}


def save_disk_cache(cache: dict, lock=None):
    """
    Snapshot under the lock, then write atomically.

    Serialising the live dict while worker threads were inserting into it raised
    "dictionary changed size during iteration" and killed the checkpoint.
    """
    if lock is not None:
        with lock:
            snapshot = dict(cache)
    else:
        snapshot = dict(cache)
    p = Path(config.TEMPORAL_CACHE_PATH)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(snapshot), encoding='utf-8')
        tmp.replace(p)
    except Exception as e:  # noqa: BLE001
        print(f"  ! could not write cache: {e}")


def fetch_features(weather: WeatherService, seismic: SeismicService, cache: dict, lock,
                   lat: float, lon: float, date_str: str, slope_deg: float) -> dict:
    ck = _cache_key(lat, lon, date_str)
    with lock:
        hit = cache.get(ck)
    if hit is not None:
        history, eq = hit['history'], hit['eq']
    else:
        history = weather.get_historical_window(lat, lon, date_str, days=config.TEMPORAL_WINDOW_DAYS)
        eq = seismic.get_activity(lat, lon, date_str)
        # Only cache SUCCESSFUL fetches. Caching an empty history (rate limit /
        # timeout) would permanently poison that point — a later re-run must be
        # able to retry it.
        if history:
            with lock:
                cache[ck] = {'history': history, 'eq': eq}
    feats = compute_temporal_features(history, eq)

    last_rain = history[-1].get('precipitation') if history else 0.0
    last_soil = None
    for d in reversed(history):
        if d.get('soil_moisture') is not None:
            last_soil = d['soil_moisture']
            break
    # `(last_soil or 0.2)` turned a genuine 0.0 reading into 0.2. Porosity 0.45
    # matches SOIL_POROSITY in prediction.py so training and serving agree.
    soil_raw = 0.2 if last_soil is None else float(last_soil)
    soil_saturation = max(0.0, min(1.0, soil_raw / 0.45))

    row = {
        'rainfall_mm': round(float(last_rain or 0.0), 2),
        'slope_angle_deg': float(slope_deg) if slope_deg == slope_deg else 25.0,  # NaN-safe
        'soil_saturation': round(soil_saturation, 4),
        'vegetation_cover': 0.40,
        'proximity_to_water': 0.40,
        'soil_type_gravel': 0.0, 'soil_type_sand': 0.0, 'soil_type_silt': 0.0,
        'earthquake_activity': feats['earthquake_activity'],
        'rainfall_7d_sum': feats['rainfall_7d_sum'],
        'rainfall_trend': feats['rainfall_trend'],
        'soil_moisture_trend': feats['soil_moisture_trend'],
        'temp_spike_c': feats['temp_spike_c'],
        'earthquake_7d_count': feats['earthquake_7d_count'],
    }
    # Genuine per-day sequence (days x DAILY_N_FEATURES) for the attention model,
    # stored as JSON so the CSV stays a plain flat table.
    seq = build_daily_sequence(history, days=config.TEMPORAL_WINDOW_DAYS)
    row['daily_sequence'] = json.dumps([[round(float(v), 4) for v in step] for step in seq])
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=150, help='number of positive events to use (max 665)')
    ap.add_argument('--workers', type=int, default=3, help='parallel API workers (keep low — free APIs rate-limit bursts)')
    args = ap.parse_args()

    random.seed(RANDOM_SEED)
    events = load_events(args.limit)
    print(f"Loaded {len(events)} real NER landslide events (of 665 available).")
    print(f"Window: {config.TEMPORAL_WINDOW_DAYS}d weather+soil-moisture, "
          f"{config.TEMPORAL_EQ_WINDOW_DAYS}d / {config.TEMPORAL_EQ_RADIUS_KM}km seismic.")

    weather = WeatherService()
    seismic = SeismicService()
    cache = load_disk_cache()
    cache_lock = Lock()
    print(f"Disk cache: {len(cache)} (lat,lon,date) entries already fetched.")

    jobs = []  # (lat, lon, date_str, slope, label, is_synth)
    skipped = 0
    for _, ev in events.iterrows():
        lat, lon = float(ev['latitude']), float(ev['longitude'])
        d = ev['date']
        slope = ev.get('slope_deg', 25.0)
        jobs.append((lat, lon, d.strftime('%Y-%m-%d'), slope, 1, False))
        neg_date = pick_negative_date(lat, lon, d, events)
        if neg_date is None:
            skipped += 1
            continue
        jobs.append((lat, lon, neg_date.strftime('%Y-%m-%d'), slope, 0, True))

    if skipped:
        print(f"Skipped {skipped} events with no clean same-season negative date")
    print(f"Total feature-extraction jobs (positives + matched negatives): {len(jobs)}")

    rows = []
    errors = 0

    def run_one(job):
        lat, lon, date_str, slope, label, is_synth = job
        row = fetch_features(weather, seismic, cache, cache_lock, lat, lon, date_str, slope)
        row.update({
            'landslide_occurred': label,
            'latitude': lat, 'longitude': lon, 'date': date_str,
            'is_synthetic_negative': is_synth,
        })
        return row

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {}
        for j in jobs:
            futures[ex.submit(run_one, j)] = j
            time.sleep(0.12)  # stagger submissions — avoid bursting free API rate limits
        done = 0
        for fut in as_completed(futures):
            done += 1
            try:
                rows.append(fut.result())
            except Exception as e:  # noqa: BLE001
                errors += 1
                print(f"  ! job failed: {e}")
            if done % 25 == 0 or done == len(jobs):
                print(f"  progress: {done}/{len(jobs)} (errors={errors})")
                save_disk_cache(cache, cache_lock)  # checkpoint periodically

    save_disk_cache(cache, cache_lock)
    out_path = Path(config.TEMPORAL_DATASET_PATH)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    if df.empty:
        print("\nNo rows produced — every window failed to fetch. Nothing written.")
        return
    df.to_csv(out_path, index=False)

    n_pos = int((df['landslide_occurred'] == 1).sum())
    n_neg = int((df['landslide_occurred'] == 0).sum())
    print("\n" + "=" * 60)
    print(f"Temporal dataset written: {out_path}")
    print(f"Rows: {len(df)}  |  positives={n_pos}  negatives={n_neg}")
    print(f"Columns: {list(df.columns)}")
    print("Re-run scripts/03_train_model.py to fold this into the ensemble.")
    print("=" * 60)


if __name__ == '__main__':
    main()
