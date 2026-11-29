#!/usr/bin/env python3
"""
Build a LEAD-TIME labelled dataset — the difference between *detecting* that today
is dangerous and *predicting* that a day several days out will be.

The judge's question (the Nepal case): on the day of the slide the instantaneous
weather / soil / tectonic readings looked unremarkable, but researchers later found
a large spike in those series several days earlier. So the model must be able to see
the spike and say "an event is likely in N days" — before the day arrives.

Formulation
-----------
For a real event at date D, instead of only the window ending on D we emit one
sample per lead time L:

    features = 7-day window ending on (D - L)        label = 1    lead_days = L

i.e. "given only what was observable L days before the event, an event followed."
Matched negatives use the same location and a quiet date Q, windows ending on
(Q - L), label 0. At inference the model is fed today's window with lead_days = L
and answers P(event in L days) — a genuine forecast, not a re-description of today.

Efficiency
----------
All leads for one event are sliced out of a SINGLE long weather window
(7 + max_lead days ending on D) and a SINGLE raw USGS event list, then re-windowed
locally. So this costs the same number of API calls as the nowcast dataset while
producing len(LEADS)x the training rows.

Usage:
    py -3.13 scripts/06_build_forecast_dataset.py --limit 250
"""
import argparse
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Lock

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.core.config import config
from app.services.weather import WeatherService
from app.services.seismic import SeismicService
from app.services.temporal_features import build_daily_sequence, compute_temporal_features

RANDOM_SEED = 42
# Read the horizons from config so the dataset and the serving code cannot drift.
LEADS = list(config.FORECAST_LEADS)
MAX_LEAD = max(LEADS)
WINDOW = None                        # set from config at runtime
MIN_DATE = datetime(1979, 1, 2)
MAX_DATE = datetime.now() - timedelta(days=2)

# Negatives are drawn from the SAME season as the event (see pick_negative_date).
SEASON_TOLERANCE_DAYS = 30
MIN_SEPARATION_DAYS = 45


def load_events(limit: int) -> pd.DataFrame:
    df = pd.read_csv(Path(config.NER_LANDSLIDES_CSV_PATH))
    df = df.dropna(subset=['latitude', 'longitude', 'date'])
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df = df.dropna(subset=['date'])
    df = df[(df['date'] >= MIN_DATE) & (df['date'] <= MAX_DATE)]
    if len(df) > limit:
        df = df.sample(n=limit, random_state=RANDOM_SEED)
    return df.reset_index(drop=True)


def pick_negative_date(lat, lon, event_date, all_events, tries=40):
    """
    A quiet date at the SAME location and in the SAME part of the calendar year.

    The previous rule was `event_date +/- randint(90, 270) days`. NER landslides
    cluster in the Jun-Sep monsoon, so a 90-270 day offset lands in the dry
    season almost by construction: every positive was a wet-season window and
    every negative a dry-season one. The model could then separate the classes on
    seasonality alone and still score a high AUC at every lead time, while
    learning nothing about precursor dynamics.

    Sampling whole years away keeps the day-of-year within
    SEASON_TOLERANCE_DAYS, so positives and negatives share a rainfall
    climatology and the only thing left to learn is the actual precursor signal.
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

    for cand in candidates[:tries]:
        if not (MIN_DATE <= cand <= MAX_DATE):
            continue
        # Clear of every known event at this location, including the window the
        # lead offsets will reach back into.
        if all(abs((cand - d).days) > MIN_SEPARATION_DAYS + MAX_LEAD for d in nearby):
            return cand
    return None      # caller drops the pair rather than inventing a bad negative


def _cache_key(lat, lon, date_str, span):
    return f"fc_{lat:.3f}_{lon:.3f}_{date_str}_{span}"


def load_disk_cache(path: Path) -> dict:
    """Never let a truncated cache file abort the run."""
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except Exception as e:  # noqa: BLE001
        print(f"  ! cache unreadable ({e}) — starting empty")
        return {}


def save_disk_cache(path: Path, cache: dict, lock: Lock):
    """
    Snapshot under the lock, then write.

    `json.dumps(cache)` used to run while worker threads were still inserting
    into the same dict, which raises "dictionary changed size during iteration"
    and killed the checkpoint mid-run.
    """
    with lock:
        snapshot = dict(cache)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(snapshot), encoding='utf-8')
        tmp.replace(path)
    except Exception as e:  # noqa: BLE001
        print(f"  ! could not write cache: {e}")


def fetch_long_window(weather, seismic, cache, lock, lat, lon, end_date):
    """One long weather window + one raw seismic list, covering every lead."""
    span = WINDOW + MAX_LEAD
    ck = _cache_key(lat, lon, end_date, span)
    with lock:
        hit = cache.get(ck)
    if hit is not None:
        return hit['history'], hit['quakes']

    history = weather.get_historical_window(lat, lon, end_date, days=span)
    quakes = seismic.get_events(
        lat, lon, end_date, days=config.TEMPORAL_EQ_WINDOW_DAYS + MAX_LEAD)
    if history:                       # never cache a failed fetch
        with lock:
            cache[ck] = {'history': history, 'quakes': quakes}
    return history, quakes


def slice_for_lead(history, quakes, end_dt, lead, slope_deg):
    """Build one training row from the sub-window ending `lead` days before end_dt."""
    win_end = end_dt - timedelta(days=lead)
    win_start = win_end - timedelta(days=WINDOW - 1)
    sub = []
    for d in history:
        try:
            day = datetime.strptime(d['date'], '%Y-%m-%d')
        except Exception:
            continue
        if win_start <= day <= win_end:
            sub.append(d)
    if len(sub) < max(3, WINDOW - 2):        # too gappy to be meaningful
        return None

    # Re-window the seismic events to [win_end - EQ_WINDOW, win_end] locally.
    #
    # USGS `time` is a UTC epoch in ms. `win_end` is a NAIVE datetime, and
    # `naive.timestamp()` interprets it in the machine's LOCAL zone — so on an
    # IST host every seismic window was shifted by 5h30m, silently including or
    # excluding quakes near the boundary. Pin it to UTC explicitly.
    win_end_utc = win_end.replace(tzinfo=timezone.utc)
    hi = win_end_utc.timestamp() * 1000
    lo = (win_end_utc - timedelta(days=config.TEMPORAL_EQ_WINDOW_DAYS)).timestamp() * 1000
    eq = SeismicService.summarise([q for q in quakes if lo <= q['time_ms'] <= hi])

    feats = compute_temporal_features(sub, eq)
    last_rain = sub[-1].get('precipitation') or 0.0
    last_soil = next((d['soil_moisture'] for d in reversed(sub)
                      if d.get('soil_moisture') is not None), None)

    row = {
        'rainfall_mm': round(float(last_rain), 2),
        'slope_angle_deg': float(slope_deg) if slope_deg == slope_deg else 25.0,
        'soil_saturation': round(max(0.0, min(1.0, (last_soil or 0.2) / 0.5)), 4),
        'vegetation_cover': 0.40,
        'proximity_to_water': 0.40,
        'soil_type_gravel': 0.0, 'soil_type_sand': 0.0, 'soil_type_silt': 0.0,
        'earthquake_activity': feats['earthquake_activity'],
        'rainfall_7d_sum': feats['rainfall_7d_sum'],
        'rainfall_trend': feats['rainfall_trend'],
        'soil_moisture_trend': feats['soil_moisture_trend'],
        'temp_spike_c': feats['temp_spike_c'],
        'earthquake_7d_count': feats['earthquake_7d_count'],
        'lead_days': lead,
        'window_end': win_end.strftime('%Y-%m-%d'),
    }
    seq = build_daily_sequence(sub, days=WINDOW)
    row['daily_sequence'] = json.dumps([[round(float(v), 4) for v in s] for s in seq])
    return row


def main():
    global WINDOW
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=250)
    ap.add_argument('--workers', type=int, default=3)
    args = ap.parse_args()

    WINDOW = config.TEMPORAL_WINDOW_DAYS
    random.seed(RANDOM_SEED)
    events = load_events(args.limit)
    print(f"Loaded {len(events)} real NER landslide events.")
    print(f"Leads: {LEADS} days · window {WINDOW}d · "
          f"one {WINDOW + MAX_LEAD}d fetch per event covers them all")

    weather, seismic = WeatherService(), SeismicService()
    cache_path = Path(config.TEMPORAL_CACHE_PATH).with_name('forecast_cache.json')
    cache = load_disk_cache(cache_path)
    lock = Lock()
    print(f"Disk cache: {len(cache)} long-window entries")

    jobs, skipped_negatives = [], 0
    for _, ev in events.iterrows():
        lat, lon, d = float(ev['latitude']), float(ev['longitude']), ev['date']
        slope = ev.get('slope_deg', 25.0)
        jobs.append((lat, lon, d, slope, 1))
        neg = pick_negative_date(lat, lon, d, events)
        if neg is None:
            # No same-season quiet date exists at this location — drop the pair
            # rather than fall back to a dry-season date (which is the shortcut
            # this whole change exists to remove).
            skipped_negatives += 1
            continue
        jobs.append((lat, lon, neg, slope, 0))
    if skipped_negatives:
        print(f"Skipped {skipped_negatives} events with no clean same-season negative")

    rows, errors = [], 0

    def run_one(job):
        lat, lon, end_dt, slope, label = job
        out = []
        history, quakes = fetch_long_window(
            weather, seismic, cache, lock, lat, lon, end_dt.strftime('%Y-%m-%d'))
        if not history:
            return out
        for lead in LEADS:
            r = slice_for_lead(history, quakes, end_dt, lead, slope)
            if r is None:
                continue
            r.update({'landslide_occurred': label, 'latitude': lat, 'longitude': lon,
                      'event_date': end_dt.strftime('%Y-%m-%d'),
                      'is_synthetic_negative': label == 0})
            out.append(r)
        return out

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {}
        for j in jobs:
            futures[ex.submit(run_one, j)] = j
            time.sleep(0.12)
        done = 0
        for fut in as_completed(futures):
            done += 1
            try:
                rows.extend(fut.result())
            except Exception as e:  # noqa: BLE001
                errors += 1
                print(f"  ! {e}")
            if done % 25 == 0 or done == len(jobs):
                print(f"  progress: {done}/{len(jobs)} windows · {len(rows)} rows (errors={errors})")
                save_disk_cache(cache_path, cache, lock)

    save_disk_cache(cache_path, cache, lock)
    out_path = Path(config.FORECAST_DATASET_PATH)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    if df.empty:
        print("\nNo rows produced — every window failed to fetch. Nothing written.")
        return
    df.to_csv(out_path, index=False)

    print("\n" + "=" * 62)
    print(f"Forecast dataset written: {out_path}")
    print(f"Rows: {len(df)}  |  positives={int((df.landslide_occurred==1).sum())} "
          f"negatives={int((df.landslide_occurred==0).sum())}")
    print("Rows per lead:")
    for lead, n in df.groupby('lead_days').size().items():
        pos = int(df[(df.lead_days == lead) & (df.landslide_occurred == 1)].shape[0])
        print(f"   lead {lead}d: {n} rows ({pos} positive)")
    print("Next: py -3.13 scripts/03_train_model.py")
    print("=" * 62)


if __name__ == '__main__':
    main()
