"""
Grow the Sentinel-1 training set for the satellite CNN-2D.

scripts/09 labels only the patches of the 150 temporal-dataset events (113
usable images). This script adds, for EVERY dated landslide in the Sentinel-1
era (from 3 Oct 2014):

  ner        north-eastern India inventory (data/raw/ner_landslides.csv)
  regional   NASA Global Landslide Catalog events in the Himalaya and South /
             South-East Asia (lat 0-40 N, lon 60-125 E) located to 5 km or
             better (data/processed/glc_clean.csv)

Each event gives one POSITIVE patch (the 20 days of imagery up to the event
date) and one NEGATIVE patch at the same spot on a quiet date in the same part
of the year: the scripts/05 rule (whole-year shift, +/-30 days, at least 45 days
from any catalogued event within 0.1 deg).

Two extra rules keep the image itself from giving the label away:
  * paired      only events with BOTH images are kept, so every site has one
                image of each class (where the satellite flew is not a clue);
  * same era    quiet dates lie inside the catalogue's own period (Oct 2014 -
                Sep 2017), so both classes share the same years (processing
                changes over time are not a clue) and every quiet date has
                been checked against the catalogue.
When a quiet date has no usable dual-pol image, up to NEG_TRIES other quiet
dates are tried.

The manifest is rebuilt from the complete pairs (the earlier 113-patch
manifest is kept as manifest.pre-expand.json; its events are all in the NER
set). The trainer splits by site, never by row.

Then `--baselines` adds a same-season REFERENCE image to every sample (the
event sample uses its pair's quiet image; the quiet sample gets another quiet
date), so the CNN-2D can see change from normal rather than one image alone.

Run:
  py -3.13 scripts/15_build_cnn2d_patches.py [--concurrency 6] [--dry-run]
  py -3.13 scripts/15_build_cnn2d_patches.py --baselines
"""
import argparse
import asyncio
import json
import logging
import random
import shutil
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.config import config  # noqa: E402
from app.services import site_data  # noqa: E402
from app.services.satellite import SatelliteService  # noqa: E402

logging.basicConfig(level=logging.WARNING, format='%(levelname)s %(name)s: %(message)s')
log = logging.getLogger("cnn2d-patches")
log.setLevel(logging.INFO)

RANDOM_SEED = 42
S1_FIRST = site_data.S1_FIRST_DATE
NEG_TRIES = 3
SEASON_TOLERANCE_DAYS = 30
MIN_SEPARATION_DAYS = 45
NEAR_DEG = 0.1
REGION = {"lat": (0.0, 40.0), "lon": (60.0, 125.0)}
GOOD_ACCURACY = {"exact", "1km", "5km"}


def load_events():
    """(positives in the S1 era, the full catalogue used to keep negatives quiet)."""
    ner = pd.read_csv(config.NER_LANDSLIDES_CSV_PATH)
    ner['d'] = pd.to_datetime(ner['date'], errors='coerce').dt.date
    ner = ner.dropna(subset=['latitude', 'longitude', 'd'])

    glc = pd.read_csv(Path(config.PROCESSED_DIR) / 'glc_clean.csv', low_memory=False)
    glc['d'] = pd.to_datetime(glc['event_date'], errors='coerce', utc=True).dt.date
    glc = glc.dropna(subset=['latitude', 'longitude', 'd'])

    catalogue = pd.concat([ner[['latitude', 'longitude', 'd']], glc[['latitude', 'longitude', 'd']]],
                          ignore_index=True)

    pos_ner = ner[ner['d'] >= S1_FIRST][['latitude', 'longitude', 'd']].assign(source='ner')
    reg = glc[(glc['d'] >= S1_FIRST)
              & glc['latitude'].between(*REGION['lat']) & glc['longitude'].between(*REGION['lon'])
              & glc['location_accuracy'].isin(GOOD_ACCURACY)][['latitude', 'longitude', 'd']]
    reg = reg.assign(source='regional')

    # A regional event that is the same landslide as an NER one (the NER
    # inventory draws on the same catalogue) is dropped.
    keep = []
    for r in reg.itertuples():
        dup = pos_ner[(pos_ner['latitude'].sub(r.latitude).abs() < 0.02)
                      & (pos_ner['longitude'].sub(r.longitude).abs() < 0.02)
                      & pos_ner['d'].map(lambda x: abs((x - r.d).days) <= 3)]
        keep.append(dup.empty)
    reg = reg[keep]

    pos = pd.concat([pos_ner, reg], ignore_index=True)
    # One patch slot per (lat, lon, date) at the cache key's 3-dp precision.
    pos['key'] = [f"{a:.3f}_{b:.3f}_{d:%Y%m%d}" for a, b, d in zip(pos['latitude'], pos['longitude'], pos['d'])]
    pos = pos.drop_duplicates('key').reset_index(drop=True)
    return pos, catalogue


def negative_candidates(lat, lon, event_date: date, catalogue: pd.DataFrame, last: date,
                        rng: random.Random):
    """Up to NEG_TRIES quiet same-season dates at the same spot, inside [S1_FIRST, last]."""
    nearby = catalogue[(catalogue['latitude'].sub(lat).abs() < NEAR_DEG)
                       & (catalogue['longitude'].sub(lon).abs() < NEAR_DEG)]['d'].tolist()
    raw = []
    for years in (1, 2, 3):
        for sign in (-1, 1):
            for _ in range(2):                      # two jitters per shift: more distinct passes
                raw.append(event_date + timedelta(days=sign * 365 * years
                                                  + rng.randint(-SEASON_TOLERANCE_DAYS, SEASON_TOLERANCE_DAYS)))
    rng.shuffle(raw)
    out = []
    for c in raw:
        if not (S1_FIRST <= c <= last):
            continue
        if any(abs((c - d).days) <= MIN_SEPARATION_DAYS for d in nearby):
            continue
        if any(abs((c - o).days) < 12 for o in out):   # a different Sentinel-1 pass from the others
            continue
        out.append(c)
        if len(out) == NEG_TRIES:
            break
    return out


async def fetch_pairs(events: pd.DataFrame, cands, concurrency: int):
    sat = SatelliteService()
    if not sat.enabled:
        raise SystemExit("Sentinel-1 service is OFF — set CDSE credentials in .env")
    sem = asyncio.Semaphore(max(1, concurrency))
    tally = {"done": 0, "no_event_image": 0, "no_quiet_image": 0, "pairs": 0, "requests": 0}
    t0 = time.time()

    async def get(lat, lon, d):
        async with sem:
            tally["requests"] += 1
            _stats, info = await site_data.satellite_async(sat, lat, lon, d, train=True)
        return None if info is None else sat._cache_path(lat, lon, 64, True, d).name

    async def one(i, r):
        lat, lon = float(r.latitude), float(r.longitude)
        result = None
        pos_npy = await get(lat, lon, r.d)
        if pos_npy is None:
            tally["no_event_image"] += 1
        else:
            for c in cands[i]:
                neg_npy = await get(lat, lon, c)
                if neg_npy is not None:
                    base = {"lat": round(lat, 5), "lon": round(lon, 5), "source": r.source, "pair": r.key}
                    result = (dict(base, npy=pos_npy, label=1, date=r.d.isoformat()),
                              dict(base, npy=neg_npy, label=0, date=c.isoformat(), event_date=r.d.isoformat()))
                    tally["pairs"] += 1
                    break
            else:
                tally["no_quiet_image"] += 1
        tally["done"] += 1
        if tally["done"] % 100 == 0 or tally["done"] == len(events):
            log.info(f"  {tally['done']}/{len(events)} events, {tally['pairs']} pairs, "
                     f"{tally['requests']} requests ({time.time() - t0:.0f}s)")
        return result

    results = await asyncio.gather(*(one(i, r) for i, r in enumerate(events.itertuples())))
    return [x for x in results if x is not None], tally


def write_manifest(pairs):
    mpath = Path(config.SATELLITE_CACHE_TRAIN_DIR) / 'manifest.json'
    bak = mpath.with_name('manifest.pre-expand.json')
    if mpath.exists() and not bak.exists():
        shutil.copy2(mpath, bak)
        log.info(f"backup: {bak.name}")
    manifest, seen, shared = [], {}, 0
    for pos_e, neg_e in pairs:
        if pos_e['npy'] in seen or neg_e['npy'] in seen:
            shared += 1                 # an image already used by another pair: keep that one only
            continue
        for e in (pos_e, neg_e):
            seen[e['npy']] = e['label']
            manifest.append(e)
    mpath.write_text(json.dumps(manifest, indent=1))
    return manifest, shared


async def fetch_baselines(manifest, catalogue: pd.DataFrame, last: date, concurrency: int):
    """
    A same-season REFERENCE image for every sample, so the CNN sees change from
    normal (the paired test showed the signal is relative: the image before a
    landslide is brighter in VH than a quiet year at the same spot).
      event sample  -> reference = its pair's quiet-date image (already here)
      quiet sample  -> reference = another quiet same-season date (fetched)
    A pair whose quiet sample gets no reference is left without one on BOTH
    samples, so the trainer drops the pair whole and the classes stay paired.
    """
    sat = SatelliteService()
    if not sat.enabled:
        raise SystemExit("Sentinel-1 service is OFF — set CDSE credentials in .env")
    sem = asyncio.Semaphore(max(1, concurrency))
    rng = random.Random(RANDOM_SEED + 1)
    pairs = {}
    for e in manifest:
        pairs.setdefault(e['pair'], {})[e['label']] = e
    pairs = {k: v for k, v in pairs.items() if 0 in v and 1 in v}
    cands = {k: negative_candidates(v[0]['lat'], v[0]['lon'], date.fromisoformat(v[0]['date']),
                                    catalogue, last, rng) for k, v in pairs.items()}
    tally, t0 = {"done": 0, "with_reference": 0, "requests": 0}, time.time()

    async def one(k, v):
        pos_e, neg_e = v[1], v[0]
        for e in (pos_e, neg_e):
            e.pop('baseline', None)
            e.pop('baseline_date', None)
        for c in cands[k]:
            async with sem:
                tally["requests"] += 1
                _s, info = await site_data.satellite_async(sat, neg_e['lat'], neg_e['lon'], c, train=True)
            if info is None:
                continue
            npy = sat._cache_path(neg_e['lat'], neg_e['lon'], 64, True, c).name
            if npy in (pos_e['npy'], neg_e['npy']):
                continue
            pos_e.update(baseline=neg_e['npy'], baseline_date=neg_e['date'])
            neg_e.update(baseline=npy, baseline_date=c.isoformat())
            tally["with_reference"] += 1
            break
        tally["done"] += 1
        if tally["done"] % 50 == 0 or tally["done"] == len(pairs):
            log.info(f"  references {tally['done']}/{len(pairs)} pairs, {tally['with_reference']} complete, "
                     f"{tally['requests']} requests ({time.time() - t0:.0f}s)")

    await asyncio.gather(*(one(k, v) for k, v in pairs.items()))
    return tally


def add_baselines(concurrency: int):
    mpath = Path(config.SATELLITE_CACHE_TRAIN_DIR) / 'manifest.json'
    manifest = json.loads(mpath.read_text())
    bak = mpath.with_name('manifest.pairs-no-reference.json')
    if not bak.exists():
        shutil.copy2(mpath, bak)
        log.info(f"backup: {bak.name}")
    _pos, catalogue = load_events()
    last = catalogue['d'].max()
    t0 = time.time()
    tally = asyncio.run(fetch_baselines(manifest, catalogue, last, concurrency))
    mpath.write_text(json.dumps(manifest, indent=1))
    rep_path = Path(config.PROCESSED_DIR, 'cnn2d_patch_report.json')
    report = json.loads(rep_path.read_text()) if rep_path.exists() else {}
    report['reference_images'] = {**tally, "minutes": round((time.time() - t0) / 60, 1),
                                  "pairs_with_reference": tally['with_reference'],
                                  "samples_with_reference": 2 * tally['with_reference']}
    rep_path.write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report['reference_images'], indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--dry-run", action="store_true", help="count the jobs, fetch nothing")
    ap.add_argument("--baselines", action="store_true",
                    help="only add a same-season reference image to each sample of the current manifest")
    a = ap.parse_args()
    if a.baselines:
        add_baselines(a.concurrency)
        return

    pos, catalogue = load_events()
    last = catalogue['d'].max()                 # quiet dates must be checkable against the catalogue
    rng = random.Random(RANDOM_SEED)
    cands = [negative_candidates(r.latitude, r.longitude, r.d, catalogue, last, rng) for r in pos.itertuples()]
    log.info(f"events: {len(pos)} ({pos['source'].value_counts().to_dict()}); quiet dates up to {last}; "
             f"{sum(1 for c in cands if not c)} events have no quiet candidate")
    if a.dry_run:
        print(json.dumps({"events": len(pos), "candidates_per_event":
                          pd.Series([len(c) for c in cands]).value_counts().sort_index().to_dict(),
                          "first_candidate_years": pd.Series([c[0].year for c in cands if c])
                          .value_counts().sort_index().to_dict()}, indent=1, default=str))
        return

    t0 = time.time()
    pairs, tally = asyncio.run(fetch_pairs(pos, cands, a.concurrency))
    manifest, shared = write_manifest(pairs)

    df = pd.DataFrame(manifest)
    df['year'] = pd.to_datetime(df['date']).dt.year
    report = {
        "events": len(pos),
        **{k: v for k, v in tally.items() if k != 'done'},
        "pairs_kept": len(manifest) // 2,
        "pairs_sharing_an_image_dropped": shared,
        "patches": len(manifest),
        "by_source": (df[df.label == 1]['source'].value_counts().to_dict()),
        "years_event": df[df.label == 1]['year'].value_counts().sort_index().to_dict(),
        "years_quiet": df[df.label == 0]['year'].value_counts().sort_index().to_dict(),
        "quiet_dates_up_to": str(last),
        "minutes": round((time.time() - t0) / 60, 1),
    }
    Path(config.PROCESSED_DIR, 'cnn2d_patch_report.json').write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()


