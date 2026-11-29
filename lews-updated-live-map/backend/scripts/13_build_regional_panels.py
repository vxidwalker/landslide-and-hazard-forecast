"""
Build the regional monthly panels for the time-series / seasonal-forecast
models, for both datasets:

  global  2 x 2 degree regions holding >= 1 reported 2010-2017 landslide of
          the NASA Global Landslide Catalog
  ner     the north-eastern India states (+ Darjeeling/Kalimpong hills), the
          ensemble's region, assigned with the same polygons the app uses
          (services/regions.py). The only DATED NE-India events in the project
          are the catalogue's (ner_landslides.csv is that subset; the GSI field
          inventory has no dates), so this is the catalogue at state scale.

Per region and month (2010-01 .. 2017-09; the catalogue ends 2017-09-28, so
Oct-Dec 2017 are missing, not zero):
  events        reported landslides (fatal_events / known_fatality for display)
  precip        NASA POWER PRECTOTCORR, mm/day (MERRA-2, satellite+gauge corrected)
  wet_root      NASA POWER GWETROOT, root-zone soil wetness 0-1

A region's climate = the event-weighted mean of the POWER grid cells
(0.5 x 0.625 deg) its landslides fell in: where slides happen, not the
region's average plain. 2001-2020 monthly series are kept for the normals.

Input : data/processed/glc_model_ready.csv           (scripts/10 -> 11)
Output: data/processed/regional_regions.json
        data/processed/regional_climate.csv           region x month, 2001-2020
        data/processed/regional_panel.csv             region x month, 2010-01..2017-09

  py -3.13 scripts/13_build_regional_panels.py [--workers 3]
"""
import argparse
import json
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND))

from app.services import climate_data  # noqa: E402
from app.services.regions import region_index  # noqa: E402

IN_CSV = BACKEND / "data" / "processed" / "glc_model_ready.csv"
OUT_DIR = BACKEND / "data" / "processed"
READ_KW = dict(keep_default_na=False, na_values=[""], low_memory=False)
YEARS = (2010, 2017)
LAST_MONTH = pd.Period("2017-09", freq="M")   # catalogue ends 2017-09-28
NORMAL_YEARS = (2001, 2020)
REGION_DEG = 2.0
TILE = 10


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def load_events() -> pd.DataFrame:
    df = pd.read_csv(IN_CSV, parse_dates=["event_date"], **READ_KW)
    df = df[df["event_date"].dt.year.between(*YEARS)].copy()
    df["ym"] = df["event_date"].dt.to_period("M")
    df["fatal"] = np.where(df["fatality_count"].isna(), -1, (df["fatality_count"] > 0).astype(int))
    df["tile_lat"] = (np.floor(df["latitude"] / TILE) * TILE).astype(int)
    df["tile_lon"] = (np.floor(df["longitude"] / TILE) * TILE).astype(int)
    return df


def assign_regions(df: pd.DataFrame) -> pd.DataFrame:
    g = df.copy()
    ci = np.floor(g["latitude"] / REGION_DEG).astype(int)
    cj = np.floor(g["longitude"] / REGION_DEG).astype(int)
    g["dataset"] = "global"
    g["region_id"] = [f"g_{a}_{b}" for a, b in zip(ci, cj)]
    g["region_name"] = [f"{a * REGION_DEG:g}..{(a + 1) * REGION_DEG:g} deg lat, {b * REGION_DEG:g}..{(b + 1) * REGION_DEG:g} deg lon"
                        for a, b in zip(ci, cj)]

    ri = region_index()
    idx = ri.assign_many(df["latitude"].to_numpy(), df["longitude"].to_numpy())
    hqs = ri.hqs
    n = df[idx >= 0].copy()
    n["state"] = [hqs[i]["state"] for i in idx[idx >= 0]]
    n["dataset"] = "ner"
    n["region_id"] = ["ner_" + slug(s) for s in n["state"]]
    n["region_name"] = n["state"]
    return pd.concat([g, n], ignore_index=True)


def nearest_cell(cells: np.ndarray, lat: float, lon: float) -> int:
    d = (cells[:, 0] - lat) ** 2 + ((cells[:, 1] - lon) * np.cos(np.radians(lat))) ** 2
    return int(np.argmin(d))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()

    ev = assign_regions(load_events())
    tiles = sorted({(a, b) for a, b in zip(ev["tile_lat"], ev["tile_lon"])})
    print(f"events: {len(ev)} rows ({(ev.dataset == 'global').sum()} global, {(ev.dataset == 'ner').sum()} NE India) "
          f"| tiles to fetch: {len(tiles)}")

    # ---- POWER monthly tiles -> only the cells that hold events ---------------
    need = defaultdict(list)   # tile -> event row indices
    for i, (a, b) in enumerate(zip(ev["tile_lat"], ev["tile_lon"])):
        need[(a, b)].append(i)
    cell_of_event = np.empty(len(ev), dtype=object)
    cell_series = {}           # (lat, lon) -> {YYYYMM: (precip, wet_root)}
    failed = []

    def fetch(tile):
        return tile, climate_data.power_monthly_tile(tile[0], tile[1], *NORMAL_YEARS, size=TILE)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(fetch, t): t for t in tiles}
        for k, fut in enumerate(as_completed(futs), 1):
            tile = futs[fut]
            try:
                _, cells = fut.result()
            except Exception as e:  # noqa: BLE001
                failed.append((tile, str(e)[:120]))
                continue
            coords = np.array([[c["lat"], c["lon"]] for c in cells])
            for i in need[tile]:
                j = nearest_cell(coords, ev.at[i, "latitude"], ev.at[i, "longitude"])
                key = (cells[j]["lat"], cells[j]["lon"])
                cell_of_event[i] = key
                if key not in cell_series:
                    cell_series[key] = {ym: (v["precip"], v["wet_root"]) for ym, v in cells[j]["months"].items()}
            if k % 20 == 0 or k == len(tiles):
                print(f"  tiles {k}/{len(tiles)} ({time.time() - t0:.0f}s), cells kept {len(cell_series)}", flush=True)
    if failed:
        sys.exit(f"STOP: {len(failed)} POWER tiles failed, e.g. {failed[:3]} - rerun (finished tiles are not cached)")
    ev["cell"] = cell_of_event

    # ---- regions + event-weighted climate ------------------------------------
    regions, climate_rows = {"global": [], "ner": []}, []
    months_all = [f"{y}{m:02d}" for y in range(NORMAL_YEARS[0], NORMAL_YEARS[1] + 1) for m in range(1, 13)]
    for (dataset, rid), grp in ev.groupby(["dataset", "region_id"]):
        weights = Counter(grp["cell"])
        cells = [[k[0], k[1], w] for k, w in weights.most_common()]
        wsum = sum(weights.values())
        for ym in months_all:
            p = [(cell_series[k][ym][0], w) for k, w in weights.items() if cell_series[k].get(ym, (None,))[0] is not None]
            s = [(cell_series[k][ym][1], w) for k, w in weights.items() if cell_series[k].get(ym, (None, None))[1] is not None]
            climate_rows.append({
                "region_id": rid, "ym": f"{ym[:4]}-{ym[4:]}",
                "precip": round(sum(v * w for v, w in p) / sum(w for _, w in p), 4) if p else np.nan,
                "wet_root": round(sum(v * w for v, w in s) / sum(w for _, w in s), 4) if s else np.nan,
            })
        regions[dataset].append({
            "id": rid, "name": grp["region_name"].iat[0], "dataset": dataset,
            "lat": round(float(grp["latitude"].mean()), 4), "lon": round(float(grp["longitude"].mean()), 4),
            "events": int(len(grp)), "fatal_events": int((grp["fatal"] == 1).sum()),
            "country": grp["country_name"].mode().iat[0] if grp["country_name"].notna().any() else None,
            "cells": cells, "cell_weight_total": int(wsum),
            "tiles": sorted({[int(np.floor(c[0] / TILE) * TILE), int(np.floor(c[1] / TILE) * TILE)].__repr__()
                             for c in cells}),
        })
    for ds in regions:
        for r in regions[ds]:
            r["tiles"] = [json.loads(t) for t in r["tiles"]]

    # ---- monthly panel (events) ------------------------------------------------
    months = pd.period_range(f"{YEARS[0]}-01", LAST_MONTH, freq="M")
    panel = []
    for rid, grp in ev.groupby("region_id"):
        by = grp.groupby("ym")
        n = by.size()
        nf = by["fatal"].apply(lambda s: int((s == 1).sum()))
        nk = by["fatal"].apply(lambda s: int((s >= 0).sum()))
        for m in months:
            panel.append({"region_id": rid, "ym": str(m), "events": int(n.get(m, 0)),
                          "fatal_events": int(nf.get(m, 0)), "known_fatality": int(nk.get(m, 0))})
    panel = pd.DataFrame(panel)
    climate = pd.DataFrame(climate_rows)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "regional_regions.json").write_text(json.dumps(regions, indent=1, ensure_ascii=False), encoding="utf-8")
    climate.to_csv(OUT_DIR / "regional_climate.csv", index=False)
    panel.to_csv(OUT_DIR / "regional_panel.csv", index=False)

    miss = climate[["precip", "wet_root"]].isna().mean() * 100
    print(f"\nregions: global {len(regions['global'])}, NE India {len(regions['ner'])} "
          f"({', '.join(r['name'] for r in regions['ner'])})")
    print(f"POWER cells used: {len(cell_series)} | climate rows {len(climate)} | missing precip {miss['precip']:.2f}% "
          f"wet_root {miss['wet_root']:.2f}%")
    print(f"panel rows {len(panel)} ({len(months)} months) | events in panel: "
          f"{int(panel.events.sum())} | done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
