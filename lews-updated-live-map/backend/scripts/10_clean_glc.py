"""
Clean the NASA Global Landslide Catalog export as the Team Yellow EDA report
prescribes (section 2.2 + 4.2). This is the dataset for the basic model behind
the second Risk Map tab.

Report steps, applied exactly:
  1. drop the near-empty columns notes, storm_name, photo_link
  2. drop the rows with event_import_source = test
  3. keep missing impact and geography values missing: no imputation, and a
     missing fatality/injury count is NOT zero
  4. keep the co-located rows and repeated source links (no de-duplication)
  + event_date is parsed as a date-time; every other column keeps its type.

This export differs from the 11,010-row file the report analysed:
  - it has an extra column, event_time, that is 100% empty. It is dropped
    under step 1's near-empty rule, which gives the report's 27 columns.
    The script stops if event_time ever holds a value.
  - 23 more rows. Step 4 keeps every co-located row; the ones that repeat
    another row's place, time AND title are listed in
    glc_same_title_copies.csv so they can be reviewed.

Reading: only empty cells count as missing. pandas' default NA list would
turn Namibia's country code "NA" into missing, so read glc_clean.csv with
  pd.read_csv(path, keep_default_na=False, na_values=[""], parse_dates=["event_date"])

Outputs (data/processed):
  glc_clean.csv               the cleaned catalog
  glc_clean_report.json       effect of each step + side-by-side with the report
  glc_same_title_copies.csv   co-located same-title rows kept by step 4

  py -3.13 scripts/10_clean_glc.py [--input PATH]
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

BACKEND = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = BACKEND / "data" / "raw" / "Global_Landslide_Catalog_Export.csv"
OUT_DIR = BACKEND / "data" / "processed"

NEAR_EMPTY = ["notes", "storm_name", "photo_link"]  # report 4.2, step 1
EMPTY_ONLY = ["event_time"]  # not in the report's file; dropped only while 100% empty
TEST_SOURCE = "test"  # report 4.2, step 2
RAW_DATE_FORMAT = "%m/%d/%Y %I:%M:%S %p"
OUT_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
READ_KW = dict(keep_default_na=False, na_values=[""], low_memory=False)
COLOCATED_KEY = ["latitude", "longitude", "event_date"]


def counts(series: pd.Series) -> dict:
    return {str(k): int(v) for k, v in series.fillna("(missing)").value_counts().items()}


def impact_stats(frame: pd.DataFrame) -> dict:
    known = frame["fatality_count"].dropna()
    return {
        "deaths": int(frame["fatality_count"].sum()),
        "injuries": int(frame["injury_count"].sum()),
        "known_fatality_rows": int(len(known)),
        "fatal_share_pct": round(float((known > 0).mean() * 100), 1),
    }


def fail(msg: str):
    sys.exit(f"STOP: {msg}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    raw = pd.read_csv(args.input, **READ_KW)
    report = {"input": str(args.input), "raw_shape": list(raw.shape), "steps": {}}

    # ---- Step 1: drop near-empty columns ----------------------------------
    missing_cols = [c for c in NEAR_EMPTY if c not in raw.columns]
    if missing_cols:
        fail(f"expected columns not in file: {missing_cols}")
    extra = [c for c in EMPTY_ONLY if c in raw.columns]
    for c in extra:
        if raw[c].notna().any():
            fail(f"{c} has {int(raw[c].notna().sum())} values; not dropping it - check the export")
    drop_cols = NEAR_EMPTY + extra
    report["steps"]["1_drop_near_empty_columns"] = {
        "dropped": {c: f"{raw[c].isna().mean() * 100:.1f}% missing" for c in drop_cols},
        "note": "event_time is not in the report's file; dropped because it is 100% empty" if extra else None,
        "columns": f"{raw.shape[1]} -> {raw.shape[1] - len(drop_cols)}",
    }
    df = raw.drop(columns=drop_cols)

    # ---- Step 2: drop test records ----------------------------------------
    src = df["event_import_source"]
    is_test = src.eq(TEST_SOURCE)
    loose = src.astype(str).str.strip().str.lower().eq(TEST_SOURCE)
    if int(loose.sum()) != int(is_test.sum()):
        fail(f"test rows with odd spelling/case: {sorted(set(src[loose & ~is_test]))}")
    test_rows = df[is_test]
    test_dates = pd.to_datetime(test_rows["event_date"], format=RAW_DATE_FORMAT)
    free_text = src[src.notna() & ~src.isin(["glc", TEST_SOURCE])]
    report["steps"]["2_drop_test_rows"] = {
        "dropped_rows": int(is_test.sum()),
        "test_rows_years": f"{test_dates.dt.year.min()}-{test_dates.dt.year.max()}",
        "test_rows_deaths": int(test_rows["fatality_count"].sum()),
        "rows": f"{len(df)} -> {int((~is_test).sum())}",
        "kept_free_text_import_source": free_text.tolist(),
    }
    df = df[~is_test].copy()

    # ---- Step 3: no imputation (verify nothing was filled or changed) -------
    kept_raw = raw.loc[df.index, df.columns]
    if not kept_raw.equals(df):
        fail("kept rows differ from the raw file")
    miss_before = kept_raw.isna().sum()
    report["steps"]["3_keep_missing_as_missing"] = {
        "imputed_cells": 0,
        "missing_after_cleaning": {c: {"rows": int(n), "pct": round(n / len(df) * 100, 1)}
                                   for c, n in miss_before.items() if n},
    }

    # ---- Step 4: keep co-located rows and repeated source links -------------
    dup_place = df.duplicated(COLOCATED_KEY, keep=False)
    same_title = df.duplicated(COLOCATED_KEY + ["event_title"], keep=False)
    links = df["source_link"].dropna()
    report["steps"]["4_keep_colocated_and_repeated_links"] = {
        "removed_rows": 0,
        "colocated_rows": int(dup_place.sum()),
        "colocated_groups": int(df[dup_place].groupby(COLOCATED_KEY).ngroups),
        "colocated_rows_also_same_title": int(same_title.sum()),
        "same_title_extra_copies": int(df.duplicated(COLOCATED_KEY + ["event_title"]).sum()),
        "repeated_source_links": int(links.duplicated().sum()),
        "non_missing_source_links": int(len(links)),
        "review_file": "glc_same_title_copies.csv",
    }
    copies = df[same_title].sort_values(COLOCATED_KEY + ["event_title", "event_id"])

    # ---- Preprocessing: parse event_date ----------------------------------
    parsed = pd.to_datetime(df["event_date"], format=RAW_DATE_FORMAT, errors="coerce")
    bad = parsed.isna() & df["event_date"].notna()
    if bad.any():
        fail(f"{int(bad.sum())} event_date values do not parse, e.g. {df.loc[bad, 'event_date'].head(3).tolist()}")
    df["event_date"] = parsed

    # ---- Summary + side-by-side with the report ---------------------------
    raw_minus_test = raw[raw["event_import_source"].ne(TEST_SOURCE)]
    imp_raw, imp_clean = impact_stats(raw), impact_stats(df)
    years = df["event_date"].dt.year
    cat_before, cat_after = counts(raw["landslide_category"]), counts(df["landslide_category"])
    report["clean_shape"] = list(df.shape)
    report["date_range"] = [str(df["event_date"].min()), str(df["event_date"].max())]
    report["events_per_year"] = {int(k): int(v) for k, v in years.value_counts().sort_index().items()}
    report["category_before_after"] = {k: {"before": v, "after": cat_after.get(k, 0),
                                           "removed": v - cat_after.get(k, 0)}
                                       for k, v in cat_before.items()}
    report["impact_raw"], report["impact_clean"] = imp_raw, imp_clean
    report["country_code_NA_kept_as_namibia"] = int(df["country_code"].eq("NA").sum())

    ours = {
        "raw rows": raw.shape[0], "raw columns": raw.shape[1], "test rows dropped": int(is_test.sum()),
        "clean rows": df.shape[0], "clean columns": df.shape[1],
        "events before 2007": int((years < 2007).sum()),
        "known fatality count rows": imp_clean["known_fatality_rows"],
        "fatal share %": imp_clean["fatal_share_pct"],
        "deaths (clean)": imp_clean["deaths"], "injuries (clean)": imp_clean["injuries"],
        "deaths (raw)": imp_raw["deaths"], "injuries (raw)": imp_raw["injuries"],
        "rows missing country_name": int(df["country_name"].isna().sum()),
        "rows missing country_code": int(df["country_code"].isna().sum()),
        "repeated source links": int(links.duplicated().sum()),
        "co-located rows": int(dup_place.sum()),
    }
    paper = {
        "raw rows": 11010, "raw columns": 30, "test rows dropped": 90, "clean rows": 10920, "clean columns": 27,
        "events before 2007": 45, "known fatality count rows": 9567, "fatal share %": 25.2,
        "deaths (clean)": 30816, "injuries (clean)": 4023, "deaths (raw)": 31031, "injuries (raw)": 4029,
        "rows missing country_name": "1,552-1,554", "rows missing country_code": "1,552-1,554",
        "repeated source links": 2715, "co-located rows": 10,
    }
    report["vs_report"] = {k: {"report": paper[k], "this_file": ours[k],
                               "match": str(paper[k]).replace(",", "") == str(ours[k])} for k in paper}
    if len(raw_minus_test) != len(df):
        fail("row count mismatch after cleaning")

    # ---- Write + round-trip check -----------------------------------------
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = OUT_DIR / "glc_clean.csv"
    df.to_csv(out_csv, index=False, date_format=OUT_DATE_FORMAT, encoding="utf-8")
    copies.to_csv(OUT_DIR / "glc_same_title_copies.csv", index=False, date_format=OUT_DATE_FORMAT,
                  encoding="utf-8")
    back = pd.read_csv(out_csv, parse_dates=["event_date"], date_format=OUT_DATE_FORMAT, **READ_KW)
    pd.testing.assert_frame_equal(back, df.reset_index(drop=True), check_exact=True)
    report["round_trip_check"] = "glc_clean.csv re-read equals the cleaned frame exactly"
    (OUT_DIR / "glc_clean_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                                   encoding="utf-8")

    # ---- Console summary --------------------------------------------------
    print(f"raw {raw.shape} -> clean {df.shape}   ({out_csv})")
    for name, step in report["steps"].items():
        print(f"\n[{name}]")
        for k, v in step.items():
            if k != "missing_after_cleaning" and v is not None:
                print(f"  {k}: {v}")
    print("\n  missing after cleaning (kept as missing):")
    for c, m in report["steps"]["3_keep_missing_as_missing"]["missing_after_cleaning"].items():
        print(f"    {c:28s} {m['rows']:>6}  {m['pct']:>5.1f}%")
    print("\nvs EDA report:")
    for k, v in report["vs_report"].items():
        print(f"  {'OK  ' if v['match'] else 'DIFF'} {k:28s} report {str(v['report']):>12}   this file {v['this_file']}")
    print(f"\n{report['round_trip_check']}")


if __name__ == "__main__":
    main()
