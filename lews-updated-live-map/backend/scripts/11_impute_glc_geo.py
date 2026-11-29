"""
Recover the missing country and admin-division population of the Global
Landslide Catalog rows with a k-nearest-neighbour join on great-circle
(haversine) distance to the 2010-2015 rows, as the project review proposed.

Why: every 2017 row and 24% of 2016 rows skipped the catalog's geocoding step
(country, population and gazetteer fields empty) although their coordinates
are valid. Without them the most recent years cannot serve as the
chronological test set.

What is filled:
  country_name / country_code   where missing; majority vote of the k nearest
                                2010-2015 rows that have a country
  admin_division_population     where missing OR zero; median of the k nearest
                                2010-2015 rows with a population > 0.
                                Zero is treated as missing: no administrative
                                division has zero people (1,102 rows, mostly
                                China/Indonesia/Nepal, are gazetteer gaps), and
                                the EDA counts them as missing too (24.3%).
                                All years are filled, not only 2016-2017, so
                                training and test rows are treated the same.
k is chosen on a 20% hold-out of the reference rows (country accuracy and
population error), not assumed. Flags *_imputed and the distance to the
nearest reference row are kept with every filled value.

Input : data/processed/glc_clean.csv       (scripts/10)
Output: data/processed/glc_model_ready.csv
        data/processed/glc_impute_report.json

  py -3.13 scripts/11_impute_glc_geo.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

BACKEND = Path(__file__).resolve().parent.parent
IN_CSV = BACKEND / "data" / "processed" / "glc_clean.csv"
OUT_CSV = BACKEND / "data" / "processed" / "glc_model_ready.csv"
OUT_REPORT = BACKEND / "data" / "processed" / "glc_impute_report.json"
READ_KW = dict(keep_default_na=False, na_values=[""], low_memory=False)
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
REF_YEARS = (2010, 2015)
K_CANDIDATES = [1, 3, 5, 10, 20]
EARTH_KM = 6371.0088
SEED = 7


def _rad(lat, lon):
    return np.radians(np.column_stack([lat, lon]))


def knn_country(tree, ref_country, ref_code, q_lat, q_lon, k):
    dist, idx = tree.query(_rad(q_lat, q_lon), k=k)
    names, codes = [], []
    for row in idx:
        votes = pd.Series(ref_country[row])
        counts = votes.value_counts()
        top = counts[counts == counts.max()].index
        # tie -> the candidate held by the nearest neighbour
        winner = next(v for v in votes if v in set(top))
        names.append(winner)
        codes.append(ref_code[row][list(votes).index(winner)])
    return np.array(names, dtype=object), np.array(codes, dtype=object), dist[:, 0] * EARTH_KM


def knn_population(tree, ref_pop, q_lat, q_lon, k):
    dist, idx = tree.query(_rad(q_lat, q_lon), k=k)
    return np.median(ref_pop[idx], axis=1), dist[:, 0] * EARTH_KM


def choose_k(ref, value_col, kind):
    """Score each k on a random 20% hold-out of the reference rows."""
    rng = np.random.default_rng(SEED)
    hold = rng.random(len(ref)) < 0.2
    fit, test = ref[~hold], ref[hold]
    tree = BallTree(_rad(fit.latitude, fit.longitude), metric="haversine")
    scores = {}
    for k in K_CANDIDATES:
        if kind == "country":
            pred, _, _ = knn_country(tree, fit.country_name.to_numpy(), fit.country_code.to_numpy(),
                                     test.latitude, test.longitude, k)
            scores[k] = {"accuracy_pct": round(float((pred == test.country_name.to_numpy()).mean() * 100), 2)}
        else:
            pred, _ = knn_population(tree, fit[value_col].to_numpy(), test.latitude, test.longitude, k)
            ratio = np.abs(np.log10(pred) - np.log10(test[value_col].to_numpy()))
            scores[k] = {"median_abs_log10_error": round(float(np.median(ratio)), 3),
                         "within_factor_2_pct": round(float((ratio <= np.log10(2)).mean() * 100), 1),
                         "exact_pct": round(float((ratio < 1e-9).mean() * 100), 1)}
    if kind == "country":
        best = max(K_CANDIDATES, key=lambda k: (scores[k]["accuracy_pct"], -k))
    else:
        best = min(K_CANDIDATES, key=lambda k: (scores[k]["median_abs_log10_error"], k))
    return best, scores, {"fit_rows": int(len(fit)), "holdout_rows": int(len(test))}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    df = pd.read_csv(IN_CSV, parse_dates=["event_date"], **READ_KW)
    year = df["event_date"].dt.year
    report = {"input": str(IN_CSV), "rows": int(len(df)), "reference_years": list(REF_YEARS)}

    pop = df["admin_division_population"]
    report["population_before"] = {"missing": int(pop.isna().sum()), "zero": int((pop == 0).sum())}
    in_ref_years = year.between(*REF_YEARS)

    # ---- country ----------------------------------------------------------
    ref_c = df[in_ref_years & df.country_name.notna()]
    k_c, scores_c, sizes_c = choose_k(ref_c, None, "country")
    tree_c = BallTree(_rad(ref_c.latitude, ref_c.longitude), metric="haversine")
    need_c = df.country_name.isna()
    names, codes, d_c = knn_country(tree_c, ref_c.country_name.to_numpy(), ref_c.country_code.to_numpy(),
                                    df.loc[need_c, "latitude"], df.loc[need_c, "longitude"], k_c)
    df["country_imputed"] = need_c
    df.loc[need_c, "country_name"] = names
    df.loc[need_c, "country_code"] = codes

    # ---- population -------------------------------------------------------
    valid_pop = pop.notna() & (pop > 0)
    ref_p = df[in_ref_years & valid_pop]
    k_p, scores_p, sizes_p = choose_k(ref_p, "admin_division_population", "population")
    tree_p = BallTree(_rad(ref_p.latitude, ref_p.longitude), metric="haversine")
    need_p = ~valid_pop
    vals, d_p = knn_population(tree_p, ref_p.admin_division_population.to_numpy(),
                               df.loc[need_p, "latitude"], df.loc[need_p, "longitude"], k_p)
    df["population_imputed"] = need_p
    df.loc[need_p, "admin_division_population"] = vals

    df["impute_nn_km"] = np.nan
    df.loc[need_p, "impute_nn_km"] = d_p
    dist_c = pd.Series(np.nan, index=df.index)
    dist_c[need_c] = d_c

    def dist_summary(d):
        d = pd.Series(d)
        return {"median_km": round(float(d.median()), 1), "p90_km": round(float(d.quantile(0.9)), 1),
                "max_km": round(float(d.max()), 1), "over_100km": int((d > 100).sum())}

    report["country"] = {
        "k": k_c, "holdout_scores": scores_c, **sizes_c,
        "filled_rows": int(need_c.sum()),
        "filled_by_year": {int(k): int(v) for k, v in year[need_c].value_counts().sort_index().items()},
        "nearest_reference_distance": dist_summary(d_c),
    }
    report["population"] = {
        "k": k_p, "holdout_scores": scores_p, **sizes_p,
        "filled_rows": int(need_p.sum()),
        "filled_missing": int(pop.isna().sum()), "filled_zero": int((pop == 0).sum()),
        "filled_by_year": {int(k): int(v) for k, v in year[need_p].value_counts().sort_index().items()},
        "nearest_reference_distance": dist_summary(d_p),
    }
    report["after"] = {"country_missing": int(df.country_name.isna().sum()),
                       "population_missing": int(df.admin_division_population.isna().sum())}
    if report["after"]["country_missing"] or report["after"]["population_missing"]:
        sys.exit(f"STOP: values still missing after imputation: {report['after']}")

    df.to_csv(OUT_CSV, index=False, date_format=DATE_FORMAT, encoding="utf-8")
    back = pd.read_csv(OUT_CSV, parse_dates=["event_date"], date_format=DATE_FORMAT, **READ_KW)
    pd.testing.assert_frame_equal(back, df, check_exact=False, rtol=1e-12)
    report["output"] = str(OUT_CSV)
    OUT_REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"rows {len(df)} -> {OUT_CSV.name}")
    for key in ("country", "population"):
        r = report[key]
        print(f"\n[{key}] k={r['k']} (chosen on {r['holdout_rows']} hold-out rows)  filled {r['filled_rows']}")
        for k, s in r["holdout_scores"].items():
            print(f"   k={k:<3} {s}")
        print(f"   filled by year: {r['filled_by_year']}")
        print(f"   nearest 2010-2015 reference row: {r['nearest_reference_distance']}")
    print(f"\nafter: {report['after']}")


if __name__ == "__main__":
    main()
