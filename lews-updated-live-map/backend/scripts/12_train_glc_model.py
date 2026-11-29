"""
Train the catalog fatality-risk model behind the second Risk Map tab.

Target (EDA section 8): is a reported landslide FATAL (>= 1 recorded death)?
Only events with a known fatality count, and only 2010-2017: 2007-2009
recorded mostly deadly events (70.6% fatal vs 21.2% from 2010), which would
warp the probabilities. Year and source_name are never features.

Two tracks, as the project review proposed:
  pre   Pre-impact hazard triage: latitude, longitude, calendar month
        (sin/cos), admin-division population (log10), landslide_setting,
        landslide_trigger: what is known before / as an alert comes in
  post  Post-event rapid impact estimation: the same + landslide_size, which
        is only known once the slope has failed

Chronological validation:
  train 2010-2014 -> validation 2015 (hyper-parameters, class weighting,
  early stopping, the F1-optimal threshold on the PR curve) -> refit on
  2010-2015 -> TEST 2016-2017, scored once. The deployed model is then refit
  on 2010-2017 with the chosen settings.
Baselines on the same test rows: prevalence (always predict the training
fatal rate), logistic regression on the same features, and XGBoost on
latitude/longitude only.

Also builds what the map serves: 0.5 degree cells holding >= 1 reported
2010-2017 event (cell population = median of its events'), the events for the
regional time series, and the nearest-neighbour population reference for
points outside every cell.

Input : data/processed/glc_model_ready.csv   (scripts/10 -> 11)
Output: data/models/glc_fatality.pkg
        data/processed/glc_model_metrics.json

  py -3.13 scripts/12_train_glc_model.py
"""
import json
import sys
import time
import warnings
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BACKEND = Path(__file__).resolve().parent.parent
IN_CSV = BACKEND / "data" / "processed" / "glc_model_ready.csv"
OUT_PKG = BACKEND / "data" / "models" / "glc_fatality.pkg"
OUT_METRICS = BACKEND / "data" / "processed" / "glc_model_metrics.json"
READ_KW = dict(keep_default_na=False, na_values=[""], low_memory=False)

YEARS = (2010, 2017)
TRAIN, VAL, TEST = (2010, 2014), (2015, 2015), (2016, 2017)
NUM = ["latitude", "longitude", "month_sin", "month_cos", "log_population"]
TRACKS = {
    "pre": {"label": "Pre-impact hazard triage", "cat": ["landslide_setting", "landslide_trigger"]},
    "post": {"label": "Post-event rapid impact estimation",
             "cat": ["landslide_setting", "landslide_trigger", "landslide_size"]},
}
FEATURE_GROUPS = {"latitude": "latitude", "longitude": "longitude", "month_sin": "month", "month_cos": "month",
                  "log_population": "population", "landslide_setting": "setting",
                  "landslide_trigger": "trigger", "landslide_size": "size"}
MIN_LEVEL = 20  # category levels rarer than this in the fitting rows -> "other"
GRID = {"max_depth": [3, 4, 5, 6], "min_child_weight": [1, 5, 10], "weighted": [False, True]}
FIXED = {"learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0}
CELL_DEG = 0.5
REF_YEARS = (2010, 2015)  # population reference, same as scripts/11
LOW_TIER_RECALL = 0.95
SEED = 7

# sklearn 1.6 + recent scipy: harmless "Unknown solver options: iprint" from lbfgs
warnings.filterwarnings("ignore", message="Unknown solver options")


# --------------------------------------------------------------------------- data
def load() -> pd.DataFrame:
    df = pd.read_csv(IN_CSV, parse_dates=["event_date"], **READ_KW)
    df["year"] = df["event_date"].dt.year
    df["month"] = df["event_date"].dt.month
    for c in ("landslide_setting", "landslide_trigger", "landslide_size"):
        df[c] = df[c].fillna("unknown")
    return df


def fit_levels(rows: pd.DataFrame, track: str) -> dict:
    levels = {}
    for c in TRACKS[track]["cat"]:
        counts = rows[c].value_counts()
        keep = sorted(counts[counts >= MIN_LEVEL].index)
        levels[c] = keep + [x for x in ("other", "unknown") if x not in keep]
    return levels


def features(rows: pd.DataFrame, track: str, levels: dict) -> pd.DataFrame:
    X = pd.DataFrame(index=rows.index)
    X["latitude"] = rows["latitude"].astype(float)
    X["longitude"] = rows["longitude"].astype(float)
    m = rows["month"].astype(float)
    X["month_sin"] = np.sin(2 * np.pi * m / 12)
    X["month_cos"] = np.cos(2 * np.pi * m / 12)
    X["log_population"] = np.log10(rows["admin_division_population"].astype(float))
    for c in TRACKS[track]["cat"]:
        v = rows[c].where(rows[c].isin(levels[c]), "other")
        X[c] = pd.Categorical(v, categories=levels[c])
    return X


def between(s, span):
    return s.between(span[0], span[1])


# --------------------------------------------------------------------------- models
def make_xgb(params: dict, n_estimators: int, early_stop: bool, pos_weight: float):
    return xgb.XGBClassifier(
        objective="binary:logistic", tree_method="hist", enable_categorical=True, eval_metric="logloss",
        n_estimators=n_estimators, early_stopping_rounds=100 if early_stop else None,
        scale_pos_weight=pos_weight, random_state=SEED, n_jobs=4, **FIXED, **params)


def make_logreg(cats):
    pre = ColumnTransformer([("num", StandardScaler(), NUM),
                             ("cat", OneHotEncoder(handle_unknown="ignore"), cats)])
    return Pipeline([("pre", pre), ("lr", LogisticRegression(max_iter=5000))])


def pos_weight_for(y, weighted):
    return float((y == 0).sum() / max(1, (y == 1).sum())) if weighted else 1.0


def platt(p_val, y_val):
    """Logistic recalibration of a class-weighted model's scores (fit on validation)."""
    z = np.log(np.clip(p_val, 1e-6, 1 - 1e-6) / (1 - np.clip(p_val, 1e-6, 1 - 1e-6))).reshape(-1, 1)
    lr = LogisticRegression().fit(z, y_val)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def apply_platt(p, ab):
    if ab is None:
        return p
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    return 1 / (1 + np.exp(-(ab[0] * z + ab[1])))


# --------------------------------------------------------------------------- metrics
def scores(y, p, thr=None) -> dict:
    y = np.asarray(y)
    out = {"n": int(len(y)), "fatal": int(y.sum()), "prevalence": round(float(y.mean()), 4),
           "roc_auc": round(float(roc_auc_score(y, p)), 4) if len(set(y)) > 1 else None,
           "pr_auc": round(float(average_precision_score(y, p)), 4),
           "brier": round(float(brier_score_loss(y, p)), 4)}
    if thr is not None:
        pred = (p >= thr).astype(int)
        out.update({"threshold": round(float(thr), 4),
                    "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
                    "recall": round(float(recall_score(y, pred)), 4),
                    "f1": round(float(f1_score(y, pred)), 4),
                    "flagged_pct": round(float(pred.mean() * 100), 1)})
    return out


def f1_threshold(y, p) -> float:
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    return float(thr[int(np.argmax(f1))])


def recall_threshold(y, p, target) -> float:
    """Highest score that still catches `target` of the fatal events."""
    _, rec, thr = precision_recall_curve(y, p)
    return float(thr[np.where(rec[:-1] >= target)[0][-1]])


def tier_of(p, cut):
    return np.where(p >= cut["high"], "HIGH", np.where(p >= cut["elevated"], "ELEVATED", "LOW"))


def tier_table(y, p, cut) -> dict:
    y, t = np.asarray(y), tier_of(p, cut)
    return {name: {"events_pct": round(float((t == name).mean() * 100), 1),
                   "fatal_rate_pct": round(float(y[t == name].mean() * 100), 1) if (t == name).any() else None,
                   "share_of_fatal_pct": round(float(y[t == name].sum() / max(1, y.sum()) * 100), 1)}
            for name in ("LOW", "ELEVATED", "HIGH")}


def calibration(y, p, bins=10):
    q = pd.qcut(pd.Series(p), bins, duplicates="drop")
    g = pd.DataFrame({"p": p, "y": np.asarray(y), "b": q}).groupby("b", observed=True)
    return [{"mean_predicted": round(float(r.p.mean()), 4), "observed_fatal_rate": round(float(r.y.mean()), 4),
             "n": int(len(r))} for _, r in g]


def shap_groups(booster, X) -> np.ndarray:
    """TreeSHAP contributions (log-odds) per feature group, plus the bias column."""
    contrib = booster.predict(xgb.DMatrix(X, enable_categorical=True), pred_contribs=True)
    cols = list(X.columns)
    groups = list(dict.fromkeys(FEATURE_GROUPS[c] for c in cols))
    out = np.zeros((len(X), len(groups)))
    for j, c in enumerate(cols):
        out[:, groups.index(FEATURE_GROUPS[c])] += contrib[:, j]
    return out, groups, contrib[:, -1]


# --------------------------------------------------------------------------- per track
def run_track(df: pd.DataFrame, track: str) -> dict:
    cats = TRACKS[track]["cat"]
    lab = df[df["fatality_count"].notna() & between(df["year"], YEARS)].copy()
    lab["y"] = (lab["fatality_count"] > 0).astype(int)
    tr, va, te = (lab[between(lab["year"], s)] for s in (TRAIN, VAL, TEST))
    trva = lab[between(lab["year"], (TRAIN[0], VAL[1]))]

    # 1) model selection on 2015
    lv = fit_levels(tr, track)
    Xtr, Xva = features(tr, track, lv), features(va, track, lv)
    trials = []
    for depth, mcw, weighted in product(GRID["max_depth"], GRID["min_child_weight"], GRID["weighted"]):
        params = {"max_depth": depth, "min_child_weight": mcw}
        m = make_xgb(params, 3000, True, pos_weight_for(tr.y, weighted)).fit(
            Xtr, tr.y, eval_set=[(Xva, va.y)], verbose=False)
        p = m.predict_proba(Xva)[:, 1]
        trials.append({"params": params, "weighted": weighted, "n_estimators": int(m.best_iteration) + 1,
                       "val_pr_auc": float(average_precision_score(va.y, p)),
                       "val_roc_auc": float(roc_auc_score(va.y, p)), "_p": p})
    best = max(trials, key=lambda t: t["val_pr_auc"])
    ab = platt(best["_p"], va.y.to_numpy()) if best["weighted"] else None
    p_val = apply_platt(best["_p"], ab)
    thr = f1_threshold(va.y.to_numpy(), p_val)
    cut = {"high": thr, "elevated": min(thr, recall_threshold(va.y.to_numpy(), p_val, LOW_TIER_RECALL))}

    # logistic regression, same features, same selection data
    lr_val = make_logreg(cats).fit(Xtr, tr.y)
    lr_val_p = lr_val.predict_proba(Xva)[:, 1]
    lr_thr = f1_threshold(va.y.to_numpy(), lr_val_p)

    # 2) test: refit on 2010-2015, score 2016-2017 once
    lv2 = fit_levels(trva, track)
    Xtrva, Xte = features(trva, track, lv2), features(te, track, lv2)
    pw = pos_weight_for(trva.y, best["weighted"])
    m_test = make_xgb(best["params"], best["n_estimators"], False, pw).fit(Xtrva, trva.y, verbose=False)
    p_te = apply_platt(m_test.predict_proba(Xte)[:, 1], ab)
    lr_test = make_logreg(cats).fit(Xtrva, trva.y)
    p_lr = lr_test.predict_proba(Xte)[:, 1]
    loc_cols = ["latitude", "longitude"]
    m_loc = make_xgb(best["params"], best["n_estimators"], False, 1.0).fit(Xtrva[loc_cols], trva.y, verbose=False)
    p_loc = m_loc.predict_proba(Xte[loc_cols])[:, 1]
    p_prev = np.full(len(te), float(trva.y.mean()))

    test = {
        "xgboost": scores(te.y, p_te, thr),
        "logistic_regression": scores(te.y, p_lr, lr_thr),
        "location_only_xgboost": scores(te.y, p_loc),
        "prevalence_baseline": scores(te.y, p_prev),
    }
    by_year = {int(y): scores(te.y[te.year == y], p_te[(te.year == y).to_numpy()], thr) for y in sorted(te.year.unique())}
    imp = te["population_imputed"].astype(bool).to_numpy()
    by_pop = {"population_recorded": scores(te.y[~imp], p_te[~imp], thr),
              "population_imputed": scores(te.y[imp], p_te[imp], thr)}
    sg, groups, _ = shap_groups(m_test.get_booster(), Xte)
    importance = sorted(({"feature": g, "mean_abs_shap": round(float(np.abs(sg[:, i]).mean()), 4)}
                         for i, g in enumerate(groups)), key=lambda r: -r["mean_abs_shap"])

    # 3) deployed model: refit on 2010-2017
    lv3 = fit_levels(lab, track)
    Xall = features(lab, track, lv3)
    m_final = make_xgb(best["params"], best["n_estimators"], False, pos_weight_for(lab.y, best["weighted"])).fit(
        Xall, lab.y, verbose=False)
    # sanity: SHAP rows sum to the model's log-odds
    sg_all, groups_all, bias = shap_groups(m_final.get_booster(), Xall.head(200))
    margin = m_final.get_booster().predict(xgb.DMatrix(Xall.head(200), enable_categorical=True), output_margin=True)
    shap_gap = float(np.abs(sg_all.sum(1) + bias - margin).max())
    if shap_gap > 1e-3:
        sys.exit(f"STOP: SHAP contributions do not add up to the model output (gap {shap_gap})")

    for t in trials:
        t.pop("_p")
    return {
        "label": TRACKS[track]["label"],
        "features": NUM + cats,
        "levels": lv3,
        "level_counts": {c: {str(k): int(v) for k, v in lab[c].where(lab[c].isin(lv3[c]), "other")
                             .value_counts().items()} for c in cats},
        "booster": bytes(m_final.get_booster().save_raw("json")),
        "platt": ab,
        "selected": {"params": {**FIXED, **best["params"]}, "class_weighted": best["weighted"],
                     "n_estimators": best["n_estimators"], "val_pr_auc": round(best["val_pr_auc"], 4),
                     "val_roc_auc": round(best["val_roc_auc"], 4)},
        "selection_trials": sorted(trials, key=lambda t: -t["val_pr_auc"])[:8],
        "threshold": {"high": round(cut["high"], 4), "elevated": round(cut["elevated"], 4),
                      "train_fatal_rate": round(float(tr.y.mean()), 4),
                      "rule": "HIGH >= the F1-optimal threshold on the 2015 validation PR curve; "
                              f"ELEVATED >= the highest score that still caught {LOW_TIER_RECALL:.0%} of "
                              "2015's fatal events; LOW below"},
        "validation": scores(va.y, p_val, thr),
        "test": test, "test_by_year": by_year, "test_by_population_source": by_pop,
        "test_tiers": tier_table(te.y, p_te, cut),
        "calibration_test": calibration(te.y, p_te),
        "global_importance_test": importance,
        "rows": {"train_2010_2014": int(len(tr)), "validation_2015": int(len(va)), "test_2016_2017": int(len(te)),
                 "deployed_fit_2010_2017": int(len(lab))},
        "shap_check_max_gap": shap_gap,
    }


# --------------------------------------------------------------------------- map data
def map_data(df: pd.DataFrame) -> dict:
    ev = df[between(df["year"], YEARS)].copy()
    ev["fatal"] = np.where(ev["fatality_count"].isna(), -1, (ev["fatality_count"] > 0).astype(int))
    ev["ci"] = np.floor(ev["latitude"] / CELL_DEG).astype(int)
    ev["cj"] = np.floor(ev["longitude"] / CELL_DEG).astype(int)
    g = ev.groupby(["ci", "cj"])
    cells = g.agg(n=("event_id", "size"), n_known=("fatal", lambda s: int((s >= 0).sum())),
                  n_fatal=("fatal", lambda s: int((s == 1).sum())),
                  population=("admin_division_population", "median"),
                  country=("country_name", lambda s: s.mode().iat[0])).reset_index()
    ref = df[between(df["year"], REF_YEARS) & ~df["population_imputed"].astype(bool)]
    return {
        "cells": {"deg": CELL_DEG, "ci": cells.ci.to_numpy(np.int32), "cj": cells.cj.to_numpy(np.int32),
                  "n": cells.n.to_numpy(np.int32), "n_known": cells.n_known.to_numpy(np.int32),
                  "n_fatal": cells.n_fatal.to_numpy(np.int32), "population": cells.population.to_numpy(float),
                  "country": cells.country.to_numpy(object)},
        "events": {"lat": ev.latitude.to_numpy(float), "lon": ev.longitude.to_numpy(float),
                   "year": ev.year.to_numpy(np.int16), "month": ev.month.to_numpy(np.int8),
                   "fatal": ev.fatal.to_numpy(np.int8), "deaths": ev.fatality_count.to_numpy(float)},
        "population_ref": {"lat": ref.latitude.to_numpy(float), "lon": ref.longitude.to_numpy(float),
                           "population": ref.admin_division_population.to_numpy(float), "k": 1},
    }


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    df = load()
    tracks = {name: run_track(df, name) for name in TRACKS}
    md = map_data(df)
    pkg = {
        "version": "glc-fatality-1.0",
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "xgboost_version": xgb.__version__,
        "target": "fatal (>= 1 recorded death) vs non-fatal, reported landslides with a known fatality count",
        "years": list(YEARS), "splits": {"train": list(TRAIN), "validation": list(VAL), "test": list(TEST)},
        "num_features": NUM, "feature_groups": FEATURE_GROUPS,
        "tracks": tracks, **md,
        "source": "NASA Global Landslide Catalog export, cleaned per the Team Yellow EDA (scripts/10), "
                  "country/population k-NN imputed (scripts/11)",
    }
    OUT_PKG.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pkg, OUT_PKG, compress=3)

    metrics = {k: v for k, v in pkg.items() if k not in ("cells", "events", "population_ref", "tracks")}
    metrics["tracks"] = {n: {k: v for k, v in t.items() if k not in ("booster",)} for n, t in tracks.items()}
    metrics["map_cells"] = int(len(md["cells"]["n"]))
    OUT_METRICS.write_text(json.dumps(metrics, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    for n, t in tracks.items():
        print(f"\n=== {n}: {t['label']}  rows {t['rows']}")
        print(f"  selected {t['selected']}")
        print(f"  thresholds elevated {t['threshold']['elevated']} / high {t['threshold']['high']}")
        print(f"  test tiers {t['test_tiers']}")
        print(f"  validation 2015: {t['validation']}")
        for k, v in t["test"].items():
            print(f"  TEST {k:24s} {v}")
        for k, v in t["test_by_year"].items():
            print(f"  test {k}: {v}")
        for k, v in t["test_by_population_source"].items():
            print(f"  test {k}: {v}")
        print(f"  importance {t['global_importance_test']}")
        print(f"  calibration {[(c['mean_predicted'], c['observed_fatal_rate']) for c in t['calibration_test']]}")
    print(f"\ncells {metrics['map_cells']} | events {len(md['events']['lat'])} | pop ref {len(md['population_ref']['lat'])}")
    print(f"wrote {OUT_PKG} ({OUT_PKG.stat().st_size / 1e6:.2f} MB) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
