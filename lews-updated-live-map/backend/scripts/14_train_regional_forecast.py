"""
Regional time-series models + seasonal forecast, for both datasets
(global 2-degree regions, NE-India states), from scripts/13's panels.

Target: reported landslides per region per month.

Candidates (all forecast from information available in advance or live):
  flat             region's mean monthly count
  climatology      region's raw calendar-month mean
  seasonal_index   level x shrunk seasonal index (rain-informed prior)
  glm_seasonal     Poisson GLM: level, seasonal index, normal rain, month
  glm_weather      + this month's rain anomaly, last month's, soil-wetness anomaly
  gbm_seasonal     Poisson gradient boosting on the seasonal inputs (+ lat/lon global)
  gbm_weather      + the live weather anomalies
No lagged counts: the catalogue stops in 2017, so a live 2026 forecast could
not supply them.

Selection: rolling origin, validation years 2013, 2014, 2015 (each fit on
2010..year-1), pooled mean Poisson deviance. TEST: refit on 2010-2015,
scored once on 2016-01..2017-09. 80% intervals from a negative binomial whose
dispersion is estimated on the validation folds; their test coverage is
reported. Deployed: the selected model refit on 2010-01..2017-09.

Input : data/processed/regional_{regions.json,climate.csv,panel.csv}
Output: data/models/regional_forecast.pkg
        data/processed/regional_forecast_metrics.json

  py -3.13 scripts/14_train_regional_forecast.py
"""
import json
import os
import sys
import time
import warnings

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))  # silence joblib's wmic probe
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import mean_absolute_error, mean_poisson_deviance
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND))
from app.services import regional_features as rf  # noqa: E402

PROC = BACKEND / "data" / "processed"
OUT_PKG = BACKEND / "data" / "models" / "regional_forecast.pkg"
OUT_METRICS = PROC / "regional_forecast_metrics.json"
VAL_YEARS = [2013, 2014, 2015]
TEST = ("2016-01", "2017-09")
FIRST = "2010-01"
LAST = "2017-09"
MU_FLOOR = 0.01
GBM_GRID = [{"max_leaf_nodes": 15, "max_iter": 200}, {"max_leaf_nodes": 31, "max_iter": 300}]
SEED = 7
warnings.filterwarnings("ignore", message="Unknown solver options")


def load():
    panel = pd.read_csv(PROC / "regional_panel.csv")
    climate = pd.read_csv(PROC / "regional_climate.csv")
    regions = json.loads((PROC / "regional_regions.json").read_text(encoding="utf-8"))
    ci = climate.set_index(["region_id", "ym"])
    prev = (pd.PeriodIndex(panel["ym"], freq="M") - 1).astype(str)
    keys = list(zip(panel["region_id"], panel["ym"]))
    keys_prev = list(zip(panel["region_id"], prev))
    panel["precip"] = ci["precip"].reindex(keys).to_numpy()
    panel["wet_root"] = ci["wet_root"].reindex(keys).to_numpy()
    panel["precip_prev"] = ci["precip"].reindex(keys_prev).to_numpy()
    panel["month"] = panel["ym"].str[5:7].astype(int)
    return panel, climate, regions


def window(panel, start, end):
    return panel[(panel["ym"] >= start) & (panel["ym"] <= end)]


def specs(dataset):
    geo = rf.GEO if dataset == "global" else []
    return {
        "flat": ("base", None), "climatology": ("base", None), "seasonal_index": ("base", None),
        "glm_seasonal": ("glm", rf.SEASONAL), "glm_weather": ("glm", rf.SEASONAL + rf.WEATHER),
        "gbm_seasonal": ("gbm", rf.SEASONAL + geo), "gbm_weather": ("gbm", rf.SEASONAL + rf.WEATHER + geo),
    }


def make(kind, cfg, dataset):
    if kind == "glm":
        return make_pipeline(StandardScaler(), PoissonRegressor(alpha=1e-4, max_iter=2000))
    return HistGradientBoostingRegressor(loss="poisson", learning_rate=0.05, l2_regularization=1.0,
                                         min_samples_leaf=40 if dataset == "global" else 20,
                                         random_state=SEED, **cfg)


def baseline(name, rows, stats):
    rid, m = rows["region_id"].to_numpy(), rows["month"].to_numpy() - 1
    if name == "flat":
        mu = np.array([stats[r]["level"] for r in rid])
    elif name == "climatology":
        mu = np.array([stats[r]["clim"][i] for r, i in zip(rid, m)])
    else:
        mu = np.array([stats[r]["level"] * np.exp(stats[r]["log_season"][i]) for r, i in zip(rid, m)])
    return np.maximum(mu, MU_FLOOR)


class Fold:
    """Stats + features for one fit window and its evaluation rows."""

    def __init__(self, panel, norm, meta, fit_rng, eval_rng, bounds):
        self.fit = window(panel, *fit_rng)
        self.ev = window(panel, *eval_rng)
        rids = sorted(panel["region_id"].unique())
        self.stats = rf.fit_region_stats(self.fit, norm, rids)
        self.Xf = rf.build(self.fit, norm, self.stats, meta, bounds)
        self.Xe = rf.build(self.ev, norm, self.stats, meta, bounds)


def run_model(name, spec, cfg, fold, dataset):
    kind, feats = spec
    if kind == "base":
        return baseline(name, fold.ev, fold.stats), None
    model = make(kind, cfg, dataset).fit(fold.Xf[feats], fold.fit["events"])
    return np.maximum(model.predict(fold.Xe[feats]), MU_FLOOR), model


def metrics(y, mu, rows=None, min_events=12):
    y, mu = np.asarray(y, float), np.asarray(mu, float)
    out = {"mean_poisson_deviance": round(float(mean_poisson_deviance(y, mu)), 4),
           "mae": round(float(mean_absolute_error(y, mu)), 4),
           "observed_total": int(y.sum()), "predicted_total": round(float(mu.sum()), 1)}
    if rows is not None:
        df = pd.DataFrame({"r": rows["region_id"].to_numpy(), "y": y, "mu": mu})
        cors = [g["y"].corr(g["mu"]) for _, g in df.groupby("r") if g["y"].sum() >= min_events and g["mu"].std() > 0]
        cors = [c for c in cors if np.isfinite(c)]
        out["within_region_corr"] = round(float(np.mean(cors)), 3) if cors else None
        out["regions_for_corr"] = len(cors)
    return out


def nb_interval(mu, alpha, q=(0.1, 0.9)):
    mu = np.asarray(mu, float)
    if alpha <= 1e-6:
        return sps.poisson.ppf(q[0], mu), sps.poisson.ppf(q[1], mu)
    n = 1.0 / alpha
    p = n / (n + mu)
    return sps.nbinom.ppf(q[0], n, p), sps.nbinom.ppf(q[1], n, p)


def train_dataset(dataset, panel, norm, meta):
    t0 = time.time()
    sp = specs(dataset)
    # Weather anomalies clipped to the central 99% seen in the panel (covariates
    # only, no labels involved), in training and in live use alike.
    rids = sorted(panel["region_id"].unique())
    bounds = rf.weather_bounds(rf.build(panel, norm, rf.fit_region_stats(panel, norm, rids), meta))
    cand = []  # (label, name, cfg)
    for name, (kind, _) in sp.items():
        if kind == "gbm":
            cand += [(f"{name}[leaves={c['max_leaf_nodes']},iter={c['max_iter']}]", name, c) for c in GBM_GRID]
        else:
            cand.append((name, name, None))

    # ---- rolling-origin validation -------------------------------------------
    val_y, val_mu = {c[0]: [] for c in cand}, {c[0]: [] for c in cand}
    for vy in VAL_YEARS:
        fold = Fold(panel, norm, meta, (FIRST, f"{vy - 1}-12"), (f"{vy}-01", f"{vy}-12"), bounds)
        for label, name, cfg in cand:
            mu, _ = run_model(name, sp[name], cfg, fold, dataset)
            val_y[label].append(fold.ev["events"].to_numpy())
            val_mu[label].append(mu)
    val = {label: metrics(np.concatenate(val_y[label]), np.concatenate(val_mu[label])) for label, _, _ in cand}
    # best config per model family, then the best family
    best_cfg = {}
    for label, name, cfg in cand:
        d = val[label]["mean_poisson_deviance"]
        if name not in best_cfg or d < best_cfg[name][0]:
            best_cfg[name] = (d, cfg, label)
    chosen = min(best_cfg, key=lambda n: best_cfg[n][0])
    y_v, mu_v = np.concatenate(val_y[best_cfg[chosen][2]]), np.concatenate(val_mu[best_cfg[chosen][2]])
    alpha = float(max(0.0, ((y_v - mu_v) ** 2 - mu_v).sum() / (mu_v ** 2).sum()))

    # ---- test: fit 2010-2015, score 2016-01..2017-09 --------------------------
    fold = Fold(panel, norm, meta, (FIRST, "2015-12"), TEST, bounds)
    y_t = fold.ev["events"].to_numpy()
    test, test_mu, test_models = {}, {}, {}
    for name in sp:
        mu, model = run_model(name, sp[name], best_cfg[name][1], fold, dataset)
        test[name] = metrics(y_t, mu, fold.ev)
        test_mu[name], test_models[name] = mu, model
    clim_dev = test["climatology"]["mean_poisson_deviance"]
    for name in test:
        test[name]["deviance_skill_vs_climatology"] = round(1 - test[name]["mean_poisson_deviance"] / clim_dev, 3)
    lo, hi = nb_interval(test_mu[chosen], alpha)
    coverage = float(((y_t >= lo) & (y_t <= hi)).mean())
    active = np.array([fold.stats[r]["level"] * 72 >= 12 for r in fold.ev["region_id"]])
    coverage_active = float(((y_t >= lo) & (y_t <= hi))[active].mean()) if active.any() else None
    test_active = {n: metrics(y_t[active], test_mu[n][active], fold.ev[active]) for n in ("climatology", "seasonal_index",
                                                                                          "glm_weather", "gbm_seasonal",
                                                                                          "gbm_weather")}
    importance = None
    if sp[chosen][0] != "base":
        feats = sp[chosen][1]
        pi = permutation_importance(test_models[chosen], fold.Xe[feats], y_t, scoring="neg_mean_poisson_deviance",
                                    n_repeats=5, random_state=SEED)
        importance = sorted(({"feature": f, "deviance_increase": round(float(m), 5)}
                             for f, m in zip(feats, pi.importances_mean)), key=lambda r: -r["deviance_increase"])
    backtest = {"months": sorted(fold.ev["ym"].unique()), "mu": {}, "lo": {}, "hi": {}, "clim": {}}
    bt = fold.ev.assign(mu=test_mu[chosen], lo=lo, hi=hi, clim=test_mu["climatology"])
    for rid, g in bt.groupby("region_id"):
        g = g.sort_values("ym")
        backtest["mu"][rid] = np.round(g["mu"].to_numpy(), 3)
        backtest["lo"][rid] = g["lo"].to_numpy().astype(np.int16)
        backtest["hi"][rid] = g["hi"].to_numpy().astype(np.int16)
        backtest["clim"][rid] = np.round(g["clim"].to_numpy(), 3)

    # ---- deploy: refit on everything ------------------------------------------
    full = Fold(panel, norm, meta, (FIRST, LAST), (FIRST, LAST), bounds)
    model = None
    if sp[chosen][0] != "base":
        model = make(sp[chosen][0], best_cfg[chosen][1], dataset).fit(full.Xf[sp[chosen][1]], full.fit["events"])
    report = {
        "dataset": dataset, "regions": int(panel["region_id"].nunique()), "months": int(panel["ym"].nunique()),
        "rows": int(len(panel)), "events": int(panel["events"].sum()),
        "validation_years": VAL_YEARS, "validation": val,
        "chosen": chosen, "chosen_config": best_cfg[chosen][1], "chosen_features": sp[chosen][1],
        "test_period": list(TEST), "test": test, "test_active_regions": test_active,
        "active_rule": ">= 12 events in 2010-2015",
        "nb_dispersion_alpha": round(alpha, 4), "interval": "80% (negative binomial 10th-90th percentile)",
        "test_interval_coverage": round(coverage, 3),
        "test_interval_coverage_active": None if coverage_active is None else round(coverage_active, 3),
        "test_permutation_importance": importance,
        "weather_bounds": bounds,
        "seconds": round(time.time() - t0, 1),
    }
    deploy = {
        "model": model, "kind": sp[chosen][0], "name": chosen, "features": sp[chosen][1],
        "alpha": alpha, "stats": full.stats, "backtest": backtest, "bounds": bounds,
    }
    return report, deploy


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    panel_all, climate, regions = load()
    norm = rf.normals(climate)
    # 1.1: weather anomalies clipped to the central 99% of the training range
    pkg = {"version": "regional-forecast-1.1",
           "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "months": sorted(panel_all["ym"].unique()), "datasets": {}}
    metrics_out = {"version": pkg["version"], "trained_at": pkg["trained_at"], "datasets": {}}
    for dataset in ("global", "ner"):
        reg = {r["id"]: r for r in regions[dataset]}
        panel = panel_all[panel_all["region_id"].isin(reg)].copy()
        meta = {rid: {"lat": r["lat"], "lon": r["lon"]} for rid, r in reg.items()}
        report, deploy = train_dataset(dataset, panel, norm, meta)
        hist = {}
        for rid, g in panel.groupby("region_id"):
            g = g.sort_values("ym")
            hist[rid] = {k: g[k].to_numpy() for k in ("events", "fatal_events", "precip", "wet_root")}
        pkg["datasets"][dataset] = {**deploy, "regions": reg,
                                    "normals": {rid: norm[rid] for rid in reg}, "history": hist, "report": report}
        metrics_out["datasets"][dataset] = report

        print(f"\n=== {dataset}: {report['regions']} regions x {report['months']} months, {report['events']} events "
              f"({report['seconds']}s)")
        for label, v in sorted(report["validation"].items(), key=lambda kv: kv[1]["mean_poisson_deviance"]):
            print(f"  val  {label:40s} dev {v['mean_poisson_deviance']:.4f}  mae {v['mae']:.4f}")
        print(f"  chosen: {report['chosen']} {report['chosen_config'] or ''} | NB alpha {report['nb_dispersion_alpha']}")
        for name, v in report["test"].items():
            print(f"  TEST {name:16s} dev {v['mean_poisson_deviance']:.4f} skill {v['deviance_skill_vs_climatology']:+.3f} "
                  f"mae {v['mae']:.4f} corr {v['within_region_corr']} (n={v['regions_for_corr']}) "
                  f"total {v['predicted_total']}/{v['observed_total']}")
        print(f"  active-region test: " + "; ".join(f"{n} dev {v['mean_poisson_deviance']:.3f} corr {v['within_region_corr']}"
                                                   for n, v in report["test_active_regions"].items()))
        print(f"  80% interval coverage on test: all {report['test_interval_coverage']}, "
              f"active regions {report['test_interval_coverage_active']}")
        print(f"  importance: {report['test_permutation_importance']}")

    OUT_PKG.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pkg, OUT_PKG, compress=3)
    OUT_METRICS.write_text(json.dumps(metrics_out, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)),
                           encoding="utf-8")
    print(f"\nwrote {OUT_PKG} ({OUT_PKG.stat().st_size / 1e6:.2f} MB) and {OUT_METRICS.name}")


if __name__ == "__main__":
    main()
