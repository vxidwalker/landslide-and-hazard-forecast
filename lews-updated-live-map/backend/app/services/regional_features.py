"""
Features for the regional monthly landslide-count models, shared by the
trainer (scripts/14) and the live service (services/regional_forecast.py) so
both compute them identically.

Per region r and month t (calendar month m):
  log_level    log mean monthly count of r in the fit window (reporting level)
  log_season   log(12 x share of r's events falling in month m), shrunk toward
               the share implied by r's normal rainfall (KAPPA pseudo-events)
  log_pn       log(1 + normal precipitation of month m), mm/day (2001-2020)
  month_sin/cos
  p_anom       log((P_t + 0.2) / (Pn_m + 0.2))        this month's rain vs normal
  p_anom_prev  the same for month t-1                  antecedent rain
  w_anom       root-zone wetness_t - normal wetness_m  soil water vs normal
  lat, lon     region centroid (global model only)
Seasonal-only models leave out p_anom, p_anom_prev and w_anom, which are the
inputs live weather changes.
"""
from typing import Dict, Optional

import numpy as np
import pandas as pd

KAPPA = 12.0
UNIFORM_SHARE = 0.1
EPS_P = 0.2
SEASONAL = ["log_level", "log_season", "log_pn", "month_sin", "month_cos"]
WEATHER = ["p_anom", "p_anom_prev", "w_anom"]
GEO = ["lat", "lon"]


def normals(climate: pd.DataFrame, years=(2001, 2020)) -> Dict[str, Dict[str, np.ndarray]]:
    """region -> {'pn': 12 normals of precip (mm/day), 'wn': 12 normals of wetness}."""
    c = climate.copy()
    c["year"] = c["ym"].str[:4].astype(int)
    c["month"] = c["ym"].str[5:7].astype(int)
    c = c[c["year"].between(*years)]
    g = c.groupby(["region_id", "month"])[["precip", "wet_root"]].mean()
    out = {}
    for rid, sub in g.groupby(level=0):
        sub = sub.droplevel(0).reindex(range(1, 13))
        out[rid] = {"pn": sub["precip"].to_numpy(float), "wn": sub["wet_root"].to_numpy(float)}
    return out


def fit_region_stats(panel_fit: pd.DataFrame, norm: Dict, regions) -> Dict[str, Dict]:
    """
    Reporting level and shrunk seasonal index of each region from the fit
    window only (leakage-safe). `panel_fit` has region_id, ym, events.
    """
    p = panel_fit.copy()
    p["month"] = p["ym"].str[5:7].astype(int)
    n_months = p.groupby("region_id")["ym"].nunique()
    months_present = p.groupby(["region_id", "month"])["ym"].nunique()
    tot = p.groupby("region_id")["events"].sum()
    by_m = p.groupby(["region_id", "month"])["events"].sum()
    out = {}
    for rid in regions:
        nm = int(n_months.get(rid, p["ym"].nunique()))
        n_r = float(tot.get(rid, 0.0))
        pn = np.nan_to_num(norm[rid]["pn"], nan=0.0)
        rain = pn / pn.sum() if pn.sum() > 0 else np.full(12, 1 / 12)
        # Mostly rain-shaped, plus a uniform floor: months with no normal rain
        # still see landslides (earthquakes, snowmelt, construction).
        q = (1 - UNIFORM_SHARE) * rain + UNIFORM_SHARE / 12
        n_rm = np.array([float(by_m.get((rid, m), 0.0)) for m in range(1, 13)])
        share = (n_rm + KAPPA * q) / (n_r + KAPPA)
        yrs = np.array([max(1, int(months_present.get((rid, m), nm // 12 or 1))) for m in range(1, 13)])
        out[rid] = {
            "log_level": float(np.log((n_r + 0.5) / max(nm, 1))),
            "log_season": np.log(12 * share),
            "clim": n_rm / yrs,                       # raw calendar-month mean (baseline)
            "level": (n_r + 0.5) / max(nm, 1),
        }
    return out


def weather_bounds(X: pd.DataFrame, q=(0.005, 0.995)) -> Dict[str, list]:
    """The central 99% of each weather anomaly seen in the panel: live values are clipped to it."""
    return {f: [float(X[f].quantile(q[0])), float(X[f].quantile(q[1]))] for f in WEATHER}


def clip(X: pd.DataFrame, bounds: Optional[Dict[str, list]]) -> pd.DataFrame:
    if not bounds:
        return X
    X = X.copy()
    for f, (lo, hi) in bounds.items():
        if f in X:
            X[f] = X[f].clip(lo, hi)
    return X


def build(rows: pd.DataFrame, norm: Dict, stats: Dict, meta: Dict,
          bounds: Optional[Dict[str, list]] = None) -> pd.DataFrame:
    """
    rows: region_id, month (1-12), precip, precip_prev, wet_root (NaN allowed:
    weather features then fall back to normal = anomaly 0).
    meta: region_id -> {'lat', 'lon'}. bounds: clip the weather anomalies to
    the range seen in training (the GLM is log-linear in them and would
    otherwise extrapolate, e.g. a wet month in a near-rainless desert month).
    """
    rid = rows["region_id"].to_numpy()
    m = rows["month"].to_numpy(int)
    mi = m - 1
    mprev = (m - 2) % 12
    pn = np.array([norm[r]["pn"][i] for r, i in zip(rid, mi)])
    pn_prev = np.array([norm[r]["pn"][i] for r, i in zip(rid, mprev)])
    wn = np.array([norm[r]["wn"][i] for r, i in zip(rid, mi)])
    P = rows["precip"].to_numpy(float)
    Pp = rows["precip_prev"].to_numpy(float)
    W = rows["wet_root"].to_numpy(float)
    X = pd.DataFrame({
        "log_level": [stats[r]["log_level"] for r in rid],
        "log_season": [stats[r]["log_season"][i] for r, i in zip(rid, mi)],
        "log_pn": np.log1p(pn),
        "month_sin": np.sin(2 * np.pi * m / 12),
        "month_cos": np.cos(2 * np.pi * m / 12),
        "p_anom": np.nan_to_num(np.log((P + EPS_P) / (pn + EPS_P)), nan=0.0),
        "p_anom_prev": np.nan_to_num(np.log((Pp + EPS_P) / (pn_prev + EPS_P)), nan=0.0),
        "w_anom": np.nan_to_num(W - wn, nan=0.0),
        "lat": [meta[r]["lat"] for r in rid],
        "lon": [meta[r]["lon"] for r in rid],
    }, index=rows.index)
    return clip(X, bounds)
