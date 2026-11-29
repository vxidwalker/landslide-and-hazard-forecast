"""
Catalog fatality-risk model: the second Risk Map tab.

Separate from the ensemble. An XGBoost classifier trained on the NASA Global
Landslide Catalog (scripts/10 -> 11 -> 12) that answers: IF a landslide is
reported here, in this month, with this trigger / setting (/ size), how
likely is it to be fatal (>= 1 death)? It is not the probability that a
landslide occurs.

Serves:
  status()  model card: target, splits, test metrics, tiers, scenario options
  grid()    every 0.5 degree cell with >= 1 reported 2010-2017 event, scored
            for one scenario (the map layer)
  point()   one location: probability, tier, TreeSHAP drivers, local support
            and the regional event history / seasonal curve
"""
import logging
import math
import threading
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.neighbors import BallTree

from ..core.config import config

logger = logging.getLogger(__name__)

PKG_PATH = Path(config.MODEL_DIR) / "glc_fatality.pkg"
EARTH_KM = 6371.0088
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
GROUP_LABELS = {"latitude": "Latitude", "longitude": "Longitude", "month": "Month", "population": "Population",
                "setting": "Setting", "trigger": "Trigger", "size": "Size"}
CAT_PARAM = {"landslide_setting": "setting", "landslide_trigger": "trigger", "landslide_size": "size"}
FAR_KM = 100.0  # beyond this from any reported event the score is extrapolation
MIN_SHARE_EVENTS = 3  # monthly fatal share needs at least this many events with a known count


class ModelUnavailable(RuntimeError):
    pass


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _fmt_pop(v: float) -> str:
    if v >= 1e6:
        return f"{v / 1e6:.1f} M"
    if v >= 1e3:
        return f"{v / 1e3:.0f} k"
    return f"{v:.0f}"


class GlcFatalityModel:
    def __init__(self, path: Path = PKG_PATH):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._pkg = None
        self._mtime = None

    # ------------------------------------------------------------------ loading
    def _load(self):
        if not self.path.exists():
            raise ModelUnavailable(
                f"{self.path.name} not found - run scripts/10_clean_glc.py, 11_impute_glc_geo.py "
                "and 12_train_glc_model.py")
        mtime = self.path.stat().st_mtime
        if self._pkg is not None and mtime == self._mtime:
            return self._pkg
        pkg = joblib.load(self.path)
        for t in pkg["tracks"].values():
            booster = xgb.Booster()
            booster.load_model(bytearray(t["booster"]))
            t["_booster"] = booster
        c = pkg["cells"]
        deg = c["deg"]
        c["lat"] = (c["ci"] + 0.5) * deg
        c["lon"] = (c["cj"] + 0.5) * deg
        c["index"] = {(int(i), int(j)): k for k, (i, j) in enumerate(zip(c["ci"], c["cj"]))}
        ev = pkg["events"]
        pkg["_event_tree"] = BallTree(np.radians(np.column_stack([ev["lat"], ev["lon"]])), metric="haversine")
        ref = pkg["population_ref"]
        pkg["_pop_tree"] = BallTree(np.radians(np.column_stack([ref["lat"], ref["lon"]])), metric="haversine")
        self._pkg, self._mtime = pkg, mtime
        logger.info("catalog fatality model loaded: %s (%d cells)", pkg["version"], len(c["n"]))
        return pkg

    def pkg(self):
        with self._lock:
            return self._load()

    # ------------------------------------------------------------------ scoring
    def _track(self, pkg, track: str) -> dict:
        if track not in pkg["tracks"]:
            raise ValueError(f"track must be one of {sorted(pkg['tracks'])}")
        return pkg["tracks"][track]

    def _check_levels(self, t: dict, scenario: dict):
        for col in t["levels"]:
            name = CAT_PARAM[col]
            value = scenario.get(name)
            if value not in t["levels"][col]:
                raise ValueError(f"{name} must be one of {t['levels'][col]}")

    def _features(self, pkg, t, lat, lon, population, scenario) -> pd.DataFrame:
        n = len(lat)
        m = float(scenario["month"])
        X = pd.DataFrame({
            "latitude": np.asarray(lat, float), "longitude": np.asarray(lon, float),
            "month_sin": np.full(n, math.sin(2 * math.pi * m / 12)),
            "month_cos": np.full(n, math.cos(2 * math.pi * m / 12)),
            "log_population": np.log10(np.asarray(population, float)),
        })
        for col, levels in t["levels"].items():
            X[col] = pd.Categorical([scenario[CAT_PARAM[col]]] * n, categories=levels)
        return X[t["features"]]

    def _predict(self, t, X, contribs=False):
        dm = xgb.DMatrix(X, enable_categorical=True)
        with self._lock:  # Booster.predict is not documented as thread-safe
            margin = t["_booster"].predict(dm, output_margin=True)
            raw = t["_booster"].predict(dm, pred_contribs=True) if contribs else None
        a, b = t["platt"] if t.get("platt") else (1.0, 0.0)
        p = _sigmoid(a * margin + b)
        return p, raw, (a, b)

    @staticmethod
    def _tier(p: float, cut: dict) -> str:
        return "HIGH" if p >= cut["high"] else "ELEVATED" if p >= cut["elevated"] else "LOW"

    # ------------------------------------------------------------------ API
    def status(self) -> dict:
        pkg = self.pkg()
        tracks = {}
        for name, t in pkg["tracks"].items():
            tracks[name] = {
                "label": t["label"], "features": t["features"],
                "options": {CAT_PARAM[c]: [{"value": v, "n": t["level_counts"][c].get(v, 0)} for v in levels]
                            for c, levels in t["levels"].items()},
                "selected": t["selected"], "threshold": t["threshold"],
                "validation": t["validation"], "test": t["test"], "test_by_year": t["test_by_year"],
                "test_by_population_source": t["test_by_population_source"], "test_tiers": t["test_tiers"],
                "calibration_test": t["calibration_test"], "global_importance_test": t["global_importance_test"],
                "rows": t["rows"],
            }
        return {
            "available": True, "version": pkg["version"], "trained_at": pkg["trained_at"],
            "target": pkg["target"], "years": pkg["years"], "splits": pkg["splits"], "source": pkg["source"],
            "cell_deg": pkg["cells"]["deg"], "cells": int(len(pkg["cells"]["n"])),
            "events": int(len(pkg["events"]["lat"])), "tracks": tracks,
            "not_used_as_features": ["year", "source_name", "location_accuracy", "country"],
            "caveats": [
                "Predicts whether a REPORTED landslide is fatal - not whether a landslide will happen.",
                "The catalog is a news/agency reporting record: coverage and fatal shares follow reporting effort.",
                "A 'unknown' setting or trigger is partly a reporting artefact (agencies record them, news rarely does).",
                "Population is the event's administrative division; 2016-2017 values were recovered by "
                "nearest-neighbour join (scripts/11).",
            ],
        }

    def grid(self, track: str, scenario: dict) -> dict:
        pkg = self.pkg()
        t = self._track(pkg, track)
        self._check_levels(t, scenario)
        c = pkg["cells"]
        X = self._features(pkg, t, c["lat"], c["lon"], c["population"], scenario)
        p, _, _ = self._predict(t, X)
        cut = t["threshold"]
        rows = [[round(float(lo), 3), round(float(la), 3), round(float(pp), 4), int(n), int(nf), int(nk)]
                for lo, la, pp, n, nf, nk in zip(c["lon"], c["lat"], p, c["n"], c["n_fatal"], c["n_known"])]
        tiers = {k: int(v) for k, v in pd.Series([self._tier(x, cut) for x in p]).value_counts().items()}
        return {
            "track": track, "scenario": scenario, "cell_deg": c["deg"],
            "columns": ["lon", "lat", "p", "events", "fatal_events", "known_fatality_events"],
            "cells": rows, "threshold": cut, "tier_counts": tiers,
            "p_range": [round(float(p.min()), 4), round(float(p.max()), 4)],
        }

    def point(self, lat: float, lon: float, track: str, scenario: dict, radius_km: float = 150.0) -> dict:
        pkg = self.pkg()
        t = self._track(pkg, track)
        self._check_levels(t, scenario)
        c = pkg["cells"]
        deg = c["deg"]
        key = (int(math.floor(lat / deg)), int(math.floor(lon / deg)))
        k = c["index"].get(key)
        ev = pkg["events"]
        d_ev, _ = pkg["_event_tree"].query(np.radians([[lat, lon]]), k=1)
        nearest_km = float(d_ev[0, 0] * EARTH_KM)

        if k is not None:
            f_lat, f_lon, pop = float(c["lat"][k]), float(c["lon"][k]), float(c["population"][k])
            support = {"scored_at": "cell", "cell": {
                "lat_min": key[0] * deg, "lon_min": key[1] * deg, "deg": deg,
                "events": int(c["n"][k]), "fatal_events": int(c["n_fatal"][k]),
                "known_fatality_events": int(c["n_known"][k]), "country": c["country"][k]},
                "population_source": "median of the cell's reported events"}
        else:
            ref = pkg["population_ref"]
            _, idx = pkg["_pop_tree"].query(np.radians([[lat, lon]]), k=1)
            f_lat, f_lon, pop = lat, lon, float(ref["population"][idx[0, 0]])
            support = {"scored_at": "point", "cell": None,
                       "population_source": "nearest 2010-2015 catalog event with a recorded population"}
        support["nearest_event_km"] = round(nearest_km, 1)
        support["extrapolation"] = nearest_km > FAR_KM

        X = self._features(pkg, t, [f_lat], [f_lon], [pop], scenario)
        p, raw, (a, b) = self._predict(t, X, contribs=True)
        prob = float(p[0])
        cols = list(X.columns)
        groups = {}
        for j, col in enumerate(cols):
            g = pkg["feature_groups"][col]
            groups[g] = groups.get(g, 0.0) + float(raw[0, j]) * a
        base_logit = float(raw[0, -1]) * a + b
        value_text = {
            "latitude": f"{f_lat:.2f}°", "longitude": f"{f_lon:.2f}°",
            "month": MONTHS[int(scenario["month"]) - 1], "population": f"{_fmt_pop(pop)} (admin division)",
            "setting": scenario.get("setting"), "trigger": scenario.get("trigger"), "size": scenario.get("size"),
        }
        drivers = sorted(({"feature": g, "label": GROUP_LABELS[g], "value": value_text[g],
                           "contribution": round(v, 4)} for g, v in groups.items()),
                         key=lambda d: -abs(d["contribution"]))
        cut = t["threshold"]
        # Far from every reported event the model has nothing local to go on:
        # no tier, so a Sahara click can't read as a confident HIGH.
        tier = None if support["extrapolation"] else self._tier(prob, cut)
        return {
            "track": track, "scenario": scenario,
            "location": {"lat": lat, "lon": lon, "scored_lat": f_lat, "scored_lon": f_lon, "population": pop},
            "probability": round(prob, 4), "tier": tier, "tier_if_supported": self._tier(prob, cut),
            "threshold": cut,
            "drivers": drivers,
            "baseline_probability": round(float(_sigmoid(base_logit)), 4),
            "logit": {"base": round(base_logit, 4), "total": round(float(_logit(prob)), 4)},
            "support": support,
            "region": self._region(pkg, lat, lon, radius_km),
        }

    @staticmethod
    def _region(pkg, lat, lon, radius_km) -> dict:
        ev = pkg["events"]
        idx = pkg["_event_tree"].query_radius(np.radians([[lat, lon]]), r=radius_km / EARTH_KM)[0]
        y0, y1 = pkg["years"]
        years = list(range(y0, y1 + 1))
        n_years = len(years)
        year, month, fatal = ev["year"][idx], ev["month"][idx], ev["fatal"][idx]
        deaths = ev["deaths"][idx]
        monthly = []
        for y in years:
            for m in range(1, 13):
                sel = (year == y) & (month == m)
                monthly.append({"period": f"{y}-{m:02d}", "events": int(sel.sum()),
                                "fatal_events": int((fatal[sel] == 1).sum())})
        seasonal = []
        for m in range(1, 13):
            sel = month == m
            known = sel & (fatal >= 0)
            seasonal.append({
                "month": m, "label": MONTHS[m - 1], "events": int(sel.sum()),
                "expected_per_year": round(float(sel.sum()) / n_years, 2),
                "fatal_events": int((fatal[sel] == 1).sum()),
                # a share of 1-2 events is noise (one fatal January event = "100%")
                "fatal_share": (round(float((fatal[known] == 1).mean()), 3)
                                if known.sum() >= MIN_SHARE_EVENTS else None),
            })
        known = fatal >= 0
        return {
            "radius_km": radius_km, "years": [y0, y1], "events": int(len(idx)),
            "fatal_events": int((fatal == 1).sum()), "known_fatality_events": int(known.sum()),
            "deaths": int(np.nansum(deaths)), "monthly": monthly, "seasonal": seasonal,
            "seasonal_note": f"expected_per_year = reported events in that calendar month / {n_years} years "
                             f"({y0}-{y1}): a seasonal baseline, not a weather forecast",
        }


glc_model = GlcFatalityModel()
