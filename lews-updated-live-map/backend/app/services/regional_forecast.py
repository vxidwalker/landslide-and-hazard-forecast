"""
Live regional landslide time series + seasonal forecast, for both datasets:
  global  2 x 2 degree regions of the NASA Global Landslide Catalog
  ner     north-eastern India states (+ Darjeeling/Kalimpong hills)

Model (scripts/13 -> 14): reported landslides per region-month ~ Poisson GLM
on reporting level, seasonal index, normal rain, month, and the weather
anomalies of the month: rain vs normal, last month's rain vs normal, root-zone
soil wetness vs normal. 80% bands: negative binomial.

Live inputs, assembled per day for last month, this month and next month:
  1. NASA POWER daily (satellite-assimilated MERRA-2), up to its latest day (~3-day lag)
  2. Open-Meteo for the days POWER has not published yet, and its forecast
  3. OpenWeather 5-day forecast (single-region requests) for the days it covers
  4. the region's normal daily rain for anything beyond the forecast
Months after next are forecast at normal weather: a seasonal outlook, not a
weather forecast. Counts are in the catalogue's 2010-2017 reporting units.
"""
import calendar
import json
import logging
import math
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy import stats as sps

from ..core.config import config
from . import climate_data as cd
from . import regional_features as rf
from .regions import region_index

logger = logging.getLogger(__name__)

PKG_PATH = Path(config.MODEL_DIR) / "regional_forecast.pkg"
LIVE_TTL_S = {"global": 12 * 3600, "ner": 3 * 3600}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
TILE = 10
REGION_DEG = 2.0
OM_PAST_DAYS = 7
OM_FORECAST_DAYS = 16
OM_CHUNK = 20
OM_PAUSE_S = 6.0          # spread batch Open-Meteo calls: the district scan shares the quota
TILE_WORKERS = 4
HAZARD_FACTOR = 1.5       # a month >= 1.5 x the region's average month is a hazard-window month


class RegionalUnavailable(RuntimeError):
    pass


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def _month_start(d: date) -> date:
    return d.replace(day=1)


def _add_months(d: date, k: int) -> date:
    y, m = divmod(d.month - 1 + k, 12)
    return date(d.year + y, m + 1, 1)


def _days_in(d: date) -> int:
    return calendar.monthrange(d.year, d.month)[1]


def nb_interval(mu, alpha, q=(0.1, 0.9)):
    mu = np.asarray(mu, float)
    if alpha <= 1e-6:
        return sps.poisson.ppf(q[0], mu), sps.poisson.ppf(q[1], mu)
    n = 1.0 / alpha
    p = n / (n + mu)
    return sps.nbinom.ppf(q[0], n, p), sps.nbinom.ppf(q[1], n, p)


class RegionalForecast:
    def __init__(self, path: Path = PKG_PATH):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._pkg = None
        self._mtime = None
        self._live: Dict[str, Dict] = {}
        self._live_lock = threading.Lock()
        self._refreshing: Dict[str, bool] = {}

    # ------------------------------------------------------------------ package
    def pkg(self):
        with self._lock:
            if not self.path.exists():
                raise RegionalUnavailable(
                    f"{self.path.name} not found - run scripts/13_build_regional_panels.py and "
                    "14_train_regional_forecast.py")
            mtime = self.path.stat().st_mtime
            if self._pkg is None or mtime != self._mtime:
                self._pkg = joblib.load(self.path)
                self._mtime = mtime
                logger.info("regional forecast model loaded: %s", self._pkg["version"])
            return self._pkg

    def _ds(self, dataset: str) -> Dict:
        pkg = self.pkg()
        if dataset not in pkg["datasets"]:
            raise ValueError(f"dataset must be one of {sorted(pkg['datasets'])}")
        return pkg["datasets"][dataset]

    # ------------------------------------------------------------------ lookup
    def region_at(self, dataset: str, lat: float, lon: float) -> Tuple[Optional[str], str]:
        ds = self._ds(dataset)
        if dataset == "global":
            rid = f"g_{int(math.floor(lat / REGION_DEG))}_{int(math.floor(lon / REGION_DEG))}"
            if rid in ds["regions"]:
                return rid, "2-degree region"
            return None, "no reported landslide in this 2-degree region (2010-2017), so it has no series to model"
        loc = region_index().locate(lat, lon)
        if not loc.get("state"):
            return None, "outside the north-eastern India region"
        rid = "ner_" + _slug(loc["state"])
        if rid not in ds["regions"]:
            return None, f"no dated landslide in {loc['state']} (2010-2017)"
        return rid, "state"

    # ------------------------------------------------------------------ weather
    @staticmethod
    def _power_cells_daily(region: Dict, tiles: Dict) -> Dict[str, Tuple[Optional[float], Optional[float]]]:
        """Event-weighted daily precip / wetness of the region's POWER cells."""
        acc: Dict[str, List[float]] = {}
        for clat, clon, w in region["cells"]:
            tile = tiles.get((int(math.floor(clat / TILE) * TILE), int(math.floor(clon / TILE) * TILE)))
            if not tile:
                continue
            cell = min(tile, key=lambda c: (c["lat"] - clat) ** 2 + (c["lon"] - clon) ** 2)
            for day, v in cell["days"].items():
                a = acc.setdefault(day, [0.0, 0.0, 0.0, 0.0])
                if v.get("precip") is not None:
                    a[0] += v["precip"] * w
                    a[1] += w
                if v.get("wet_root") is not None:
                    a[2] += v["wet_root"] * w
                    a[3] += w
        return {d: (a[0] / a[1] if a[1] else None, a[2] / a[3] if a[3] else None) for d, a in acc.items()}

    @staticmethod
    def _assemble(normals: Dict, power: Dict, om: Dict, ow: Optional[Dict], today: date) -> Dict:
        """Daily rain for last/this/next month with each day's source, and the month inputs."""
        m0 = _month_start(today)
        prev0, next0 = _add_months(m0, -1), _add_months(m0, 1)
        end = _add_months(m0, 2) - timedelta(days=1)
        pn = normals["pn"]
        ow_days = (ow or {}).get("days", {})
        days = []
        for d in cd.iter_days(prev0, end):
            iso, key = d.isoformat(), d.strftime("%Y%m%d")
            pw = power.get(key, (None, None))
            if d < today and pw[0] is not None:
                val, src = pw[0], "NASA POWER"
            elif d < today and om.get(iso) is not None:
                val, src = om[iso], "Open-Meteo recent"
            elif d > today and iso in ow_days:
                val, src = ow_days[iso], "OpenWeather forecast"
            elif d >= today and om.get(iso) is not None:
                val, src = om[iso], "Open-Meteo forecast"
            else:
                val, src = float(pn[d.month - 1]), "normal"
            days.append({"date": iso, "precip": round(float(val), 2), "source": src,
                         "wet_root": pw[1], "normal": round(float(pn[d.month - 1]), 2)})

        def month_of(start):
            sel = [x for x in days if x["date"][:7] == start.isoformat()[:7]]
            src = {}
            for x in sel:
                src[x["source"]] = src.get(x["source"], 0) + 1
            return float(np.mean([x["precip"] for x in sel])), src

        p_prev, src_prev = month_of(prev0)
        p_cur, src_cur = month_of(m0)
        p_next, src_next = month_of(next0)
        wet_cur = [x["wet_root"] for x in days if x["date"][:7] == m0.isoformat()[:7] and x["wet_root"] is not None]
        if not wet_cur:  # first days of a month: the latest week POWER has
            wet_cur = [x["wet_root"] for x in days if x["wet_root"] is not None][-7:]
        last_power = max((x["date"] for x in days if x["source"] == "NASA POWER"), default=None)
        return {"days": days, "p_prev": p_prev, "p_cur": p_cur, "p_next": p_next,
                "w_cur": float(np.mean(wet_cur)) if wet_cur else None,
                "sources": {"previous_month": src_prev, "this_month": src_cur, "next_month": src_next},
                "power_latest_day": last_power, "month_start": m0.isoformat()}

    def _fetch_live(self, dataset: str, rids: List[str], today: date, with_openweather: bool,
                    progress=None) -> Dict[str, Dict]:
        ds = self._ds(dataset)
        regions = {r: ds["regions"][r] for r in rids}
        prev0 = _add_months(_month_start(today), -1)
        tiles_needed = sorted({tuple(t) for r in regions.values() for t in r["tiles"]})
        tiles: Dict = {}
        failed = []

        def get_tile(t):
            return t, cd.power_daily_tile(t[0], t[1], prev0, today, size=TILE)

        with ThreadPoolExecutor(max_workers=TILE_WORKERS) as pool:
            futs = [pool.submit(get_tile, t) for t in tiles_needed]
            for k, fut in enumerate(as_completed(futs), 1):
                try:
                    t, cells = fut.result()
                    tiles[t] = cells
                except Exception as e:  # noqa: BLE001
                    failed.append(str(e)[:120])
                if progress:
                    progress(k, len(tiles_needed), "NASA POWER tiles")
        pts = [(regions[r]["lat"], regions[r]["lon"]) for r in rids]
        om_series: List[Dict] = [{} for _ in rids]
        try:
            for s in range(0, len(pts), OM_CHUNK):
                part = cd.open_meteo_daily(pts[s:s + OM_CHUNK], OM_PAST_DAYS, OM_FORECAST_DAYS, chunk=OM_CHUNK)
                om_series[s:s + OM_CHUNK] = part
                if progress:
                    progress(min(s + OM_CHUNK, len(pts)), len(pts), "Open-Meteo recent + forecast")
                if len(pts) > OM_CHUNK and s + OM_CHUNK < len(pts):
                    time.sleep(OM_PAUSE_S)
        except Exception as e:  # noqa: BLE001
            failed.append(f"Open-Meteo: {str(e)[:120]}")
        out = {}
        for i, r in enumerate(rids):
            ow = cd.openweather_5day(regions[r]["lat"], regions[r]["lon"]) if with_openweather else None
            power = self._power_cells_daily(regions[r], tiles)
            out[r] = self._assemble(ds["normals"][r], power, om_series[i], ow, today)
            out[r]["openweather_current"] = (ow or {}).get("current")
        return {"inputs": out, "failed": failed, "tiles": len(tiles_needed)}

    # ------------------------------------------------------------------ model
    def _predict(self, dataset: str, rows: pd.DataFrame) -> np.ndarray:
        ds = self._ds(dataset)
        meta = {rid: {"lat": r["lat"], "lon": r["lon"]} for rid, r in ds["regions"].items()}
        if ds["kind"] == "base":
            st = ds["stats"]
            return np.array([st[r]["level"] * np.exp(st[r]["log_season"][m - 1])
                             for r, m in zip(rows["region_id"], rows["month"])])
        X = rf.build(rows, ds["normals"], ds["stats"], meta, ds.get("bounds"))
        # No floor: for the log-link GLM, expected / expected-at-normal-weather
        # is exactly the weather multiplier, and a floor would distort it in
        # quiet months.
        return np.maximum(ds["model"].predict(X[ds["features"]]), 1e-9)

    def _clamped(self, dataset: str, rid: str, live: Dict, today: date) -> List[Dict]:
        """This month's weather anomalies that lie outside the training range (and were clipped)."""
        ds = self._ds(dataset)
        bounds = ds.get("bounds") or {}
        nm = ds["normals"][rid]
        m = today.month
        row = pd.DataFrame([{"region_id": rid, "month": m, "precip": live["p_cur"], "precip_prev": live["p_prev"],
                             "wet_root": nm["wn"][m - 1] if live["w_cur"] is None else live["w_cur"]}])
        meta = {r: {"lat": v["lat"], "lon": v["lon"]} for r, v in ds["regions"].items()}
        raw = rf.build(row, ds["normals"], ds["stats"], meta).iloc[0]
        labels = {"p_anom": "rain this month vs normal", "p_anom_prev": "rain last month vs normal",
                  "w_anom": "soil wetness vs normal"}
        out = []
        for f, (lo, hi) in bounds.items():
            v = float(raw[f])
            if v < lo or v > hi:
                out.append({"feature": f, "label": labels.get(f, f), "value": round(v, 3),
                            "used": round(lo if v < lo else hi, 3), "training_range": [round(lo, 3), round(hi, 3)]})
        return out

    def _outlook(self, dataset: str, rid: str, live: Dict, today: date) -> Dict:
        ds = self._ds(dataset)
        nm = ds["normals"][rid]
        m0 = _month_start(today)
        rows, rows_norm, labels = [], [], []
        for k in range(12):
            mk = _add_months(m0, k)
            m = mk.month
            pn, pn_prev, wn = nm["pn"][m - 1], nm["pn"][(m - 2) % 12], nm["wn"][m - 1]
            if k == 0:
                p, pp, w = live["p_cur"], live["p_prev"], live["w_cur"]
            elif k == 1:
                p, pp, w = live["p_next"], live["p_cur"], wn
            else:
                p, pp, w = pn, pn_prev, wn
            rows.append({"region_id": rid, "month": m, "precip": p, "precip_prev": pp,
                         "wet_root": wn if w is None else w})
            rows_norm.append({"region_id": rid, "month": m, "precip": pn, "precip_prev": pn_prev, "wet_root": wn})
            labels.append(mk)
        mu = self._predict(dataset, pd.DataFrame(rows))
        mu_n = self._predict(dataset, pd.DataFrame(rows_norm))
        lo, hi = nb_interval(mu, ds["alpha"])
        avg = float(mu_n.mean())
        window = [MONTHS[d.month - 1] for d, v in zip(labels, mu_n) if v >= HAZARD_FACTOR * avg]
        share = float(sum(v for v in mu_n if v >= HAZARD_FACTOR * avg) / mu_n.sum()) if mu_n.sum() else 0.0
        months = []
        for k, (d, a, b, lo_, hi_) in enumerate(zip(labels, mu, mu_n, lo, hi)):
            months.append({"month": d.isoformat()[:7], "label": f"{MONTHS[d.month - 1]} {d.year}",
                           "expected": round(float(a), 3), "lo80": int(lo_), "hi80": int(hi_),
                           "expected_normal_weather": round(float(b), 3),
                           "weather": "live" if k == 0 else ("forecast + normal" if k == 1 else "normal"),
                           "hazard_window": bool(b >= HAZARD_FACTOR * avg)})
        now = months[0]
        return {"months": months, "average_month": round(avg, 3),
                "hazard_window": window, "hazard_window_share": round(share, 3),
                "now": {**now, "ratio_vs_normal": round(now["expected"] / max(now["expected_normal_weather"], 1e-6), 3)}}

    # ------------------------------------------------------------------ API
    def point(self, dataset: str, lat: float, lon: float) -> Dict:
        ds = self._ds(dataset)
        rid, why = self.region_at(dataset, lat, lon)
        if rid is None:
            return {"dataset": dataset, "available": False, "reason": why}
        reg = ds["regions"][rid]
        today = cd.utc_today()
        fetched = self._fetch_live(dataset, [rid], today, with_openweather=True)
        live = fetched["inputs"][rid]
        nm = ds["normals"][rid]
        m_cur = today.month
        outlook = self._outlook(dataset, rid, live, today)
        pkg = self.pkg()
        hist = ds["history"][rid]
        bt = ds["backtest"]
        report = ds["report"]
        return {
            "dataset": dataset, "available": True,
            "region": {"id": rid, "name": reg["name"], "kind": why, "country": reg.get("country"),
                       "centroid": [reg["lat"], reg["lon"]], "events_2010_2017": reg["events"],
                       "fatal_events": reg["fatal_events"], "power_cells": len(reg["cells"]),
                       "bounds": self._bounds(dataset, rid)},
            "live": {
                "as_of": today.isoformat(), "power_latest_day": live["power_latest_day"],
                "rain_this_month_mm_day": round(live["p_cur"], 2),
                "rain_normal_this_month_mm_day": round(float(nm["pn"][m_cur - 1]), 2),
                "rain_last_month_mm_day": round(live["p_prev"], 2),
                "rain_normal_last_month_mm_day": round(float(nm["pn"][(m_cur - 2) % 12]), 2),
                "soil_wetness": None if live["w_cur"] is None else round(live["w_cur"], 3),
                "soil_wetness_normal": round(float(nm["wn"][m_cur - 1]), 3),
                "sources_by_month": live["sources"],
                "openweather_current": live["openweather_current"],
                "daily": [x for x in live["days"]
                          if (today - timedelta(days=30)).isoformat() <= x["date"]
                          <= (today + timedelta(days=OM_FORECAST_DAYS)).isoformat()],
                "fetch_failures": fetched["failed"],
                "clamped": self._clamped(dataset, rid, live, today),
            },
            "outlook": outlook,
            "history": {"months": pkg["months"], "events": hist["events"].tolist(),
                        "fatal_events": hist["fatal_events"].tolist(),
                        "precip": np.round(hist["precip"], 2).tolist(),
                        "precip_normal": [round(float(nm["pn"][int(m[5:7]) - 1]), 2) for m in pkg["months"]]},
            "backtest": {"months": bt["months"], "expected": bt["mu"][rid].tolist(), "lo80": bt["lo"][rid].tolist(),
                         "hi80": bt["hi"][rid].tolist(), "climatology": bt["clim"][rid].tolist(),
                         "model": report["chosen"]},
            "model": {"name": report["chosen"], "test": report["test"].get(report["chosen"]),
                      "test_climatology": report["test"].get("climatology"),
                      "interval_coverage_active": report.get("test_interval_coverage_active")},
            "notes": [
                "Counts are reported landslides in the catalogue's 2010-2017 reporting units, not all landslides.",
                "This month uses live weather; next month blends the forecast with normals; later months "
                "assume normal weather (seasonal outlook).",
            ],
        }

    def _bounds(self, dataset: str, rid: str) -> Optional[List[float]]:
        if dataset != "global":
            return None
        _, a, b = rid.split("_")
        a, b = int(a), int(b)
        return [b * REGION_DEG, a * REGION_DEG, (b + 1) * REGION_DEG, (a + 1) * REGION_DEG]

    def status(self) -> Dict:
        pkg = self.pkg()
        out = {"available": True, "version": pkg["version"], "trained_at": pkg["trained_at"],
               "months": [pkg["months"][0], pkg["months"][-1]], "datasets": {}}
        for name, ds in pkg["datasets"].items():
            r = ds["report"]
            out["datasets"][name] = {
                "regions": r["regions"], "events": r["events"], "chosen": r["chosen"],
                "features": r["chosen_features"], "test_period": r["test_period"], "test": r["test"],
                "test_active_regions": r["test_active_regions"], "validation_years": r["validation_years"],
                "nb_dispersion_alpha": r["nb_dispersion_alpha"],
                "interval_coverage": r["test_interval_coverage"],
                "interval_coverage_active": r.get("test_interval_coverage_active"),
                "importance": r["test_permutation_importance"],
                "live_map": self._live_summary(name),
            }
        out["sources"] = {
            "history_weather": "NASA POWER monthly PRECTOTCORR + GWETROOT (MERRA-2; precipitation bias-corrected "
                               "with satellite and gauge data), event-weighted over each region's grid cells",
            "live_weather": "NASA POWER daily (latest ~3 days behind) -> Open-Meteo recent days and forecast -> "
                            "OpenWeather 5-day forecast for an opened region -> normals",
        }
        return out

    # ------------------------------------------------------------------ live map
    def _live_summary(self, dataset: str) -> Dict:
        st = self._live.get(dataset) or {}
        return {k: st.get(k) for k in ("status", "generated_at", "progress", "error")}

    def live_map(self, dataset: str, force: bool = False) -> Dict:
        self._ds(dataset)
        with self._live_lock:
            st = self._live.get(dataset)
            if st is None:
                st = self._load_live_file(dataset) or {"status": "empty"}
                self._live[dataset] = st
            stale = (st.get("status") != "ready"
                     or time.time() - st.get("generated_ts", 0) > LIVE_TTL_S[dataset])
            if (force or stale) and not self._refreshing.get(dataset):
                self._refreshing[dataset] = True
                st["status"] = "refreshing" if st.get("status") != "ready" else "ready"
                st["refreshing"] = True
                threading.Thread(target=self._refresh, args=(dataset,), daemon=True,
                                 name=f"regional-live-{dataset}").start()
            return {k: v for k, v in st.items() if k != "generated_ts"}

    def _live_file(self, dataset: str) -> Path:
        return Path(config.PROCESSED_DIR) / f"regional_live_{dataset}.json"

    def _load_live_file(self, dataset: str) -> Optional[Dict]:
        try:
            st = json.loads(self._live_file(dataset).read_text(encoding="utf-8"))
            return st if st.get("version") == self.pkg()["version"] else None
        except Exception:  # noqa: BLE001
            return None

    def _refresh(self, dataset: str):
        t0 = time.time()

        def progress(done, total, stage):
            with self._live_lock:
                self._live[dataset]["progress"] = {"stage": stage, "done": done, "total": total}

        try:
            ds = self._ds(dataset)
            rids = sorted(ds["regions"])
            today = cd.utc_today()
            fetched = self._fetch_live(dataset, rids, today, with_openweather=False, progress=progress)
            rows, rows_n = [], []
            for r in rids:
                live, nm = fetched["inputs"][r], ds["normals"][r]
                m = today.month
                rows.append({"region_id": r, "month": m, "precip": live["p_cur"], "precip_prev": live["p_prev"],
                             "wet_root": nm["wn"][m - 1] if live["w_cur"] is None else live["w_cur"]})
                rows_n.append({"region_id": r, "month": m, "precip": nm["pn"][m - 1],
                               "precip_prev": nm["pn"][(m - 2) % 12], "wet_root": nm["wn"][m - 1]})
            mu = self._predict(dataset, pd.DataFrame(rows))
            mu_n = self._predict(dataset, pd.DataFrame(rows_n))
            out = []
            for r, a, b, row in zip(rids, mu, mu_n, rows):
                reg, nm = ds["regions"][r], ds["normals"][r]
                out.append({
                    "id": r, "name": reg["name"], "lat": reg["lat"], "lon": reg["lon"],
                    "bounds": self._bounds(dataset, r), "events": reg["events"],
                    "expected": round(float(a), 3), "expected_normal": round(float(b), 3),
                    "ratio": round(float(a / max(b, 1e-6)), 3),
                    "rain_mm_day": round(float(row["precip"]), 2),
                    "rain_normal_mm_day": round(float(nm["pn"][today.month - 1]), 2),
                })
            st = {"status": "ready", "version": self.pkg()["version"], "dataset": dataset,
                  "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "generated_ts": time.time(), "month": today.isoformat()[:7],
                  "seconds": round(time.time() - t0, 1), "tiles": fetched["tiles"],
                  "fetch_failures": fetched["failed"][:10], "regions": out,
                  "forecast_source": "Open-Meteo (OpenWeather is used for single-region requests)"}
            self._live_file(dataset).write_text(json.dumps(st), encoding="utf-8")
            with self._live_lock:
                self._live[dataset] = st
            logger.info("regional live map %s: %d regions in %.0fs", dataset, len(out), time.time() - t0)
        except Exception as e:  # noqa: BLE001
            logger.exception("regional live refresh failed")
            with self._live_lock:
                st = self._live.get(dataset) or {}
                st["error"] = str(e)[:300]
                if st.get("status") != "ready":
                    st["status"] = "error"
                self._live[dataset] = st
        finally:
            with self._live_lock:
                self._refreshing[dataset] = False
                if dataset in self._live:
                    self._live[dataset]["refreshing"] = False
                    self._live[dataset].pop("progress", None)


regional_forecast = RegionalForecast()
