import asyncio
import logging
import math
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
import torch

from ..core.config import config
from .model_training import (
    CNNLandslideDetector,
    ForecastAttentionNet,
    PhysicsInformedNN,
    RNNWeatherAnalyzer,
    SatelliteCNN2D,  # noqa: F401 — re-exported for callers that build one
    TemporalAttentionNet,
    load_cnn2d,
)
from ..utils.helpers import risk_bands_payload, risk_level as _risk_level
from .data_processor import data_processor
from . import site_data
from .regions import region_index
from .risk_store import risk_store
from .routing import RoutingService
from .satellite import SatelliteService
from .seismic import seismic_service
from .terrain import TerrainService
from .temporal_features import (
    build_daily_sequence,
    compute_temporal_features,
)
from .weather import weather_service

logger = logging.getLogger(__name__)

# Default static schema (config.TEMPORAL_FEATURE_COLS): snapshot inputs +
# precursor / rolling-window features + site inputs (vegetation, terrain,
# root-zone soil moisture, Sentinel-1). The loaded model.pkg's own names win —
# inputs are always matched by NAME (see _vectorize).
FEATURE_NAMES = list(config.TEMPORAL_FEATURE_COLS)

# Where a fine-terrain point reads weather, precursors, seismic and Sentinel-1
# when the caller gives no explicit context. 0.05° (~5.5 km) is finer than the
# ~9-13 km weather models behind Open-Meteo, so little real detail is lost, and
# nearby points (e.g. a moving GPS fix) share cached inputs.
WX_LATTICE_DEG = 0.05

# Slope used when neither the DEM nor the coarse risk grid can supply one.
DEFAULT_SLOPE_DEG = 25.0
# Hard ceiling on district-surface grid cells (each one costs a DEM lookup and
# an ensemble row).
MAX_SURFACE_CELLS = 6000
# Porosity assumed when converting ERA5 volumetric soil moisture (m3/m3) into a
# 0-1 saturation. ~0.45 for the silty loams typical of NER hill slopes.
SOIL_POROSITY = 0.45
# `weather` for a replayed date whose archived day could not be read. 'fallback'
# is the same marker live mode uses, so it is never scored as a dry day.
_REPLAY_NO_DATA = {
    "temperature": None, "humidity": None, "pressure": None, "wind_speed": None,
    "precipitation": None, "rainfall_24h": None, "weather": "Unknown", "source": "fallback",
}


def _context_cell(lat: float, lon: float):
    def snap(v):
        return round(round(v / WX_LATTICE_DEG) * WX_LATTICE_DEG, 3)
    return snap(lat), snap(lon)


def _tail(seq: list, n: int) -> list:
    """Last `n` items (the whole list when it is shorter)."""
    return seq[-n:] if len(seq) >= n else list(seq)


def _first_number(*values, default: float = 0.0) -> float:
    """
    First value that is a real number, else `default`.

    Deliberately NOT `a or b`: 0.0 is a meaningful observation here (a dry day),
    and the `or` idiom silently discarded it.
    """
    for v in values:
        if v is None:
            continue
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if f == f:              # not NaN
            return f
    return float(default)


def _natural_breaks3(scores: np.ndarray) -> np.ndarray:
    """
    Split scores into 3 natural classes (0 = low, 1 = moderate, 2 = high) with
    a deterministic 1-D k-means seeded at min / mid-range / max.

    Equal-count thirds slice a tight cluster into classes a point apart (e.g.
    27-29 vs 29-30 with a tail to 51); grouping similar scores keeps the
    cluster together and separates the genuinely steeper, riskier ground.
    """
    lo, hi = float(scores.min()), float(scores.max())
    centres = np.array([lo, (lo + hi) / 2.0, hi])
    labels = np.zeros(scores.size, dtype=int)
    for _ in range(100):
        labels = np.argmin(np.abs(scores[:, None] - centres[None, :]), axis=1)
        new = np.array([scores[labels == k].mean() if np.any(labels == k) else centres[k]
                        for k in range(3)])
        if np.allclose(new, centres):
            break
        centres = new
    rank = np.empty(3, dtype=int)
    rank[np.argsort(centres)] = [0, 1, 2]
    return rank[labels]


class PredictionService:
    def __init__(self):
        self.model = None
        self.scaler = None
        # Defaults must exist even when load_model() bails out early (no
        # model.pkg): the status endpoint and _snapshot() read them, and they
        # used to be set only inside the successful branch of load_model.
        self.feature_names = list(config.TRAINING_FEATURE_COLS)
        self.static_scaler = None
        self.static_feature_names = list(FEATURE_NAMES)
        self._tab_idx = [self.static_feature_names.index(n) for n in self.feature_names]
        self.tabular_impute: Dict[str, float] = {}
        self.static_impute: Dict[str, float] = {}
        # Training range per input ([min, max]); inputs are clamped to it.
        self.tabular_bounds: Dict[str, List[float]] = {}
        self.static_bounds: Dict[str, List[float]] = {}
        self.schema_version = 'not-loaded'
        # Identifies the exact model.pkg behind a prediction (schema @ file mtime),
        # so stored predictions from a model since retrained can be told apart.
        self.model_version = 'not-loaded'
        self.rnn_seq_len = 3
        self.model_loaded = False
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.pinn = None
        self.cnn = None
        self.cnn2d = None
        self.rnn = None
        self.rf = None
        self.tempnet = None          # TemporalAttentionNet
        self.forecastnet = None      # ForecastAttentionNet (lead-time conditioned)
        self.forecast_max_lead = 7
        self.seq_scaler = None
        self.seq_shape = None
        self.forecast_seq_scaler = None
        self.forecast_seq_shape = None
        self.rnn_input_size = 2

        # Shared singletons — one cache and one API quota per process.
        self.weather_service = weather_service
        self.seismic_service = seismic_service
        self.satellite_service = SatelliteService()
        self.routing_service = RoutingService()
        self.terrain_service = TerrainService()
        # The live refresh's blocking reads run here, never on asyncio's default
        # executor: that one has cpu+4 threads (8 on a 4-core box) shared with
        # request handlers, and when Open-Meteo is slow or rate-limiting the
        # refresh held 6 of them for minutes — the map's own requests queued
        # behind it and timed out.
        self._refresh_pool = ThreadPoolExecutor(
            max_workers=self.RISK_REFRESH_MAX_CONCURRENT_BLOCKS, thread_name_prefix="live-refresh"
        )
        self._infer_lock = threading.Lock()
        torch.set_num_threads(config.TORCH_INFERENCE_THREADS)

        # cache slope grid lookups from risk_grid
        self._slope_grid = None

        self.load_model()

    # ------------------------------------------------------------------ load
    def load_model(self) -> bool:
        model_path = Path(config.OUTPUT_MODEL_PATH)
        if not model_path.exists():
            logger.warning(f"⚠️ Model file not found at: {model_path}")
            logger.warning("Train first: python backend/scripts/03_train_model.py")
            return False
        try:
            pkg = joblib.load(model_path)

            # Packages built before the leakage/physics fixes (< 5.x) are NOT
            # loadable: their tabular members expect a source-identity-leaking
            # input and their PINN's physics term never contributed. 5.x (the
            # placeholder-input schema) still loads, so a backed-up model can be
            # restored; 6.x is the all-real-inputs schema.
            version = str(pkg.get('schema_version', ''))
            if not (version.startswith('5.') or version.startswith('6.')):
                logger.error(
                    f"model.pkg has schema '{version or 'unknown'}', this build needs 5.x or 6.x. "
                    "Re-train: python backend/scripts/03_train_model.py"
                )
                self.model_loaded = False
                self.schema_version = version or 'unknown'
                return False

            # Two schemas: the tabular members read the snapshot inputs, the
            # attention members read the full static branch. Inputs are matched
            # BY NAME (see _vectorize), never by position.
            self.scaler = pkg.get('scaler')
            self.feature_names = list(pkg.get('feature_names') or config.TRAINING_FEATURE_COLS)
            self.static_scaler = pkg.get('static_scaler') or self.scaler
            self.static_feature_names = list(
                pkg.get('static_feature_names') or self.feature_names
            )
            missing = [n for n in self.feature_names if n not in self.static_feature_names]
            if missing:                      # the vector is built over the static names
                self.static_feature_names += missing
            self._tab_idx = [self.static_feature_names.index(n) for n in self.feature_names]
            self.tabular_impute = dict(pkg.get('tabular_impute') or {})
            self.static_impute = dict(pkg.get('static_impute') or {})
            self.tabular_bounds = dict(pkg.get('tabular_bounds') or {})
            self.static_bounds = dict(pkg.get('static_bounds') or {})
            self.schema_version = pkg.get('schema_version', 'unknown')
            self.rnn_input_size = pkg.get('rnn_input_size', 3)
            self.rnn_seq_len = pkg.get('rnn_seq_len', 3)
            self.rf = pkg.get('rf_model')

            n_tab = len(self.feature_names)
            n_static = len(self.static_feature_names)

            if pkg.get('pinn_state_dict'):
                self.pinn = PhysicsInformedNN(input_dim=n_tab).to(self.device)
                # strict=False: packages from before the pore-pressure physics
                # term lack the saturation-scaling buffers (training-only).
                self.pinn.load_state_dict(pkg['pinn_state_dict'], strict=False); self.pinn.eval()
            if pkg.get('cnn_state_dict'):
                self.cnn = CNNLandslideDetector(input_size=n_tab).to(self.device)
                self.cnn.load_state_dict(pkg['cnn_state_dict']); self.cnn.eval()
            if pkg.get('cnn2d_state_dict'):
                self.cnn2d = load_cnn2d(pkg['cnn2d_state_dict'], self.device)
                logger.info("CNN-2D (Sentinel-1) model loaded")
            if pkg.get('rnn_state_dict'):
                self.rnn = RNNWeatherAnalyzer(input_size=self.rnn_input_size).to(self.device)
                self.rnn.load_state_dict(pkg['rnn_state_dict']); self.rnn.eval()

            # Time-series attention model (CNN → BiLSTM → Bahdanau → softmax)
            self.seq_scaler = pkg.get('seq_scaler')
            self.seq_shape = pkg.get('seq_shape')
            if pkg.get('tempnet_state_dict') and self.seq_shape:
                T, F = self.seq_shape
                self.tempnet = TemporalAttentionNet(
                    n_daily_features=F, n_static_features=n_static
                ).to(self.device)
                self.tempnet.load_state_dict(pkg['tempnet_state_dict']); self.tempnet.eval()
                logger.info(f"TemporalAttentionNet loaded ({T} days × {F} daily vars)")

            # Lead-time conditioned forecaster. It has its OWN sequence shape and
            # scaler: forecast() used to read self.seq_shape (the nowcast model's)
            # while the net had been built from forecast_seq_shape, so any
            # divergence produced a silent shape error swallowed as
            # "forecast unavailable".
            self.forecast_seq_shape = pkg.get('forecast_seq_shape') or self.seq_shape
            self.forecast_seq_scaler = pkg.get('forecast_seq_scaler') or self.seq_scaler
            if pkg.get('forecastnet_state_dict') and self.forecast_seq_shape:
                T, F = self.forecast_seq_shape
                self.forecast_max_lead = pkg.get('forecast_max_lead') or 7
                self.forecastnet = ForecastAttentionNet(
                    # The static branch is the FULL 14-column schema, same as
                    # tempnet — not the 9 tabular columns.
                    n_daily_features=F, n_static_features=n_static,
                    max_lead=self.forecast_max_lead,
                ).to(self.device)
                self.forecastnet.load_state_dict(pkg['forecastnet_state_dict'])
                self.forecastnet.eval()
                logger.info(
                    f"ForecastAttentionNet loaded ({T}d × {F} vars, "
                    f"leads 0..{self.forecast_max_lead})"
                )

            self.model_loaded = True
            mtime = datetime.fromtimestamp(model_path.stat().st_mtime, timezone.utc)
            self.model_version = f"{self.schema_version}@{mtime.replace(microsecond=0).isoformat()}"
            logger.info(
                f"Models loaded (schema {self.schema_version}) — "
                f"tabular({n_tab}): {self.feature_names} | static({n_static})"
            )
            return True
        except Exception as e:  # noqa: BLE001
            logger.error(f"Error loading model: {e}", exc_info=True)
            return False

    # --------------------------------------------------------------- slope
    def _slope_from_grid(self, lat: float, lon: float) -> Optional[float]:
        try:
            if self._slope_grid is None:
                import json
                p = Path(config.RISK_GRID_PATH)
                cells = json.loads(p.read_text()).get('cells', []) if p.exists() else []
                if not cells:
                    self._slope_grid = ([], None)
                else:
                    coords = np.array([[c['lat'], c['lon']] for c in cells], dtype=np.float32)
                    self._slope_grid = (cells, coords)
            cells, coords = self._slope_grid
            if coords is None or len(coords) == 0:
                return None
            # Scale longitude by cos(lat) so "nearest" is nearest on the ground.
            # Raw squared degrees over-weighted longitude by ~11% at NER latitudes.
            k = math.cos(math.radians(lat))
            d = (coords[:, 0] - lat) ** 2 + ((coords[:, 1] - lon) * k) ** 2
            slope = cells[int(np.argmin(d))].get('slope')
            if slope is None:
                return None
            slope = float(slope)
            # `float(...) or None` used to map a genuine 0 deg slope (valley
            # floor) to None, which then fell through to the 25 deg default.
            return slope if slope == slope else None
        except Exception:  # noqa: BLE001
            return None

    # ------------------------------------------------------------- features
    @staticmethod
    def _replay_weather(history: List[Dict], as_of: date) -> Dict:
        """
        The `weather` block for a replayed date: that day's archived daily totals.

        Only real per-day rows count. OpenWeather's synthesised flat window (the
        live last resort, built from *current* conditions) is not history and
        would score today's weather under a past date.
        """
        day = history[-1] if history else None
        if (day is None or day.get('date') != as_of.isoformat()
                or day.get('source') == 'openweather-synth'):
            return {**_REPLAY_NO_DATA, "observed_at": as_of.isoformat(),
                    "condition": f"No archived weather for {as_of.isoformat()}"}
        rain = _first_number(day.get('precipitation'), default=0.0)
        return {
            "temperature": day.get('temp_max'),
            "humidity": None,
            "pressure": None,
            "wind_speed": None,
            "precipitation": rain,
            "rainfall_24h": rain,
            "condition": f"Archived day: {rain:.1f} mm rain",
            "weather": f"Archived day: {rain:.1f} mm rain",
            "observed_at": as_of.isoformat(),
            "source": "open-meteo-history",
        }

    def _raw_features(self, lat: float, lon: float, slope_override: Optional[float] = None,
                      as_of: Optional[date] = None, site: Optional[tuple] = None,
                      cached_site: bool = False, slope_from_dem: bool = True):
        """
        Every model input as a NAMED dict (NaN = missing), with where each came
        from — returns (raw, weather, temporal, sources).

        (lat, lon) is where weather, the precursor window and seismicity are
        read; `site` (default: the same point) is where vegetation and terrain
        are read. `slope_override` replaces the DEM slope (district scans pass
        each lattice point's own). `cached_site` never calls the slow MODIS
        service (district scans; a background job fills that cache).

        `as_of` replays a past date: every time-varying input is read as of the
        end of that day — the 7-day window ending on it (ERA5 / Open-Meteo
        history), the USGS catalogue for the 30 days before it, that day's
        rainfall total, and the latest MODIS composite that had ENDED by then —
        exactly how the training rows were built (scripts/05, 06, 09).

        Sentinel-1 is added by the async caller (s1_* start missing here).
        """
        from concurrent.futures import ThreadPoolExecutor as _TPE
        slat, slon = site or (lat, lon)
        replay = as_of is not None
        ref_date = as_of.isoformat() if replay else datetime.now(timezone.utc).strftime('%Y-%m-%d')
        # Vegetation and terrain run alongside the weather reads.
        pool = _TPE(max_workers=2)
        veg_f = pool.submit(site_data.vegetation, slat, slon, as_of, cached_site)
        ter_f = pool.submit(site_data.terrain, slat, slon)
        weather = {} if replay else (self.weather_service.get_current_weather(lat, lon) or {})

        history = self.weather_service.get_historical_window(
            lat, lon, ref_date, days=config.TEMPORAL_WINDOW_DAYS
        )
        if replay and any(d.get('source') == 'openweather-synth' for d in history):
            history = []          # synthesised from today's conditions — not that date's
        eq = self.seismic_service.get_activity(lat, lon, ref_date)
        temporal = compute_temporal_features(history, eq)
        # Genuine per-day matrix for the Bahdanau-attention sequence model.
        temporal['daily_sequence'] = build_daily_sequence(history, days=config.TEMPORAL_WINDOW_DAYS)
        temporal['has_real_history'] = bool(history)
        temporal['history_dates'] = [d.get('date') for d in history]
        temporal['seismic_available'] = bool(eq.get('available'))

        if replay:
            weather = self._replay_weather(history, as_of)
        # Observed 24 h rainfall (replay: that day's archived total). A dry day
        # is 0.0 mm and is reported as 0.0 mm.
        #
        # This used to invent rainfall whenever the observation was zero:
        #     if rainfall <= 0: rainfall = max(15, min(220, humidity * 1.4))
        # which turned a genuinely dry day at 70% RH into "98 mm of rain" and
        # made it impossible for the feature to ever take the value 0 that the
        # training data is full of. The observation is now used as-is.
        rainfall = _first_number(
            weather.get('rainfall_24h'),
            weather.get('precipitation'),
            default=0.0,
        )
        rainfall_observed = weather.get('source') != 'fallback'

        try:
            veg = veg_f.result(timeout=90)
        except Exception as e:  # noqa: BLE001
            veg = {"ndvi": None, "vegetation_cover": None, "status": "unavailable", "reason": str(e),
                   "source": "MODIS MOD13Q1 250 m (ORNL DAAC)"}
        try:
            ter = ter_f.result(timeout=60)
        except Exception as e:  # noqa: BLE001
            ter = {"slope_deg": None, "elevation_m": None, "relief_m": None, "status": "unavailable",
                   "reason": str(e), "source": "AWS Terrain Tiles DEM z12"}
        pool.shutdown(wait=False)

        # Slope: the caller's (a lattice point's own DEM slope), else the DEM at
        # the point — what the training rows use — else the coarse grid class.
        if slope_override is not None:
            slope, slope_src = float(slope_override), "DEM (caller)"
        elif slope_from_dem and ter.get('slope_deg') is not None:
            slope, slope_src = float(ter['slope_deg']), "DEM at the point"
        else:
            grid_slope = self._slope_from_grid(slat, slon)
            slope = DEFAULT_SLOPE_DEG if grid_slope is None else grid_slope
            slope_src = "risk-grid class (DEM unavailable)" if grid_slope is not None else "default"

        # Prefer the real ERA5 surface soil moisture (m3/m3) over the humidity
        # proxy. Saturation is moisture / porosity, with porosity ~0.45 for the
        # silty-loam soils typical of NER slopes.
        soil_now = temporal.get('soil_moisture_now')
        if soil_now is not None:
            soil_saturation = float(np.clip(soil_now / SOIL_POROSITY, 0.02, 1.0))
            soil_source = 'era5-soil-moisture'
        elif replay:
            # No humidity for a past day; the training builder's own default.
            soil_saturation = float(np.clip(0.2 / SOIL_POROSITY, 0.02, 1.0))
            soil_source = 'training-default'
        else:
            humidity = _first_number(weather.get('humidity'), default=65.0)
            soil_saturation = float(np.clip(humidity / 100.0 * 0.9 + 0.08, 0.10, 0.97))
            soil_source = 'humidity-proxy'
        temporal['soil_saturation_source'] = soil_source
        temporal['rainfall_observed'] = rainfall_observed

        deep = [d.get('soil_moisture_deep') for d in history if d.get('soil_moisture_deep') is not None]
        nan = float('nan')

        def val(v):
            return nan if v is None else float(v)

        raw = {
            # rainfall / weather / temporal
            'rainfall_mm': rainfall,
            'rainfall_7d_sum': temporal['rainfall_7d_sum'],
            'rainfall_trend': temporal['rainfall_trend'],
            'temp_spike_c': temporal['temp_spike_c'],
            # soil moisture
            'soil_saturation': soil_saturation,
            'soil_moisture_trend': temporal['soil_moisture_trend'],
            'soil_moisture_deep': val(deep[-1]) if deep else nan,
            # seismic
            'earthquake_activity': temporal['earthquake_activity'],
            'earthquake_7d_count': temporal['earthquake_7d_count'],
            # vegetation
            'vegetation_cover': val(veg.get('vegetation_cover')),
            'ndvi': val(veg.get('ndvi')),
            # terrain
            'slope_angle_deg': slope,
            'elevation_m': val(ter.get('elevation_m')),
            'relief_m': val(ter.get('relief_m')),
            # satellite (filled by the async caller)
            's1_vv_db': nan, 's1_vh_db': nan, 's1_available': 0.0,
        }
        eq_ok = bool(temporal.get('seismic_available'))
        sources = {
            "rainfall": {"status": "ok" if rainfall_observed else "unavailable",
                         "source": "Open-Meteo / ERA5" + (" (archived day)" if replay else " (trailing 24 h)"),
                         "values": {k: raw[k] for k in ('rainfall_mm', 'rainfall_7d_sum', 'rainfall_trend')}},
            "soil_moisture": {"status": "ok" if soil_source == 'era5-soil-moisture' else "proxy",
                              "source": f"ERA5 soil moisture 0-7 cm and 7-28 cm ({soil_source})",
                              "values": {k: raw[k] for k in ('soil_saturation', 'soil_moisture_deep',
                                                              'soil_moisture_trend')}},
            "seismic": {"status": "ok" if eq_ok else "unavailable",
                        "source": f"USGS catalogue, {config.TEMPORAL_EQ_RADIUS_KM:g} km / "
                                  f"{config.TEMPORAL_EQ_WINDOW_DAYS} days",
                        "values": {k: raw[k] for k in ('earthquake_activity', 'earthquake_7d_count')}},
            "temporal": {"status": "ok" if history else "unavailable",
                         "source": f"{config.TEMPORAL_WINDOW_DAYS}-day daily window "
                                   f"({len(history)} days) for the attention models",
                         "values": {"days": len(history), "rainfall_trend": raw['rainfall_trend'],
                                    "soil_moisture_trend": raw['soil_moisture_trend']}},
            "weather": {"status": "ok" if (replay and history) or weather.get('source') not in (None, 'fallback')
                        else "unavailable",
                        "source": weather.get('source') or "Open-Meteo",
                        "values": {"temperature_c": weather.get('temperature'), "humidity_pct": weather.get('humidity'),
                                   "temp_spike_c": raw['temp_spike_c']}},
            "vegetation": {"status": veg.get('status'), "source": veg.get('source'),
                           "reason": veg.get('reason'),
                           "detail": (f"composite of {veg['composite']} ({veg['age_days']} days before)"
                                      if veg.get('composite') else None),
                           "values": {"ndvi": raw['ndvi'], "vegetation_cover": raw['vegetation_cover']}},
            "terrain": {"status": ter.get('status'), "source": ter.get('source'), "reason": ter.get('reason'),
                        "detail": f"slope from {slope_src}",
                        "values": {"slope_deg": raw['slope_angle_deg'], "elevation_m": raw['elevation_m'],
                                   "relief_m": raw['relief_m']}},
            "satellite": {"status": "pending", "source": "Sentinel-1 GRD VV/VH (Copernicus Data Space)",
                          "values": {}},
        }
        # `raw` keeps NaN for a missing input (the models impute it), but the
        # source table goes into the HTTP response, and NaN is not valid JSON:
        # with MODIS down, vegetation came back NaN and every /predict/location
        # failed while serialising — after the route's try/except, so the
        # browser got a bare 500 without CORS headers ("is the backend running?").
        for block in sources.values():
            vals = block.get("values")
            if isinstance(vals, dict):
                for k, v in vals.items():
                    if isinstance(v, float) and not math.isfinite(v):
                        vals[k] = None
        return raw, weather, temporal, sources

    def _vectorize(self, raws: List[Dict]) -> np.ndarray:
        """
        Raw named inputs -> matrix in the model's static order (NaN kept; the
        members impute with the package's recorded medians). A restored schema-5
        package gets its old placeholder constants, as it was trained.
        """
        legacy = {} if not str(self.schema_version).startswith('5.') else \
            {**config.LEGACY_PLACEHOLDERS, 'vegetation_cover': 0.40}
        rows = []
        for raw in raws:
            rows.append([float(legacy[n]) if n in legacy else float(raw.get(n, float('nan')))
                         for n in self.static_feature_names])
        return np.asarray(rows, dtype=float)

    def _col(self, name: str) -> Optional[int]:
        return self.static_feature_names.index(name) if name in self.static_feature_names else None

    @staticmethod
    def _apply_satellite(raw: Dict, sources: Dict, stats: Dict) -> None:
        """Copy cleaned Sentinel-1 statistics into the raw inputs and the source table."""
        ok = bool(stats.get('s1_available'))
        raw['s1_vv_db'] = float(stats['s1_vv_db']) if ok else float('nan')
        raw['s1_vh_db'] = float(stats['s1_vh_db']) if ok else float('nan')
        raw['s1_available'] = 1.0 if ok else 0.0
        sources['satellite'] = {
            "status": stats.get('status'), "source": stats.get('source', "Sentinel-1 GRD VV/VH"),
            "reason": stats.get('reason'),
            "detail": (f"scene {str(stats.get('acquired'))[:10]}" if stats.get('acquired') else None),
            "values": {"s1_vv_db": stats.get('s1_vv_db'), "s1_vh_db": stats.get('s1_vh_db'),
                       "s1_available": int(ok)},
        }

    @staticmethod
    def _json_inputs(raw: Dict) -> Dict:
        return {k: (None if (isinstance(v, float) and v != v) else round(float(v), 4)) for k, v in raw.items()}

    @staticmethod
    def _temporal_narrative(temporal: Dict) -> str:
        bits = []
        if temporal.get('rainfall_7d_sum', 0) > 5:
            trend = temporal.get('rainfall_trend', 0)
            direction = 'rising' if trend > 0.5 else ('falling' if trend < -0.5 else 'steady')
            bits.append(f"{temporal['rainfall_7d_sum']:.0f} mm rain over the trailing week ({direction}, "
                        f"{trend:+.1f} mm/day)")
        smt = temporal.get('soil_moisture_trend', 0)
        if abs(smt) > 0.01:
            bits.append(f"soil moisture {'rising' if smt > 0 else 'declining'} ({smt:+.3f} m³/m³ over the week)")
        if temporal.get('temp_spike_c', 0) > 3:
            bits.append(f"a {temporal['temp_spike_c']:.1f}°C thermal spike")
        if temporal.get('earthquake_7d_count', 0) > 0:
            bits.append(f"{temporal['earthquake_7d_count']} nearby quake(s) "
                        f"(up to M{temporal.get('earthquake_activity', 0):.1f}) in the past month")
        if not bits:
            return "No significant precursor signal in the trailing week — conditions look stable."
        return "Precursor signal: " + "; ".join(bits) + "."

    # ----------------------------------------------------------- tabular nets
    @staticmethod
    def _impute(arr: np.ndarray, names: List[str], medians: Dict[str, float],
                bounds: Optional[Dict[str, List[float]]] = None) -> np.ndarray:
        """Missing -> recorded training median; out of range -> nearest training value."""
        out = np.array(arr, dtype=float, copy=True)
        for j, n in enumerate(names):
            nan = np.isnan(out[:, j])
            if nan.any():
                out[nan, j] = medians.get(n, 0.0)
            if bounds and n in bounds:
                out[:, j] = np.clip(out[:, j], bounds[n][0], bounds[n][1])
        return out

    # Category each model input is reported under in the response's `inputs`.
    _INPUT_CATEGORY = {
        'rainfall_mm': 'rainfall', 'rainfall_7d_sum': 'rainfall', 'rainfall_trend': 'rainfall',
        'soil_saturation': 'soil_moisture', 'soil_moisture_deep': 'soil_moisture',
        'soil_moisture_trend': 'soil_moisture', 'earthquake_activity': 'seismic',
        'earthquake_7d_count': 'seismic', 'temp_spike_c': 'weather', 'vegetation_cover': 'vegetation',
        'ndvi': 'vegetation', 'slope_angle_deg': 'terrain', 'elevation_m': 'terrain',
        'relief_m': 'terrain', 's1_vv_db': 'satellite', 's1_vh_db': 'satellite',
    }

    def _flag_out_of_range(self, features: np.ndarray, sources: Dict) -> None:
        """
        Note under each input category which real values lay outside the range the
        members were trained on, and the value they were scored as instead.
        """
        row = features[0]
        groups = [('tabular', self.tabular_bounds, set(self.feature_names))]
        if self.tempnet or self.forecastnet:
            groups.append(('attention', self.static_bounds, set(self.static_feature_names)))
        for j, n in enumerate(self.static_feature_names):
            v = row[j]
            if v != v:
                continue
            scored, ranges = {}, {}
            for g, bounds, names in groups:
                if n in names and n in bounds:
                    lo, hi = bounds[n]
                    if v < lo or v > hi:
                        scored[g] = round(lo if v < lo else hi, 4)
                        ranges[g] = [round(lo, 4), round(hi, 4)]
            cat = self._INPUT_CATEGORY.get(n)
            if scored and cat in sources:
                sources[cat].setdefault('clamped', []).append(
                    {"input": n, "value": round(float(v), 4), "scored_as": scored, "training_range": ranges})

    def _snapshot(self, features: np.ndarray) -> np.ndarray:
        """
        The columns the TABULAR members were trained on, picked BY NAME from the
        full static-order matrix, missing values filled with the recorded medians
        and clamped to the training range.
        """
        return self._impute(features[:, self._tab_idx], self.feature_names, self.tabular_impute,
                            self.tabular_bounds)

    def _tabular_batch(self, features: np.ndarray) -> Dict[str, np.ndarray]:
        """Per-member P(landslide) for every row of `features`."""
        preds: Dict[str, np.ndarray] = {}
        snap = self._snapshot(features)
        fs = self.scaler.transform(snap) if self.scaler is not None else snap
        t = torch.FloatTensor(fs).to(self.device)

        if self.pinn:
            with torch.no_grad():
                preds['pinn'] = self.pinn(t).cpu().numpy().ravel()
        if self.cnn:
            with torch.no_grad():
                preds['cnn'] = self.cnn(t).cpu().numpy().ravel()
        if self.rnn:
            with torch.no_grad():
                seq_len = self.rnn_seq_len or 3
                feat = self.rnn_input_size or 3
                need = seq_len * feat
                arr = fs
                if arr.shape[1] < need:
                    arr = np.hstack([arr, np.zeros((arr.shape[0], need - arr.shape[1]))])
                seq = arr[:, :need].reshape(-1, seq_len, feat)
                preds['rnn'] = self.rnn(torch.FloatTensor(seq).to(self.device)).cpu().numpy().ravel()
        if self.rf is not None:
            preds['rf'] = self.rf.predict_proba(fs)[:, 1]
        return preds

    def _static_scaled(self, features: np.ndarray) -> np.ndarray:
        """The full static branch for the attention members (imputed, clamped, then scaled)."""
        arr = self._impute(features, self.static_feature_names, self.static_impute, self.static_bounds)
        return self.static_scaler.transform(arr) if self.static_scaler is not None else arr

    def _tabular_predictions(self, features: np.ndarray) -> Dict[str, float]:
        return {k: float(v[0]) for k, v in self._tabular_batch(features).items()}

    # ------------------------------------------------- temporal attention net
    @staticmethod
    def _fit_sequence(daily_sequence, shape, scaler) -> np.ndarray:
        """
        Scaled (1, T, F) daily window, padded/truncated to `shape`.

        Shared by the nowcast and forecast heads so both get the same padding
        treatment — forecast() used to slice `[-T:, :F]` with no padding at all,
        which raised on a short window and was swallowed as "forecast error".
        """
        T, F = shape
        seq = np.asarray(daily_sequence, dtype=np.float32)
        if seq.ndim != 2 or seq.size == 0:
            raise ValueError(f"daily_sequence has bad shape {seq.shape}")
        if seq.shape[1] < F:                       # pad missing daily variables
            seq = np.hstack([seq, np.zeros((seq.shape[0], F - seq.shape[1]), dtype=np.float32)])
        seq = seq[-T:, :F]
        if seq.shape[0] < T:                       # left-pad short windows
            seq = np.vstack([np.repeat(seq[:1], T - seq.shape[0], axis=0), seq])
        if scaler is not None:
            seq = scaler.transform(seq)
        return np.asarray(seq, dtype=np.float32).reshape(1, T, F)

    def _attention_sequence(self, temporal: Dict) -> np.ndarray:
        return self._fit_sequence(temporal['daily_sequence'], self.seq_shape, self.seq_scaler)

    def _attention_batch(self, features: np.ndarray, temporal: Dict) -> Optional[np.ndarray]:
        """Attention-member score per row of `features`, sharing one daily window."""
        if self.tempnet is None or self.seq_scaler is None or self.seq_shape is None:
            return None
        if not temporal.get('has_real_history'):
            return None
        try:
            seq_s = np.repeat(self._attention_sequence(temporal), features.shape[0], axis=0)
            static = self._static_scaled(features)
            with torch.no_grad():
                p, _ = self.tempnet(
                    torch.FloatTensor(seq_s).to(self.device),
                    torch.FloatTensor(static).to(self.device),
                )
            return p.cpu().numpy().ravel()
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Attention batch inference failed: {e}")
            return None

    def _attention_prediction(self, features: np.ndarray, temporal: Dict):
        """
        Run TemporalAttentionNet on the live 7-day window.
        Returns (probability or None, attention_info dict).
        """
        info = {"available": False, "reason": "attention model not trained"}
        if self.tempnet is None or self.seq_scaler is None or self.seq_shape is None:
            return None, info
        if not temporal.get('has_real_history'):
            info["reason"] = "no real daily history for this point"
            return None, info
        try:
            T, F = self.seq_shape
            seq_s = self._attention_sequence(temporal)
            static = self._static_scaled(features)

            with torch.no_grad():
                p, alpha = self.tempnet(
                    torch.FloatTensor(seq_s).to(self.device),
                    torch.FloatTensor(static).to(self.device),
                )
            weights = alpha.cpu().numpy().ravel().tolist()
            dates = temporal.get('history_dates') or []
            dates = dates[-T:] if len(dates) >= T else dates
            peak = int(np.argmax(weights)) if weights else 0
            info = {
                "available": True,
                "architecture": "Conv1D → BiLSTM → Bahdanau additive attention → softmax",
                "window_days": T,
                "daily_vars": F,
                "attention_weights": [round(w, 4) for w in weights],
                "attention_dates": dates,
                "peak_day_index": peak,
                "peak_day_offset": f"d-{T - 1 - peak}",
                "peak_day_date": dates[peak] if peak < len(dates) else None,
                "peak_weight": round(weights[peak], 4) if weights else None,
                "reason": "scored on the live daily window",
            }
            return float(p.item()), info
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Attention model inference failed: {e}")
            return None, {"available": False, "reason": f"inference error: {e}"}

    # ---------------------------------------------------------- satellite net
    async def _satellite(self, lat: float, lon: float, as_of: Optional[date] = None,
                         with_patch: bool = False):
        """
        Sentinel-1 for a point: (cleaned statistics, cnn2d score or None, meta).
        The statistics feed the attention members' static inputs; the patch
        itself is scored by the trained CNN-2D when there is one. The old
        hand-written patch formula is no longer averaged into the ensemble — it
        was never learned from data. `with_patch` adds the raw patch info as
        meta['_info'] (satellite_snapshot renders it).
        """
        stats, info = await site_data.satellite_async(self.satellite_service, lat, lon, as_of)
        meta_info = info if with_patch else None
        meta = {"available": bool(info) and bool(stats.get('s1_available')), "sensor": "Sentinel-1",
                "cached": bool(info and info.get("cached")), "model": None,
                "scene_id": info.get("scene_id") if info else None,
                "acquired": info.get("acquired") if info else None,
                "bbox": info.get("bbox") if info else None,
                "reason": stats.get('reason') or (info.get("reason") if info else None),
                "s1_vv_db": stats.get('s1_vv_db'), "s1_vh_db": stats.get('s1_vh_db')}
        score = None
        if meta["available"]:
            if self.cnn2d is not None:
                try:
                    patch = info["patch"][:2]
                    if getattr(self.cnn2d, 'in_channels', 2) == 4:
                        ref = await self._reference_patch(lat, lon, as_of, patch.shape)
                        meta["reference"] = ref and {k: ref.get(k) for k in ("acquired", "end_date", "scene_id")}
                        patch = None if ref is None else np.concatenate([patch, ref["patch"][:2]], axis=0)
                    if patch is None:
                        meta["reason"] = ("no same-season reference image 1-2 years earlier — "
                                          "the CNN-2D compares the current image with one")
                    else:
                        with torch.no_grad():
                            x = torch.FloatTensor(patch).unsqueeze(0).to(self.device)
                            score = float(self.cnn2d(x).item())
                        meta["model"] = "SatelliteCNN2D (trained) + backscatter inputs"
                except Exception as e:  # noqa: BLE001
                    meta["reason"] = f"cnn2d inference failed: {e}"
            else:
                meta["model"] = "backscatter inputs to the attention members (CNN-2D not trained)"
        if meta_info is not None:
            meta["_info"] = meta_info
        return stats, score, meta

    async def _reference_patch(self, lat: float, lon: float, as_of: Optional[date], shape):
        """
        The same spot in the same season one year earlier (two if that pass is
        missing): the CNN-2D's reference for "brighter than usual". A past
        date, so once fetched it is served from the cache for good.
        """
        end = as_of or datetime.now(timezone.utc).date()
        for years in (1, 2):
            ref_date = end - timedelta(days=365 * years)
            if ref_date < site_data.S1_FIRST_DATE:
                break
            try:
                ref = await self.satellite_service.get_patch(lat, lon, size_px=64, end_date=ref_date)
            except Exception as e:  # noqa: BLE001
                logger.warning(f"Sentinel-1 reference patch failed at {lat},{lon}: {e}")
                ref = None
            if ref is not None and tuple(ref["patch"][:2].shape) == tuple(shape):
                return ref
        return None

    async def satellite_snapshot(self, lat: float, lon: float, as_of: Optional[date] = None) -> Dict:
        """
        The Sentinel-1 image the CNN-2D scores for a point — through the very
        same path as the ensemble (_satellite), so what is shown IS the input —
        with its acquisition record: which satellite, scene ID, when it was
        acquired, the pass footprint, and when LEWS fetched it.
        """
        stats, score, meta = await self._satellite(lat, lon, as_of, with_patch=True)
        info = meta.pop("_info", None) or {}
        end = as_of or datetime.now(timezone.utc).date()
        out: Dict = {
            "latitude": lat, "longitude": lon, **self._mode(as_of),
            "available": bool(meta.get("available")),
            "reason": meta.get("reason"),
            "service_enabled": self.satellite_service.enabled,
            "search_window_days": 20,
        }
        if info.get("patch") is None:
            return out
        if info.get("cached") and not info.get("scene_id"):
            # A past date's patch cached before acquisition records were kept.
            rec = await self.satellite_service.scene_meta(lat, lon, end_date=as_of)
            if rec:
                info.update({k: rec.get(k) for k in ("scene_id", "acquired", "acquired_end",
                                                     "footprint", "fetched_at", "window")})
        patch = info["patch"]
        bbox = info.get("bbox") or self.satellite_service._bbox(lat, lon)
        h, w = patch.shape[1], patch.shape[2]
        km_w = (bbox[2] - bbox[0]) * 111.32 * math.cos(math.radians(lat))
        km_h = (bbox[3] - bbox[1]) * 110.57
        scene = info.get("scene_id") or ""
        platform = {"S1A": "Sentinel-1A", "S1B": "Sentinel-1B", "S1C": "Sentinel-1C",
                    "S1D": "Sentinel-1D"}.get(scene[:3], "Sentinel-1")
        out.update({
            "available": bool(stats.get("s1_available")),
            "satellite": platform,
            "scene_id": scene or None,
            "acquired": info.get("acquired"),
            "acquired_end": info.get("acquired_end"),
            "footprint": info.get("footprint"),
            # ESA's own catalogue record of the scene — independent proof.
            "catalogue_url": (f"{config.CDSE_CATALOGUE_URL}?$filter=Name%20eq%20'{scene}'" if scene else None),
            "fetched_at": info.get("fetched_at"),
            "from_cache": bool(info.get("cached")),
            "search_window": info.get("window"),
            "bbox": bbox,
            "size_px": [w, h],
            "area_km": [round(km_w, 2), round(km_h, 2)],
            "m_per_px": round(1000 * (km_w / w + km_h / h) / 2),
            "polarisation": "VV + VH (dual-pol IW GRD, terrain-corrected gamma0)",
            "backscatter": {"vv_db": stats.get("s1_vv_db"), "vh_db": stats.get("s1_vh_db"),
                            "valid_fraction": stats.get("valid_fraction")},
            "images": site_data.patch_images(patch),
            "cnn2d": {"score": None if score is None else round(score, 4),
                      "trained": self.cnn2d is not None,
                      "model": meta.get("model"),
                      "reason": None if score is not None else (meta.get("reason") or "patch unusable")},
        })
        if not out["available"] and not out.get("reason"):
            out["reason"] = stats.get("reason")
        return out

    # ---------------------------------------------------------------- helpers
    # The 5-tier scale now lives in ONE place (config.RISK_BANDS, applied by
    # utils.helpers.risk_level) and is served to the frontend by /models/status.
    # It used to be duplicated here, in routes.py (/geo/live-context, with
    # completely different thresholds) and in model_training.predict.
    @staticmethod
    def _level(score: float) -> str:
        return _risk_level(score)

    @staticmethod
    def _recommendation(level: str, rainfall: float, slope: float) -> str:
        if level == "CRITICAL":
            return ("CRITICAL — evacuate slope-adjacent structures immediately and move to the "
                    "nearest open corridor. Treat all road cuts and stream crossings as unsafe.")
        if level == "SEVERE":
            return ("Severe hazard. Pre-emptively evacuate vulnerable structures below steep "
                    "slopes, close hill roads to non-essential traffic, and stage response teams.")
        if level == "HIGH":
            return ("High hazard. Avoid non-essential travel on hill roads, inspect slopes for "
                    "fresh cracks or seepage, and keep an evacuation route ready.")
        if level == "MODERATE":
            return ("Moderate hazard. Conditions are trending unfavourable — monitor rainfall and "
                    "slope seepage, and review evacuation routes before travelling.")
        return ("Low hazard. Stay aware during heavy rain; monitor updates if rainfall "
                f"exceeds ~100 mm/24h (now ~{rainfall:.0f} mm).")

    def _weather_snapshot(self, weather: Dict) -> Dict:
        return {
            "temp": weather.get("temperature"),
            "humidity": weather.get("humidity"),
            "rainfall": weather.get("precipitation", 0.0),
            "rainfall_24h": weather.get("rainfall_24h", 0.0),
            "condition": weather.get("condition", weather.get("weather", "Unknown")),
            "source": weather.get("source", "fallback"),
        }

    # ---------------------------------------------------------------- predict
    async def predict(self, latitude: float, longitude: float, fine_terrain: bool = False,
                      context: Optional[tuple] = None, as_of: Optional[date] = None) -> Dict:
        """
        fine_terrain: score this exact point's DEM slope instead of the ~18 km
        grid cell's, so nearby points on different slopes are told apart.
        context: (lat, lon) to read weather / precursors / seismic / Sentinel-1
        at — pass a district's centre so the result matches district_surface()
        for that district. Defaults to the point's WX_LATTICE_DEG cell.
        as_of: replay a past date (see _raw_features); None = live.
        """
        if not fine_terrain:
            return await self._predict_core(latitude, longitude, as_of=as_of)
        ctx = tuple(context) if context else _context_cell(latitude, longitude)
        result = await self._predict_core(latitude, longitude, None, ctx, as_of=as_of)
        t = (result.get("inputs") or {}).get("terrain") or {}
        tv = t.get("values") or {}
        result["terrain"] = {
            "source": t.get("source") or "risk-grid (~18 km cell)",
            "slope_deg": None if tv.get("slope_deg") is None else round(float(tv["slope_deg"]), 1),
            "elevation_m": None if tv.get("elevation_m") is None else round(float(tv["elevation_m"])),
            "relief_m": None if tv.get("relief_m") is None else round(float(tv["relief_m"])),
            "resolution_m": round(self.terrain_service.resolution_m(latitude)),
            "context": {"latitude": ctx[0], "longitude": ctx[1],
                        "source": "caller" if context else f"{WX_LATTICE_DEG}° lattice"},
        }
        return result

    @staticmethod
    def _mode(as_of: Optional[date]) -> Dict:
        """`mode` / `as_of` keys every predict-style response carries."""
        if as_of is None:
            return {"mode": "live", "as_of": datetime.now(timezone.utc).date().isoformat()}
        return {"mode": "replay", "as_of": as_of.isoformat()}

    async def _predict_core(self, latitude: float, longitude: float,
                            slope_override: Optional[float] = None,
                            context: Optional[tuple] = None,
                            as_of: Optional[date] = None) -> Dict:
        # `context`: where weather / precursors / seismicity are read (defaults
        # to the point itself). Vegetation, terrain and Sentinel-1 are always
        # read at the point.
        clat, clon = context or (latitude, longitude)
        # Blocking HTTP — keep it off the event loop so one cold lookup doesn't
        # stall every other request the server holds. Sentinel-1 runs alongside.
        sat_task = asyncio.create_task(self._satellite(latitude, longitude, as_of))
        raw, weather, temporal, sources = await asyncio.to_thread(
            self._raw_features, clat, clon, slope_override, as_of, (latitude, longitude)
        )
        s1_stats, cnn2d_score, sat_meta = await sat_task
        self._apply_satellite(raw, sources, s1_stats)
        features = self._vectorize([raw])
        contributing = self._json_inputs(raw)
        temporal_block = {
            "window_days": config.TEMPORAL_WINDOW_DAYS,
            "rainfall_7d_sum_mm": temporal['rainfall_7d_sum'],
            "rainfall_trend_mm_per_day": temporal['rainfall_trend'],
            "soil_moisture_trend": temporal['soil_moisture_trend'],
            "temp_spike_c": temporal['temp_spike_c'],
            "earthquake_7d_count": temporal['earthquake_7d_count'],
            "earthquake_max_magnitude": temporal['earthquake_activity'],
            "rainfall_series": temporal.get('rainfall_series', []),
            "soil_moisture_series": temporal.get('soil_moisture_series', []),
            "narrative": self._temporal_narrative(temporal),
        }
        mode = self._mode(as_of)

        if not self.model_loaded:
            return {
                "latitude": latitude, "longitude": longitude, **mode,
                "risk_level": "UNKNOWN", "ensemble_score": 0.0,
                "individual_predictions": {},
                "contributing_factors": contributing,
                "inputs": sources,
                "temporal_precursors": temporal_block,
                "satellite": {"available": False, "sensor": "Sentinel-1", "cached": False,
                              "reason": "model.pkg missing — run scripts/03_train_model.py"},
                "weather_snapshot": self._weather_snapshot(weather),
                "recommendation": "Model not loaded. Weather and map remain available.",
                "message": "Model not loaded. Please train first.",
                "feature_schema": self.feature_names,
                "timestamp": datetime.now().isoformat(),
            }

        if as_of is not None and not (temporal.get('has_real_history') and temporal.get('rainfall_observed')):
            # Scoring a replay without that date's weather would score zeros as
            # if they were a dry week. Say so instead.
            reason = (f"No archived weather could be read for {as_of.isoformat()} at this point "
                      "(Open-Meteo history unavailable or rate-limited) — try again shortly.")
            return {
                "latitude": latitude, "longitude": longitude, **mode,
                "risk_level": "UNKNOWN", "ensemble_score": 0.0,
                "individual_predictions": {},
                "contributing_factors": contributing,
                "inputs": sources,
                "temporal_precursors": temporal_block,
                "satellite": {"available": False, "sensor": "Sentinel-1", "cached": False,
                              "reason": "not scored — no archived weather"},
                "weather_snapshot": self._weather_snapshot(weather),
                "recommendation": reason, "message": reason, "error": reason,
                "feature_schema": self.feature_names,
                "timestamp": datetime.now().isoformat(),
            }

        try:
            self._flag_out_of_range(features, sources)
            preds = self._tabular_predictions(features)

            # Time-series attention member — scored on the real day-by-day window
            attn_score, attn_info = self._attention_prediction(features, temporal)
            if attn_score is not None:
                preds['attention_lstm'] = attn_score
            temporal_block['attention'] = attn_info

            if cnn2d_score is not None:
                preds['cnn2d'] = cnn2d_score

            # Equal-weight ensemble over whatever models are present. When no
            # satellite patch is available, cnn2d is simply absent → renormalised
            # automatically by averaging the remaining members.
            members = [v for v in preds.values() if v is not None]
            ensemble = float(np.mean(members)) if members else 0.0
            level = self._level(ensemble)

            recommendation = self._recommendation(level, raw['rainfall_mm'], raw['slope_angle_deg'])
            if temporal_block['narrative'].startswith('Precursor signal'):
                recommendation = f"{recommendation} {temporal_block['narrative']}"
            if attn_info.get('available') and attn_info.get('peak_weight'):
                recommendation += (
                    f" Attention model weights {attn_info['peak_weight'] * 100:.0f}% of the "
                    f"temporal signal on {attn_info['peak_day_offset']}"
                    + (f" ({attn_info['peak_day_date']})." if attn_info.get('peak_day_date') else ".")
                )

            return {
                "latitude": latitude, "longitude": longitude, **mode,
                "risk_level": level,
                "ensemble_score": round(ensemble, 4),
                "individual_predictions": {k: round(v, 4) for k, v in preds.items()},
                "contributing_factors": contributing,
                # Every input category: where it came from and whether it was
                # real data, a proxy, or missing (filled from training medians).
                "inputs": sources,
                "temporal_precursors": temporal_block,
                "satellite": sat_meta,
                "weather_snapshot": self._weather_snapshot(weather),
                "recommendation": recommendation,
                "feature_schema": self.feature_names,
                "static_schema": self.static_feature_names,
                "timestamp": datetime.now().isoformat(),
            }
        except Exception as e:  # noqa: BLE001
            logger.error(f"Prediction error: {e}", exc_info=True)
            return {
                "latitude": latitude, "longitude": longitude, **mode,
                "risk_level": "UNKNOWN", "ensemble_score": 0.0,
                "error": str(e),
                "inputs": sources,
                "contributing_factors": contributing,
                "temporal_precursors": temporal_block,
                "weather_snapshot": self._weather_snapshot(weather),
                "timestamp": datetime.now().isoformat(),
            }

    # --------------------------------------------------------------- forecast
    async def forecast(self, latitude: float, longitude: float, as_of: Optional[date] = None) -> Dict:
        """
        Forward risk curve: P(landslide in L days) for each trained lead time.

        The model is fed ONLY what is observable today — the same trailing window
        used for nowcasting — plus a lead-time embedding. It was trained on windows
        that end L days *before* real events, so a rainfall/soil/seismic spike that
        has already happened drives tomorrow's and Thursday's numbers up even when
        today itself looks unremarkable. That is the Nepal case: the event day
        carried no signal, the days before it did.

        The Open-Meteo daily forecast is returned alongside as *context only* — it
        is deliberately NOT fed to the model, which would be an untrained input
        distribution.

        `as_of` replays a past date: the curve is what the model would have
        issued at the end of that day, and `observed_after` carries the rain
        that actually fell over the following days (never fed to the model).
        """
        sat_task = asyncio.create_task(self._satellite(latitude, longitude, as_of))
        raw, weather, temporal, sources = await asyncio.to_thread(
            self._raw_features, latitude, longitude, None, as_of)
        s1_stats, _cnn2d, _meta = await sat_task
        self._apply_satellite(raw, sources, s1_stats)
        features = self._vectorize([raw])
        today = as_of or datetime.now().date()

        base = {
            "latitude": latitude, "longitude": longitude, **self._mode(as_of),
            "issued": datetime.now().isoformat(),
            "window_days": config.TEMPORAL_WINDOW_DAYS,
            "observed": {
                "dates": temporal.get('history_dates', []),
                "rainfall": temporal.get('rainfall_series', []),
                "soil_moisture": temporal.get('soil_moisture_series', []),
            },
        }

        if self.forecastnet is None or self.forecast_seq_shape is None:
            base.update({
                "available": False,
                "reason": "forecast model not trained — run scripts/06_build_forecast_dataset.py "
                          "then scripts/03_train_model.py",
                "horizon": [],
            })
            return base
        if not temporal.get('has_real_history'):
            base.update({"available": False,
                         "reason": "no real daily history available for this point",
                         "horizon": []})
            return base

        try:
            # The forecast head has its OWN (T, F) and scaler — reading the
            # nowcast model's used to mis-slice the window whenever the two
            # datasets differed.
            T, F = self.forecast_seq_shape
            seq_s = self._fit_sequence(
                temporal['daily_sequence'], self.forecast_seq_shape, self.forecast_seq_scaler
            )
            static = self._static_scaled(features)

            leads = sorted({
                int(L) for L in getattr(config, 'FORECAST_LEADS', [0, 1, 2, 3, 5, 7])
                if 0 <= int(L) <= self.forecast_max_lead
            })
            if not leads:
                base.update({"available": False,
                             "reason": "no trained lead times in range", "horizon": []})
                return base
            seq_t = torch.FloatTensor(np.repeat(seq_s, len(leads), axis=0)).to(self.device)
            sta_t = torch.FloatTensor(np.repeat(static, len(leads), axis=0)).to(self.device)
            lead_t = torch.LongTensor(leads).to(self.device)

            with torch.no_grad():
                probs, alpha = self.forecastnet(seq_t, sta_t, lead_t)
            scores = probs.cpu().numpy().ravel().tolist()

            horizon = []
            for L, s in zip(leads, scores):
                d = today + timedelta(days=L)
                horizon.append({
                    "lead_days": L,
                    "date": d.isoformat(),
                    "day_label": ("Today" if as_of is None else "Day 0") if L == 0 else f"+{L}d",
                    "score": round(float(s), 4),
                    "score_100": round(float(s) * 100, 1),
                    "risk_level": self._level(float(s)),
                })

            peak = max(horizon, key=lambda h: h['score'])
            attn = alpha[0].cpu().numpy().ravel().tolist()
            pk = int(np.argmax(attn)) if attn else 0

            # Attention index `pk` is relative to the LAST T days, so the date and
            # rainfall series must be sliced to that same window before indexing.
            # `dates[pk]` on the full list pointed at the wrong day whenever the
            # history was longer than the window.
            win_dates = _tail(temporal.get('history_dates') or [], T)
            win_rain = _tail(temporal.get('rainfall_series') or [], T)

            # The driving precursor: which observed day the model leaned on most.
            driver = {
                "attention_weights": [round(w, 4) for w in attn],
                "attention_dates": win_dates,
                "peak_day_offset": f"d-{T - 1 - pk}",
                "peak_day_date": win_dates[pk] if pk < len(win_dates) else None,
                "peak_weight": round(attn[pk], 4) if attn else None,
                "peak_rainfall_mm": win_rain[pk] if pk < len(win_rain) else None,
            }

            # `horizon` is ordered by `leads`, which is sorted ascending, so
            # horizon[0] is the shortest lead — but it is only "today" if lead 0
            # was trained. Compare against the actual shortest-lead entry.
            nowcast = horizon[0]
            rising = peak['lead_days'] > nowcast['lead_days'] and peak['score'] > nowcast['score'] + 0.05
            peak_rain = driver.get('peak_rainfall_mm')
            peak_day = driver.get('peak_day_date') or driver['peak_day_offset']
            if rising:
                narrative = (
                    f"Risk is projected to RISE: {nowcast['risk_level']} "
                    f"({nowcast['score_100']:.0f}) → {peak['risk_level']} on {peak['date']} "
                    f"(+{peak['lead_days']}d, {peak['score_100']:.0f}). The model attributes "
                    f"{(driver['peak_weight'] or 0) * 100:.0f}% of the temporal signal to "
                    f"{peak_day} ({driver['peak_day_offset']})"
                    + (f", when {float(peak_rain):.1f} mm fell." if peak_rain is not None else ".")
                )
            else:
                narrative = (
                    f"No upward trend projected — risk stays around "
                    f"{nowcast['risk_level']} ({nowcast['score_100']:.0f}) over the next "
                    f"{max(h['lead_days'] for h in horizon)} days. Strongest precursor day is "
                    f"{peak_day} ({driver['peak_day_offset']})."
                )

            base.update({
                "available": True,
                "architecture": "Conv1D → BiLSTM → Bahdanau attention → +lead embedding → softmax",
                "trained_leads": leads,
                "horizon": horizon,
                "peak": peak,
                "rising": bool(rising),
                "driver": driver,
                "narrative": narrative,
                "weather_outlook": [] if as_of is not None else
                await asyncio.to_thread(self._weather_outlook, latitude, longitude),
                "observed_after": await asyncio.to_thread(
                    self._observed_after, latitude, longitude, as_of, max(leads)) if as_of is not None else [],
            })
            return base
        except Exception as e:  # noqa: BLE001
            logger.error(f"Forecast error: {e}")
            base.update({"available": False, "reason": f"forecast error: {e}", "horizon": []})
            return base

    def _observed_after(self, lat: float, lon: float, as_of: date, days: int) -> List[Dict]:
        """Daily rain that actually fell on the `days` days after `as_of` (replay only)."""
        last = min(as_of + timedelta(days=days), datetime.now(timezone.utc).date() - timedelta(days=1))
        n = (last - as_of).days
        if n <= 0:
            return []
        try:
            rows = self.weather_service.get_historical_window(lat, lon, last.isoformat(), days=n) or []
        except Exception:  # noqa: BLE001
            return []
        return [{"date": r.get("date"), "precipitation": r.get("precipitation"),
                 "temp_max": r.get("temp_max"), "soil_moisture": r.get("soil_moisture")}
                for r in rows if r.get("source") != "openweather-synth"]

    def _weather_outlook(self, lat: float, lon: float, days: int = 7) -> List[Dict]:
        """Open-Meteo daily outlook — displayed as context, NOT fed to the model."""
        try:
            fc = self.weather_service.get_forecast(lat, lon, days=days) or []
            return [{"date": f.get("date"), "precipitation": f.get("precipitation"),
                     "temp_max": f.get("temperature_max"), "condition": f.get("condition")}
                    for f in fc[:days]]
        except Exception:  # noqa: BLE001
            return []

    async def predict_user_location(self, latitude: float, longitude: float, user_id: str) -> Dict:
        result = await self.predict(latitude, longitude)
        result["user_id"] = user_id
        result["message"] = f"Risk assessment for user {user_id}"
        return result

    # ------------------------------------------------------ district surface
    async def district_surface(self, latitude: float, longitude: float,
                               radius_km: float = 5.0, spacing_m: float = 300.0,
                               as_of: Optional[date] = None) -> Dict:
        """
        The ensemble scored on a regular grid across a district footprint
        (`as_of`: under that past date's conditions instead of now's).

        Slope is sampled per cell from the DEM. Weather, the precursor window,
        seismic activity and the Sentinel-1 member are read once, at the
        district centre: a ~5 km-radius district is about one cell of the
        weather models behind Open-Meteo, and splitting it into weather blocks
        drew straight artificial zone edges along the block boundaries. So the
        zones are terrain-driven under the district's current conditions, and
        predict(fine_terrain=True, context=<centre>) reproduces any cell.

        Cells are split into three natural-break classes (highest / moderate /
        lowest). Those zones are RELATIVE to this district; each cell also
        carries its absolute score and band.
        """
        radius_km = float(np.clip(radius_km, 0.5, 15.0))
        spacing_m = float(np.clip(spacing_m, 100.0, 1000.0))
        if not self.model_loaded:
            return {"available": False, "reason": "Model not loaded — run scripts/03_train_model.py"}

        dlat = spacing_m / 111_320.0
        dlon = spacing_m / (111_320.0 * math.cos(math.radians(latitude)))
        n = int(radius_km * 1000 // spacing_m)
        r2 = (radius_km * 1000) ** 2
        grid = [(latitude + i * dlat, longitude + j * dlon)
                for i in range(-n, n + 1) for j in range(-n, n + 1)
                if (i * spacing_m) ** 2 + (j * spacing_m) ** 2 <= r2]
        if len(grid) > MAX_SURFACE_CELLS:
            # Return the same graceful shape as every other failure here; this
            # used to raise, which surfaced as an opaque 500.
            return {
                "available": False,
                "reason": (f"{len(grid)} cells requested (max {MAX_SURFACE_CELLS}) — "
                           f"increase spacing_m or reduce radius_km"),
            }

        try:
            terrain = await asyncio.to_thread(self.terrain_service.sample, grid)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"DEM sampling failed for district surface: {e}")
            return {"available": False, "reason": f"DEM unavailable: {e}"}
        cells = [(p, t) for p, t in zip(grid, terrain) if t is not None]
        if not cells:
            return {"available": False, "reason": "DEM tiles unavailable for this district"}

        sat_task = asyncio.create_task(self._satellite(latitude, longitude, as_of))
        raw, weather, temporal, sources = await asyncio.to_thread(
            self._raw_features, latitude, longitude, None, as_of)
        s1_stats, cnn2d_score, sat_meta = await sat_task
        self._apply_satellite(raw, sources, s1_stats)
        if as_of is not None and not (temporal.get('has_real_history') and temporal.get('rainfall_observed')):
            return {"available": False, **self._mode(as_of),
                    "reason": f"no archived weather could be read for {as_of.isoformat()} — try again shortly"}
        features = self._vectorize([raw])
        slopes = np.array([t["slope_deg"] for _, t in cells])
        batch = np.repeat(features, len(cells), axis=0)
        # Per cell: its own DEM slope and elevation; vegetation, relief, weather
        # and Sentinel-1 are the district centre's.
        if self._col('slope_angle_deg') is not None:
            batch[:, self._col('slope_angle_deg')] = slopes
        if self._col('elevation_m') is not None:
            batch[:, self._col('elevation_m')] = [t["elevation_m"] for _, t in cells]

        # Same equal-weight ensemble as predict(), one member row per cell.
        members = self._tabular_batch(batch)
        attn = self._attention_batch(batch, temporal)
        if attn is not None:
            members['attention_lstm'] = attn
        if cnn2d_score is not None:
            members['cnn2d'] = np.full(len(cells), cnn2d_score)
        if not members:
            return {"available": False, "reason": "no ensemble members loaded"}
        scores = np.mean(np.vstack(list(members.values())), axis=0)

        spread = float(scores.max() - scores.min())
        uniform = spread < 0.02          # < 2 points on the 0-100 scale
        if uniform:
            # splitting a flat surface would paint arbitrary "high" zones
            zones = np.full(len(cells), "moderate", dtype=object)
        else:
            zones = np.array(["low", "moderate", "high"], dtype=object)[_natural_breaks3(scores)]

        out_cells = [{
            "lat": round(lat, 5), "lon": round(lon, 5),
            "score": round(float(scores[i]), 4), "level": self._level(scores[i]),
            "zone": str(zones[i]),
            "slope_deg": round(t["slope_deg"], 1), "elevation_m": round(t["elevation_m"]),
        } for i, ((lat, lon), t) in enumerate(cells)]

        zone_stats = {}
        for z in ("high", "moderate", "low"):
            idx = np.flatnonzero(zones == z)
            if idx.size == 0:
                continue
            s = scores[idx]
            zone_stats[z] = {
                "cells": int(idx.size),
                "share": round(idx.size / len(cells), 3),
                "min": round(float(s.min()), 4),
                "max": round(float(s.max()), 4),
                "mean": round(float(s.mean()), 4),
                "mean_slope_deg": round(float(slopes[idx].mean()), 1),
            }

        median = float(np.median(scores))
        mod_idx = np.flatnonzero(zones == "moderate")
        pool = mod_idx if mod_idx.size else np.arange(len(cells))
        moderate_i = int(pool[np.argmin(np.abs(scores[pool] - median))])

        return {
            "available": True,
            **self._mode(as_of),
            "center": {"latitude": latitude, "longitude": longitude},
            "radius_km": radius_km,
            "spacing_m": spacing_m,
            "cell_deg": {"lat": dlat, "lon": dlon},
            "cell_count": len(cells),
            "skipped_cells": len(grid) - len(cells),
            "cells": out_cells,
            "stats": {
                "min": round(float(scores.min()), 4),
                "max": round(float(scores.max()), 4),
                "mean": round(float(scores.mean()), 4),
                "median": round(median, 4),
                "spread": round(spread, 4),
                "uniform": uniform,
            },
            "zones": zone_stats,
            "hotspots": {
                "highest": out_cells[int(np.argmax(scores))],
                "moderate": out_cells[moderate_i],
                "lowest": out_cells[int(np.argmin(scores))],
            },
            "members": sorted(members.keys()),
            "context": {
                "latitude": latitude,
                "longitude": longitude,
                "weather": self._weather_snapshot(weather),
                "rainfall_7d_sum_mm": temporal['rainfall_7d_sum'],
                "narrative": self._temporal_narrative(temporal),
                "satellite": {"available": sat_meta.get("available"), "model": sat_meta.get("model")},
            },
            "terrain": {
                "source": "AWS Terrain Tiles DEM",
                "resolution_m": round(self.terrain_service.resolution_m(latitude)),
            },
            "timestamp": datetime.now().isoformat(),
        }

    @staticmethod
    def _read_json_file(path: Path) -> Dict:
        import json
        if not path.exists():
            return {}
        try:
            return json.loads(path.read_text(encoding='utf-8'))
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Could not read {path.name}: {e}")
            return {}

    # --------------------------------------------------- live risk refresh
    RISK_REFRESH_MAX_CONCURRENT_BLOCKS = 6

    async def _off_loop(self, fn, *args):
        return await asyncio.get_running_loop().run_in_executor(self._refresh_pool, fn, *args)

    async def _score_in_blocks(self, points: List[Dict], block_deg: float):
        """
        Ensemble score for each {lat, lon, slope} point, reading live
        weather/precursors/seismic ONCE per `block_deg` block and sharing it
        with every point inside (as district_surface() does per district) —
        one read per point would be thousands of API calls. Only the slope
        column varies per point; see config for the measured block-size error.

        Returns (scores, n_blocks, n_failed). scores[i] is {'risk', 'rf', 'cnn',
        'rain_24h', 'rain_7d', 'members'} (the rainfall is the block's shared
        live read), or None when that point's block had no live read — including
        WeatherService's synthetic fallback, which must never be scored as if
        it were observed calm weather.
        """
        blocks: Dict[tuple, List[int]] = {}
        for i, p in enumerate(points):
            key = (math.floor(p['lat'] / block_deg), math.floor(p['lon'] / block_deg))
            blocks.setdefault(key, []).append(i)
        block_idx = list(blocks.values())
        centres = [(sum(points[i]['lat'] for i in idx) / len(idx),
                    sum(points[i]['lon'] for i in idx) / len(idx)) for idx in block_idx]
        await self.prefetch_seismic(centres)
        # Each whole block — live read AND ensemble inference — runs on the
        # refresh pool, whose size caps concurrency. The inference used to run
        # on the event loop: ~35 ms/block idle, but under CPU pressure torch's
        # OpenMP team made it ~1.8 s/block, and 231 blocks froze the server for
        # minutes (asyncio on Windows then closed the listening socket).
        results = await asyncio.gather(*(
            self._off_loop(self._score_block_arrays, c[0], c[1],
                           np.array([points[i]['slope'] for i in idx], dtype=float))
            for c, idx in zip(centres, block_idx)
        ))
        scores: List[Optional[Dict]] = [None] * len(points)
        for idx, r in zip(block_idx, results):
            if r is None:
                continue
            rf, cnn = r['rf'], r['cnn']
            for k, i in enumerate(idx):
                scores[i] = {
                    'risk': round(float(r['risk'][k]), 4),
                    'rf': round(float(rf[k]), 4) if rf is not None else None,
                    'cnn': round(float(cnn[k]), 4) if cnn is not None else None,
                    'rain_24h': r['rain_24h'], 'rain_7d': r['rain_7d'], 'members': r['members'],
                }
        return scores, len(block_idx), sum(r is None for r in results)

    async def prefetch_seismic(self, centres: List[tuple]) -> None:
        """One regional USGS query for every block centre of a scan (not one per block)."""
        today = datetime.now(timezone.utc).strftime('%Y-%m-%d')
        await self._off_loop(self.seismic_service.prefetch_points, centres, today)

    def _score_block_arrays(self, clat: float, clon: float, slopes: np.ndarray,
                            elevs: Optional[np.ndarray] = None,
                            reliefs: Optional[np.ndarray] = None) -> Optional[Dict]:
        """
        The ensemble for many points under ONE live read at (clat, clon):
        weather, the precursor window, seismicity, vegetation and Sentinel-1 are
        the block's; slope, elevation and relief are each point's own (when
        given). Vegetation and Sentinel-1 come from the cache only — the
        background prefetch (district_monitor) keeps it filled — so a scan never
        waits on the slow MODIS / Copernicus services; an uncached block uses
        the training medians and says so in the logs.
        Returns {'risk', 'rf', 'cnn' (arrays), 'rain_24h', 'rain_7d', 'members',
        'observed_at', 'site'} or None when there was no live weather read.
        """
        # current conditions + the daily window in one Open-Meteo request
        self.weather_service.prefetch_live(clat, clon, config.TEMPORAL_WINDOW_DAYS)
        try:
            raw, weather, temporal, sources = self._raw_features(clat, clon, None, None, None, True)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"live block ({clat:.2f},{clon:.2f}) read failed: {e}")
            return None
        if not temporal.get('rainfall_observed'):
            logger.warning(f"live block ({clat:.2f},{clon:.2f}): no live weather (fallback)")
            return None
        self._apply_satellite(raw, sources, site_data.satellite_block(self.satellite_service, clat, clon,
                                                                      cached_only=True))
        features = self._vectorize([raw])
        batch = np.repeat(features, len(slopes), axis=0)
        for name, arr in (('slope_angle_deg', slopes), ('elevation_m', elevs), ('relief_m', reliefs)):
            j = self._col(name)
            if j is not None and arr is not None:
                a = np.asarray(arr, dtype=float)
                keep = ~np.isnan(a)              # a point without a DEM value keeps the block's
                batch[keep, j] = a[keep]
        # One forward pass at a time: the members keep per-call state
        # (e.g. last_attention) and parallel passes only contend for cores.
        with self._infer_lock:
            members = self._tabular_batch(batch)
            attn = self._attention_batch(batch, temporal)
        if attn is not None:
            members['attention_lstm'] = attn
        if not members:
            return None
        return {
            'risk': np.mean(np.vstack(list(members.values())), axis=0),
            'rf': members.get('rf'), 'cnn': members.get('cnn'),
            'rain_24h': round(float(raw['rainfall_mm']), 1),
            'rain_7d': round(float(raw['rainfall_7d_sum']), 1),
            'members': sorted(members),
            'observed_at': weather.get('observed_at'),
            'site': {k: sources[k]['status'] for k in ('vegetation', 'satellite')},
        }

    async def regenerate_risk_grid(self, block_deg: Optional[float] = None) -> Dict:
        """
        Rescore data/raw/risk_grid.json in place against CURRENT conditions.
        It backs the Live Inspector's spatial prior, not the map pins (those
        are the district lattice — services/district_monitor.py).

        The lattice and each cell's slope are reused from the file: terrain is
        static, and a region-wide fine-DEM mosaic needs ~10k tiles (far past
        TerrainService's 36-tile cap). NOTE the shipped slopes are coarse
        terrain classes (8/14/22-28/40 deg), not measurements.

        A block with no live read keeps its cells' previous values rather than
        dropping them (which would shrink the lattice for every later run);
        each rescored cell carries its own `scored_at`.
        """
        if not self.model_loaded:
            return {"available": False, "reason": "Model not loaded — run scripts/03_train_model.py"}

        block_deg = float(block_deg or config.RISK_GRID_BLOCK_DEG)
        doc = await self._off_loop(self._read_json_file, Path(config.RISK_GRID_PATH))
        cells = list(doc.get('cells') or [])
        scorable = [i for i, c in enumerate(cells)
                    if c.get('lat') is not None and c.get('lon') is not None
                    and c.get('slope') is not None]
        if not scorable:
            return {"available": False, "reason": f"no base lattice in {config.RISK_GRID_PATH}"}

        points = [{'lat': float(cells[i]['lat']), 'lon': float(cells[i]['lon']),
                   'slope': float(cells[i]['slope'])} for i in scorable]
        scored_at = datetime.now(timezone.utc).isoformat()
        scores, n_blocks, failed = await self._score_in_blocks(points, block_deg)

        rescored = 0
        for i, s in zip(scorable, scores):
            if s is None:
                continue
            c = cells[i]
            cells[i] = {
                **c,
                'rf': s['rf'] if s['rf'] is not None else c.get('rf'),
                'cnn': s['cnn'] if s['cnn'] is not None else c.get('cnn'),
                'risk': s['risk'],
                'scored_at': scored_at,
            }
            rescored += 1
        if rescored == 0:
            return {"available": False,
                    "reason": f"all {failed} blocks failed their live read — grid left untouched"}

        await self._off_loop(self._write_json_atomic, Path(config.RISK_GRID_PATH), {
            **doc, "generated_at": scored_at, "block_deg": block_deg, "cells": cells,
        })
        # routes' nearest-cell index rebuilds off data_processor's object identity.
        data_processor.invalidate('risk_grid')
        fresh = [(i, s) for i, s in zip(scorable, scores) if s is not None]
        await asyncio.to_thread(
            risk_store.record_grid, cells, [i for i, _ in fresh],
            score=[s['risk'] for _, s in fresh],
            rain24=[s['rain_24h'] for _, s in fresh], rain7d=[s['rain_7d'] for _, s in fresh],
            scanned_at=scored_at, blocks=n_blocks - failed, blocks_failed=failed,
            members=sorted({m for _, s in fresh for m in s['members']}),
        )
        return {"available": True, "cells": rescored, "blocks": n_blocks - failed,
                "blocks_failed": failed, "generated_at": scored_at}

    @staticmethod
    def _write_json_atomic(path: Path, payload: Dict) -> None:
        import json
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + '.tmp')
        tmp.write_text(json.dumps(payload), encoding='utf-8')
        tmp.replace(path)  # atomic rename — readers never see a half-written file

    def get_model_status(self) -> Dict:
        return {
            'model_loaded': self.model_loaded,
            'models_available': {
                'rf': self.rf is not None,
                'pinn': self.pinn is not None,
                'cnn': self.cnn is not None,
                'rnn': self.rnn is not None,
                'cnn2d': self.cnn2d is not None,
                'attention_lstm': self.tempnet is not None,
                'forecast_net': self.forecastnet is not None,
            },
            'forecast': {
                'available': self.forecastnet is not None,
                'leads': [L for L in getattr(config, 'FORECAST_LEADS', [])
                          if L <= self.forecast_max_lead] if self.forecastnet else [],
                'max_lead_days': self.forecast_max_lead if self.forecastnet else None,
                'window': self.forecast_seq_shape,
            },
            # Served from config so the frontend can mirror the backend's scale
            # instead of hardcoding its own copy.
            'risk_bands': risk_bands_payload(),
            'architecture': {
                'pinn': 'additive residual blocks + softmax head + infinite-slope FS penalty',
                'cnn': 'Conv1D stack + Bahdanau attention pooling + residual + softmax',
                'rnn': 'BiLSTM + Bahdanau attention over timesteps + residual + softmax',
                'attention_lstm': 'Conv1D → BiLSTM → Bahdanau additive attention → additive static fusion → softmax',
                'cnn2d': 'Conv2D over Sentinel-1 VV/VH patch',
            },
            'sequence_window': self.seq_shape,
            'cnn2d_source': 'trained' if self.cnn2d is not None else 'heuristic-fallback',
            'feature_count': len(self.feature_names),
            'feature_names': self.feature_names,
            'static_feature_names': self.static_feature_names,
            'device': str(self.device),
            'satellite': self.satellite_service.status(),
            'schema_version': self.schema_version,
            'model_version': self.model_version,
        }
