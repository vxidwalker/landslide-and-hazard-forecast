import os
from dotenv import load_dotenv
from pathlib import Path

env_path = Path(__file__).parent.parent.parent / '.env'
load_dotenv(dotenv_path=env_path)


def _clean(v):
    """Treat empty strings and obvious placeholders as 'not configured'."""
    if v is None:
        return None
    v = v.strip()
    if not v or v.lower().startswith('your_') or v.lower().endswith('_here'):
        return None
    return v


class Config:
    # API Keys
    CDSE_CLIENT_ID = _clean(os.getenv('CDSE_CLIENT_ID'))
    CDSE_CLIENT_SECRET = _clean(os.getenv('CDSE_CLIENT_SECRET'))
    OPENWEATHER_API_KEY = _clean(os.getenv('OPENWEATHER_API_KEY'))
    TWILIO_ACCOUNT_SID = _clean(os.getenv('TWILIO_ACCOUNT_SID'))
    TWILIO_AUTH_TOKEN = _clean(os.getenv('TWILIO_AUTH_TOKEN'))
    TWILIO_PHONE_NUMBER = _clean(os.getenv('TWILIO_PHONE_NUMBER'))
    ALERT_PHONE_NUMBER = _clean(os.getenv('ALERT_PHONE_NUMBER'))
    # Optional: hosted TwiML (TwiML Bin) URL for the voice call. Trial accounts
    # CANNOT pass inline TwiML, so a URL is required for a custom message.
    # Falls back to Twilio's public demo TwiML, which works with zero setup.
    TWILIO_TWIML_URL = _clean(os.getenv('TWILIO_TWIML_URL')) or 'http://demo.twilio.com/docs/voice.xml'
    # Optional: for templated SMS once the account is upgraded / configured.
    TWILIO_MESSAGING_SERVICE_SID = _clean(os.getenv('TWILIO_MESSAGING_SERVICE_SID'))
    TWILIO_SMS_CONTENT_SID = _clean(os.getenv('TWILIO_SMS_CONTENT_SID'))

    BHUVAN_API_TOKEN = _clean(os.getenv('BHUVAN_API_TOKEN'))

    # ---- Server ----
    HOST = os.getenv('HOST', '0.0.0.0')
    PORT = int(os.getenv('PORT', 8000))

    # Browsers reject `Access-Control-Allow-Origin: *` together with
    # `allow_credentials=True`, so the origins have to be named explicitly.
    CORS_ORIGINS = [
        o.strip() for o in os.getenv(
            'CORS_ORIGINS',
            'http://localhost:3000,http://127.0.0.1:3000,http://localhost:8000',
        ).split(',') if o.strip()
    ]

    # ---- Feature toggles ----
    # Satellite (Sentinel-1 via CDSE) network calls during inference. Set to
    # 'false' to skip the ~10s satellite round-trip and run tabular-only.
    SATELLITE_ENABLED = os.getenv('SATELLITE_ENABLED', 'true').lower() == 'true'
    SATELLITE_TIMEOUT_S = float(os.getenv('SATELLITE_TIMEOUT_S', 12.0))
    # Auto-fire a Twilio alert when /predict/user-location returns SEVERE/CRITICAL.
    AUTO_ALERT_ON_HIGH_RISK = os.getenv('AUTO_ALERT_ON_HIGH_RISK', 'true').lower() == 'true'
    # Minimum seconds between two auto-dispatched alerts for the same place.
    # Without this a GPS-polling client dials the duty phone on every fix.
    ALERT_COOLDOWN_S = float(os.getenv('ALERT_COOLDOWN_S', 900))
    # Grid size (degrees) used to decide whether two auto-alerts are "the same
    # place" for cooldown purposes. 0.05 deg is ~5.5 km.
    ALERT_COOLDOWN_CELL_DEG = float(os.getenv('ALERT_COOLDOWN_CELL_DEG', 0.05))
    # Periodically rescore every district's lattice sites (with alert mode) and
    # risk_grid.json against live weather/precursor/seismic conditions
    # (DistrictMonitor.refresh_all).
    # Off in tests/CI via env — it makes real outbound HTTP calls.
    RISK_GRID_AUTO_REFRESH = os.getenv('RISK_GRID_AUTO_REFRESH', 'true').lower() == 'true'
    RISK_GRID_REFRESH_S = float(os.getenv('RISK_GRID_REFRESH_S', 3 * 3600))
    # Points in one block share one live weather read. Measured on 120 random
    # grid cells against per-point weather (i.e. /predict/location), Sept 2026:
    #   1.0 deg:  MAE 0.040, 18% in a different risk band
    #   0.5 deg:  MAE 0.034, 18%  (no better than 1.0 — skip it)
    #   0.25 deg: MAE 0.018,  6%
    # (the original static grid: MAE 0.240, 38%). The district lattice drives
    # the map and alert mode, so it gets the accurate 0.25 (~457 reads); the
    # grid only backs the inspector's spatial prior, at 1.0 (90 reads).
    #
    # Quota: each read is ONE Open-Meteo request (current + hourly + daily in a
    # single call, 12 variables -> billed as 1.2 calls) and the seismic input is
    # one regional USGS query per scan. Lattice every 2 h: 457 x 1.2 x 12 =
    # ~6.6k/day; grid every 3 h: ~0.9k/day — ~7.5k of a ~10k/day free limit.
    RISK_GRID_BLOCK_DEG = float(os.getenv('RISK_GRID_BLOCK_DEG', 1.0))

    # ---- Live district scan + alert mode (services/district_monitor.py) ----
    # Every lat/long of every district on a DISTRICT_SITE_SPACING_DEG grid
    # (0.01 deg ~ 1.1 km: ~239k points, 209-7.8k per district), each assigned
    # to the district whose HQ is nearest within its state.
    DISTRICT_SITE_SPACING_DEG = float(os.getenv('DISTRICT_SITE_SPACING_DEG', 0.01))
    DISTRICT_BLOCK_DEG = float(os.getenv('DISTRICT_BLOCK_DEG', 0.25))
    # The whole scan re-runs this often (its own background loop).
    DISTRICT_REFRESH_S = float(os.getenv('DISTRICT_REFRESH_S', 2 * 3600))
    # A score older than this is flagged stale everywhere it is shown.
    DISTRICT_STALE_AFTER_S = float(os.getenv('DISTRICT_STALE_AFTER_S', 1.5 * DISTRICT_REFRESH_S))
    # A district in alert re-notifies only when it escalates, or after this
    # long while it stays in alert.
    DISTRICT_ALERT_REPEAT_S = float(os.getenv('DISTRICT_ALERT_REPEAT_S', 6 * 3600))
    # Torch intra-op threads for inference. Batches here are 1-30 rows, where
    # extra threads buy nothing (35.7 vs 34.0 ms/block idle) and, with the CPU
    # busy, torch's OpenMP team is ~40x slower (1755 vs 43 ms/block).
    TORCH_INFERENCE_THREADS = max(1, int(os.getenv('TORCH_INFERENCE_THREADS', 1)))

    # ---- In-memory cache bounds (these services run for days; caches must not
    #      grow without limit) ----
    WEATHER_CACHE_MAX = int(os.getenv('WEATHER_CACHE_MAX', 2048))
    SEISMIC_CACHE_MAX = int(os.getenv('SEISMIC_CACHE_MAX', 2048))

    # ---- External API endpoints ----
    CDSE_TOKEN_URL = os.getenv(
        'CDSE_TOKEN_URL',
        'https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token',
    )
    CDSE_CATALOGUE_URL = os.getenv(
        'CDSE_CATALOGUE_URL',
        'https://catalogue.dataspace.copernicus.eu/odata/v1/Products',
    )
    CDSE_PROCESS_URL = os.getenv(
        'CDSE_PROCESS_URL',
        'https://sh.dataspace.copernicus.eu/api/v1/process',
    )
    OPENWEATHER_URL = os.getenv('OPENWEATHER_URL', 'https://api.openweathermap.org/data/2.5')
    OPENMETEO_URL = os.getenv('OPENMETEO_URL', 'https://api.open-meteo.com/v1')
    OPENMETEO_ARCHIVE_URL = os.getenv('OPENMETEO_ARCHIVE_URL', 'https://archive-api.open-meteo.com/v1/archive')
    USGS_EARTHQUAKE_URL = os.getenv('USGS_EARTHQUAKE_URL', 'https://earthquake.usgs.gov/fdsnws/event/1/query')
    BHUVAN_ROUTING_URL = os.getenv(
        'BHUVAN_ROUTING_URL',
        'https://bhuvan-app1.nrsc.gov.in/api/routing/curl_routing.php',
    )

    # ---- Temporal precursor pipeline (time-series feature engineering) ----
    # Set true to also diff a pair of Sentinel-1 patches ~7 days apart for a
    # backscatter-change proxy. Off by default: CDSE quota + many more calls.
    SATELLITE_TEMPORAL_ENABLED = os.getenv('SATELLITE_TEMPORAL_ENABLED', 'false').lower() == 'true'
    TEMPORAL_WINDOW_DAYS = int(os.getenv('TEMPORAL_WINDOW_DAYS', 7))
    # NOTE: the seismic window is deliberately longer than the weather window —
    # quakes prime a slope for weeks. The feature is therefore a count over
    # TEMPORAL_EQ_WINDOW_DAYS, not over 7 days; see EXTRA_TEMPORAL_COLS below.
    TEMPORAL_EQ_WINDOW_DAYS = int(os.getenv('TEMPORAL_EQ_WINDOW_DAYS', 30))
    TEMPORAL_EQ_RADIUS_KM = float(os.getenv('TEMPORAL_EQ_RADIUS_KM', 150))
    TEMPORAL_DATASET_PATH = os.getenv(
        'TEMPORAL_DATASET_PATH', str(Path(__file__).parent.parent.parent / 'data' / 'processed' / 'temporal_dataset.csv')
    )
    TEMPORAL_CACHE_PATH = os.getenv(
        'TEMPORAL_CACHE_PATH', str(Path(__file__).parent.parent.parent / 'data' / 'processed' / 'temporal_cache.json')
    )
    # Lead-time labelled forecast dataset (scripts/06_build_forecast_dataset.py)
    FORECAST_DATASET_PATH = os.getenv(
        'FORECAST_DATASET_PATH', str(Path(__file__).parent.parent.parent / 'data' / 'processed' / 'forecast_dataset.csv')
    )
    # Horizons the forecast head is trained on. Kept in one place so the dataset
    # builder (script 06) and inference cannot drift apart.
    FORECAST_LEADS = [
        int(x) for x in os.getenv('FORECAST_LEADS', '0,1,2,3,5,7').split(',') if x.strip()
    ]

    # Paths
    BASE_DIR = Path(__file__).parent.parent.parent
    DATA_DIR = BASE_DIR / 'data'
    RAW_DIR = DATA_DIR / 'raw'
    PROCESSED_DIR = DATA_DIR / 'processed'
    MODEL_DIR = DATA_DIR / 'models'
    CACHE_DIR = DATA_DIR / 'cache'
    SATELLITE_CACHE_DIR = DATA_DIR / 'satellite_cache'
    SATELLITE_CACHE_LIVE_DIR = SATELLITE_CACHE_DIR / 'live'
    SATELLITE_CACHE_TRAIN_DIR = SATELLITE_CACHE_DIR / 'train'

    # NER Bounds (aligned with risk_grid bbox [88.0, 21.9, 97.5, 29.6])
    NER_BOUNDS = {
        'min_lat': float(os.getenv('NER_MIN_LAT', 21.9)),
        'max_lat': float(os.getenv('NER_MAX_LAT', 29.6)),
        'min_lon': float(os.getenv('NER_MIN_LON', 88.0)),
        'max_lon': float(os.getenv('NER_MAX_LON', 97.5)),
    }

    # ---- Primary training / inventory sources (all under data/raw) ----
    UNIFIED_CSV_PATH = os.getenv(
        'UNIFIED_CSV_PATH', str(RAW_DIR / 'landslide_unified.csv')
    )
    NER_LANDSLIDES_CSV_PATH = os.getenv(
        'NER_LANDSLIDES_CSV_PATH', str(RAW_DIR / 'ner_landslides.csv')
    )
    NER_LANDSLIDES_GEOJSON_PATH = os.getenv(
        'NER_LANDSLIDES_GEOJSON_PATH', str(RAW_DIR / 'ner_landslides.geojson')
    )
    KAGGLE_DATA_PATH = os.getenv(
        'KAGGLE_DATA_PATH', str(RAW_DIR / 'kaggle_dataset.csv')
    )
    # Legacy inventory (optional fallback only)
    LANDSLIDE_CSV_PATH = os.getenv(
        'LANDSLIDE_CSV_PATH', str(RAW_DIR / 'landslide_events.csv')
    )

    # ---- Spatial layers (raw) ----
    RISK_GRID_PATH = os.getenv('RISK_GRID_PATH', str(RAW_DIR / 'risk_grid.json'))
    # District grid with DEM slope/elevation per point — static, built once.
    DISTRICT_SITES_PATH = os.getenv('DISTRICT_SITES_PATH', str(PROCESSED_DIR / 'district_grid.npz'))
    # Latest live score of every grid point (arrays aligned with the grid).
    DISTRICT_SCORES_PATH = os.getenv('DISTRICT_SCORES_PATH', str(PROCESSED_DIR / 'district_scores.npz'))
    # Per-district summary: riskiest/moderate/safest points, history, alert state.
    DISTRICT_LIVE_PATH = os.getenv('DISTRICT_LIVE_PATH', str(PROCESSED_DIR / 'district_live.json'))
    SUSCEPTIBILITY_GRID_PATH = os.getenv(
        'SUSCEPTIBILITY_GRID_PATH', str(RAW_DIR / 'susceptibility_grid.geojson')
    )
    CORRIDORS_GEOJSON_PATH = os.getenv(
        'CORRIDORS_GEOJSON_PATH', str(RAW_DIR / 'corridors.geojson')
    )
    NER_BBOX_PATH = os.getenv('NER_BBOX_PATH', str(RAW_DIR / 'ner_bbox.geojson'))
    # Real state polygons (scripts/00_fetch_ner_boundaries.py) and district HQs.
    NER_STATES_GEOJSON_PATH = os.getenv(
        'NER_STATES_GEOJSON_PATH', str(RAW_DIR / 'ner_states.geojson')
    )
    NER_DISTRICTS_PATH = os.getenv('NER_DISTRICTS_PATH', str(RAW_DIR / 'ner_districts.json'))
    NER_NASA_DEM_META_PATH = os.getenv(
        'NER_NASA_DEM_META_PATH', str(RAW_DIR / 'ner_nasa_dem_metadata.json')
    )

    # Outputs (models only — training does not require writing processed CSVs)
    OUTPUT_MODEL_PATH = os.getenv('OUTPUT_MODEL_PATH', str(MODEL_DIR / 'model.pkg'))
    OUTPUT_DATASET_PATH = os.getenv(
        'OUTPUT_DATASET_PATH', str(PROCESSED_DIR / 'training_dataset.csv')
    )
    # Real held-out metrics written by training and read back by /models/metrics
    # and the dashboard. Nothing in the UI may invent an accuracy number.
    MODEL_METRICS_PATH = os.getenv('MODEL_METRICS_PATH', str(MODEL_DIR / 'metrics.json'))
    # Operator-editable runtime settings persisted by /settings.
    SETTINGS_PATH = os.getenv('SETTINGS_PATH', str(PROCESSED_DIR / 'settings.json'))
    # Field reports submitted from the Reports page.
    FIELD_REPORTS_PATH = os.getenv('FIELD_REPORTS_PATH', str(PROCESSED_DIR / 'field_reports.json'))
    # Alert log, so alerts survive a restart and are shared across workers.
    ALERT_LOG_PATH = os.getenv('ALERT_LOG_PATH', str(PROCESSED_DIR / 'alert_log.json'))

    # ---- Risk index database (services/risk_store.py, SQLite) ----
    # Every point's risk index from every scan, plus a per-day rollup and every
    # ad-hoc prediction. Measured cost: ~4.2 MB per full district scan
    # (~239k points) and ~6.3 MB per day for the daily rollup, so the per-scan
    # rows are kept for RISK_DB_SCAN_RETENTION_DAYS and the daily rows for
    # RISK_DB_DAILY_RETENTION_DAYS (0 = keep forever). Scan metadata,
    # per-district stats and predictions are small and are always kept.
    RISK_DB_ENABLED = os.getenv('RISK_DB_ENABLED', 'true').lower() == 'true'
    RISK_DB_PATH = os.getenv('RISK_DB_PATH', str(PROCESSED_DIR / 'risk_index.db'))
    RISK_DB_SCAN_RETENTION_DAYS = float(os.getenv('RISK_DB_SCAN_RETENTION_DAYS', 7))
    RISK_DB_DAILY_RETENTION_DAYS = float(os.getenv('RISK_DB_DAILY_RETENTION_DAYS', 180))

    # ---- Replay (score a past date from archived inputs) ----
    # Earliest date /predict/* accepts as `as_of`. The training windows start
    # in 1999; ERA5 itself goes back much further.
    REPLAY_MIN_DATE = os.getenv('REPLAY_MIN_DATE', '2000-01-01')

    # Feature schema used by the ensemble (schema 6 — every input is real data).
    #
    # Tabular members (PINN / CNN / RNN / RF): the snapshot inputs every training
    # source genuinely has. proximity_to_water and the soil_type one-hots were
    # dropped: they were constants (0.40 / 0) in every live prediction and in the
    # temporal data, with no reliable source to fill them (SoilGrids timed out,
    # OpenStreetMap is too slow per point).
    TRAINING_FEATURE_COLS = [
        'rainfall_mm',           # rain that day (mm) — Open-Meteo / ERA5
        'slope_angle_deg',       # DEM slope at the point (deg)
        'soil_saturation',       # ERA5 0-7 cm soil moisture / porosity
        'vegetation_cover',      # fractional cover from MODIS NDVI (was a constant 0.40)
        'earthquake_activity',   # max USGS magnitude within 150 km, prior 30 days
    ]
    TRAINING_TARGET_COL = 'landslide_occurred'

    # Precursor / time-series features from the rolling window before the date.
    EXTRA_TEMPORAL_COLS = [
        'rainfall_7d_sum',       # cumulative precipitation over the trailing window (mm)
        'rainfall_trend',        # mm/day slope of daily rainfall over the window (rising = precursor)
        'soil_moisture_trend',   # (m3/m3) change in ERA5 soil moisture, last day minus first day
        'temp_spike_c',          # max daily temp minus the window mean (thermal anomaly)
        # Count of M>=2.5 quakes within TEMPORAL_EQ_RADIUS_KM over the PRIOR
        # TEMPORAL_EQ_WINDOW_DAYS (30 by default, NOT 7 — the column name is
        # kept for compatibility with existing model.pkg feature ordering).
        'earthquake_7d_count',
    ]
    # Site inputs from services/site_data.py (and the ERA5 window), filled for
    # training rows by scripts/09_enrich_training_data.py.
    SITE_FEATURE_COLS = [
        'soil_moisture_deep',    # ERA5 7-28 cm soil moisture (m3/m3), last day of the window
        'ndvi',                  # MODIS MOD13Q1 NDVI (latest cloud-free composite ended by the date)
        'elevation_m',           # DEM elevation (m)
        'relief_m',              # DEM elevation range over the point and its 0.01 deg neighbours (m)
        's1_vv_db',              # Sentinel-1 VV backscatter (dB)
        's1_vh_db',              # Sentinel-1 VH backscatter (dB)
        's1_available',          # 1 when a dual-pol Sentinel-1 scene was found, else 0 (values imputed)
    ]
    # Static branch of the attention members: all of the above.
    TEMPORAL_FEATURE_COLS = TRAINING_FEATURE_COLS + EXTRA_TEMPORAL_COLS + SITE_FEATURE_COLS
    # Inputs the old schema-5 package expects that schema 6 no longer computes
    # from data; only fed (as their old constants) if a 5.x model.pkg is restored.
    LEGACY_PLACEHOLDERS = {'proximity_to_water': 0.40, 'soil_type_gravel': 0.0,
                           'soil_type_sand': 0.0, 'soil_type_silt': 0.0}

    # ---- Canonical 5-tier risk scale (score 0-100) ----------------------------
    # THE single source of truth. PredictionService._level, /geo/live-context and
    # frontend/src/utils/helpers.js RISK_BANDS all derive from this list; they
    # used to carry three different scales, so the same cell read CRITICAL on the
    # map and HIGH in the predict panel.
    #   (inclusive upper bound on the 0-100 score, level name, colour)
    RISK_BANDS = [
        (40.0, 'LOW', '#22c55e'),
        (60.0, 'MODERATE', '#3b82f6'),
        (89.0, 'HIGH', '#eab308'),
        (95.0, 'SEVERE', '#f97316'),
        (100.0, 'CRITICAL', '#ef4444'),
    ]
    # Bands that justify paging a real phone.
    ALERT_LEVELS = ('SEVERE', 'CRITICAL')
    # Lowest band at which the live district scan lists a district in the
    # dashboard's alert feed. Bands below ALERT_LEVELS (i.e. HIGH) are
    # feed-only: logged and pushed to the UI, never phoned or texted.
    FEED_ALERT_MIN_LEVEL = os.getenv('FEED_ALERT_MIN_LEVEL', 'HIGH').upper()

    # App
    DEBUG = os.getenv('DEBUG', 'True').lower() == 'true'
    LOG_LEVEL = os.getenv('LOG_LEVEL', 'INFO').upper()


config = Config()
