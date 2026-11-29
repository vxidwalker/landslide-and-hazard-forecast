# Landslide Early Warning System (LEWS) — North Eastern Region, India

On-demand landslide-risk prediction at a user's GPS position (or any map click) for
the NER states (Arunachal, Assam, Manipur, Meghalaya, Mizoram, Nagaland, Sikkim,
Tripura). Shows risk on a live interactive map, suggests a safe evacuation route,
pulls live weather + Sentinel-1 SAR context, and can fire a Twilio SMS/voice alert.

---

## What runs where

| Layer | Stack |
|---|---|
| Backend | FastAPI + Uvicorn · PyTorch (PINN / CNN-1D / LSTM / CNN-2D) · scikit-learn RandomForest · httpx |
| Frontend | React 18 · react-map-gl / MapLibre GL · Tailwind (dark neon theme) · Axios · Recharts · framer-motion |
| Live data | Open-Meteo (weather, keyless) · OpenWeather 2.5 (condition text) · Copernicus CDSE Sentinel-1 · ISRO Bhuvan routing · Twilio |

The frontend **never** calls OpenWeather / CDSE / Twilio directly — every external
call goes through the backend, which owns all keys and degrades gracefully when a
key is missing (mock / keyless fallback, never a crash).

---

## ML ensemble

14 tabular features, identical in training and inference (`config.TEMPORAL_FEATURE_COLS`):
the original 9 same-day features, plus 5 **precursor / time-series** features engineered
from a trailing 7-day window — this is what lets the model flag a day that looks calm on
its own but sits at the end of a week of rising rainfall, soil saturation, a thermal
anomaly, or nearby seismic activity (the "Nepal case": no rain *today*, but the slope was
already primed).

```
# same-day snapshot (original 9)
rainfall_mm, slope_angle_deg, soil_saturation, vegetation_cover,
earthquake_activity, proximity_to_water,
soil_type_gravel, soil_type_sand, soil_type_silt

# 7-day precursor / time-series (new 5)
rainfall_7d_sum, rainfall_trend, soil_moisture_trend, temp_spike_c, earthquake_7d_count
```

### Time-series precursor pipeline

- `WeatherService.get_historical_window()` — the precursor window, with a **3-tier source
  chain** so no single provider outage or quota stalls a prediction:

  | Tier | Source | Covers | Why |
  |---|---|---|---|
  | 1 | Open-Meteo **forecast** API + `past_days` | last ≤92 days | **Near-real-time** (no ERA5 reanalysis lag) and on a *separate quota pool* from the archive endpoint — live inference keeps working even when a bulk archive job has burned its budget. Preferred for "today". |
  | 2 | Open-Meteo **archive** API (ERA5) | any date | Required for the 2007-2017 training events. Rate-limits hard under bulk load (429s). |
  | 3 | OpenWeather current-conditions **synthesis** | today only | Last resort. Flat single-observation series marked `source='openweather-synth'`; keeps a live prediction alive instead of returning `[]`. |

  All tiers return the same daily shape: precipitation, temp max/min, soil-moisture
  (0-7cm & 7-28cm). Returns `[]` only if every tier fails; never raises.

  > OpenWeather's *historical* endpoint (One Call 3.0 `timemachine`) returns **401** on a
  > free key — it needs the paid "One Call by Call" subscription. So OpenWeather cannot
  > supply real per-day history here; tier 3 is a synthesis, not a measurement, and is
  > labelled as such in the data.
- `SeismicService` (`app/services/seismic.py`) — USGS earthquake catalogue (keyless):
  quake count + max magnitude near the point in the prior 30 days — the real "tectonic
  movement" signal, replacing the old constant default.
- `app/services/temporal_features.py` — shared math (rainfall accumulation, trend slope,
  soil-moisture delta, thermal spike, quake count) used identically by training and
  live inference, so the two never drift apart.
- `scripts/05_build_temporal_dataset.py` — builds `data/processed/temporal_dataset.csv`
  from the real **665-event NER landslide inventory** (2007-2017, real lat/lon/date):
  for every event, fetch its 7-day precursor window (label=1); for every event, also
  synthesize a matched **negative** at the *same location* with the date shifted 90-270
  days (clear of any other known event there), run through the identical feature
  pipeline (label=0). Same terrain, different temporal signal — exactly the contrast a
  same-day snapshot model misses. Results are cached in `temporal_cache.json` so re-runs
  or a bigger `--limit` don't re-fetch. Run it once before training:
  ```bash
  py -3.13 scripts/05_build_temporal_dataset.py --limit 250   # up to 665
  ```
- `model_training.py` loads `temporal_dataset.csv` as a 4th training source, then
  **SMOTE**-balances the training split only (test stays real/imbalanced) before
  fitting RF/PINN/CNN/RNN. Legacy sources (Kaggle, unified, NER) have no real date
  history, so their 5 precursor columns are neutral-filled (0), never fabricated.
- At inference, `/predict/location` runs the same 7-day window + USGS query live and
  returns a `temporal_precursors` block with the raw series, trend numbers, and an
  auto-generated narrative (e.g. *"40 mm rain over the trailing week (falling,
  -0.8 mm/day); soil moisture declining"*) — shown on the Map and Predict pages.

| Model | Input | Architecture |
|---|---|---|
| RandomForest | 14 features | primary tabular classifier, `class_weight='balanced'` |
| PINN | 14 features | **additive residual blocks → softmax head**, + infinite-slope factor-of-safety physics penalty |
| CNN-1D | 14 features | **Conv1D stack → Bahdanau attention pooling → residual → softmax** |
| LSTM | reshaped features | **BiLSTM → Bahdanau attention over timesteps → residual → softmax** |
| **Attention-LSTM** | **7 days × 5 daily vars + 14 static** | **Conv1D → BiLSTM → Bahdanau additive attention → additive static fusion → residual → softmax**. The real time-series member — see below |
| CNN-2D | Sentinel-1 (VV,VH) 64×64 patch | Conv2D; **only when a patch is available**; falls back to a patch-statistics heuristic if untrained |

### Shared building blocks (`model_training.py`)

- **`BahdanauAttention`** — additive attention: `score_t = vᵀ·tanh(W·h_t + U·s)`, `α = softmax(score)`,
  `context = Σ α_t·h_t`. Query and keys combine *additively* inside a tanh (not a dot product),
  and the returned `α` is surfaced in the API for explainability.
- **`AdditiveResidualBlock`** — `h ← h + F(h)`. The skip path carries the hidden state forward
  unchanged so each block only learns a correction; keeps gradients healthy and makes each
  block's contribution additive and inspectable.
- **`SoftmaxHead`** — 2-class softmax, exposing `P(landslide)` as a scalar.

### The Attention-LSTM (`TemporalAttentionNet`)

This is the model that actually reads the precursor window **day by day** — unlike the old
"reshape the flat feature vector into a fake sequence" trick, each timestep is a real calendar day:

```
seq (B, 7, 5)            # per day: precipitation, soil_moisture, soil_moisture_deep, temp_max, temp_min
  → Conv1D over the time axis        # local patterns: multi-day rainfall bursts
  → BiLSTM                           # ordered accumulation
  → Bahdanau additive attention      # WHICH day carried the signal  → α (7 weights, softmax)
  → + projected static features      # hidden ADDITIVE fusion with the 14 tabular features
  → additive residual blocks
  → 2-class softmax
```

**What it learned** (mean attention across the test set, trained on 250 real NER events +
250 matched negatives):

```
d-6=0.071  d-5=0.096  d-4=0.137  d-3=0.178  d-2=0.202  d-1=0.190  d-0=0.125
```

The model independently concluded that the **1-3 days *before* the event carry more predictive
weight than the event day itself** (d-2 peaks at 20.2%, d-0 only 12.5%) — i.e. it learned the
antecedent-rainfall/soil-saturation mechanism from data. That is precisely the "quiet day, primed
slope" case a same-day snapshot model structurally cannot see.

Per-request the API returns the live α vector with dates, so the UI can say *"43% of the temporal
signal came from d-0 (2026-09-17)"* and highlight that bar. Shown on both the Map and Predict pages.

> **Honest note:** the Attention-LSTM scores **Acc 0.80 / F1 0.80 / AUC 0.90** on its 100-row real
> test split — deliberately *not* the RF's 0.98, because its task is far harder (same location,
> same terrain, distinguishing event-window from quiet-window on weather dynamics alone). Training
> loss goes near zero on 400 rows, so it is over-parameterised for the current dataset size;
> scaling `scripts/05_build_temporal_dataset.py --limit` toward the full 665 events is the single
> highest-value next step.

Inference: build features from live weather + `risk_grid` slope proxy + safe
defaults → run tabular nets → try `SatelliteService.get_patch(lat,lon)` (hard
~12 s timeout) → **equal-weight average of whatever models are present**. No
satellite patch ⇒ `cnn2d` is simply omitted and the remaining members are
averaged (auto-renormalised).

### Risk bands (5-tier, score 0-100)

| Score | Level | Colour |
|---|---|---|
| 0–40 | `LOW` | green |
| 41–60 | `MODERATE` | blue |
| 61–89 | `HIGH` | yellow |
| 90–95 | `SEVERE` | orange |
| 95+ | `CRITICAL` | red |

Single source of truth: `RISK_BANDS` in `frontend/src/utils/helpers.js`, mirrored by
`PredictionService.RISK_BANDS`. Twilio auto-alerts fire only on `SEVERE`/`CRITICAL`.

### Forecasting — prediction, not just detection

`ForecastAttentionNet` answers **"will this become dangerous?"**, not just "is it dangerous now?".
It reuses the Conv1D → BiLSTM → Bahdanau spine and adds a learned **lead-time embedding**, fused
additively: `context + static_projection + lead_embedding`.

`scripts/06_build_forecast_dataset.py` builds the training set: for a real event at date *D* it emits
one sample per lead *L* whose window **ends L days before D**, labelled 1 — "given only what was
observable L days early, an event followed". All leads are sliced from a single 14-day fetch per
event, so it costs the same API budget as the nowcast set while producing 6× the rows (3000).

**Result — it sees further ahead than it sees today:**

| Lead | Accuracy | F1 | AUC |
|---|---|---|---|
| 0d (today) | 0.890 | 0.891 | 0.937 |
| **+1d** | 0.940 | 0.941 | **0.982** |
| **+2d** | 0.940 | 0.940 | **0.988** |
| +3d | 0.920 | 0.920 | 0.978 |
| +5d | 0.890 | 0.884 | 0.968 |
| +7d | 0.860 | 0.857 | 0.940 |

That is the Nepal case answered with evidence: the precursor spike carries *more* predictive signal a
few days out than the event day's own readings do. `POST /api/v1/predict/forecast` returns the forward
curve plus which observed day drove it.

> The Open-Meteo forward outlook is returned as display context only — it is deliberately **not** fed
> to the model, which was trained on observed windows and would otherwise see an untrained input
> distribution.

### Globe view (`/globe`)

MapLibre GL **v5** globe projection with terrarium DEM 3D terrain, auto-rotation, and
`fill-extrusion` columns whose height encodes risk. `GET /api/v1/geo/regions` serves a
hand-authored 9-state / 130-district NER hierarchy (HQ town, lat/lon, ~5 km footprint, composed
address) — no geocoding API dependency at demo time. Pick a state → district table → click to fly
the globe in and tilt into 3D. Missing `model.pkg` ⇒ API returns `risk_level: "UNKNOWN"` with a
clear message and never crashes (weather + map still work).

**Basemaps.** Satellite imagery for the globe and state view; from district zoom (~9.5) the globe
dissolves into **OpenStreetMap in 3D** (OpenFreeMap vector tiles, openstreetmap.org Carto colours):
DEM terrain, hillshade, contours, the full road network with casings, names and highway shields,
extruded buildings, named POIs with icons, peaks with heights, house numbers and places. The
district detail map uses the same OSM 3D style.

### Live district scan (every lat/long, every 2 h) + alert mode

The live map no longer scores the recorded landslide inventory's lat/longs (past event locations).
`services/district_monitor.py` scores **every lat/long of every district** and shows, per district,
only its **riskiest, moderate and safest** point:

* **Points** — a 0.01° (~1.1 km) grid over the real state polygons plus every district HQ:
  **239,206 points, 209–7,810 per district**. A point belongs to the district whose HQ is nearest
  *within its state* (the hierarchy has HQ points, not boundaries, so district extents are
  approximate).
* **Terrain** — DEM slope/elevation per point (AWS Terrain Tiles z12, ~34 m), sampled once
  (~3.5 min) into `data/processed/district_grid.npz`.
* **Live inputs** — weather, the 7-day precursor window and seismic activity, read once per
  0.25° block (476 blocks): **one** Open-Meteo request per block (current + hourly + daily) and
  **one** regional USGS query per scan. Blocks whose read fails are retried once.
* **Members** — RF, PINN, CNN-1D, RNN and the attention LSTM. The Sentinel-1 CNN-2D is left out of
  the bulk scan (one CDSE request per block); `/predict/location` still runs it for one point, and
  the globe runs it at each district's riskiest point.
* **Hotspots** — riskiest = max, safest = min, moderate = nearest the district median; each carries
  its change and how far it moved since the previous scan, and every district keeps a 48 h
  history (max / median / min per scan).
* **Cadence** — its own loop every `DISTRICT_REFRESH_S` (**2 h**), timed from the last full scan on
  disk (a restart doesn't rescan early; a failed scan retries after 10 min). A full scan takes
  ~1.5–4 min. Also on demand per state ("Scan live") / everywhere ("Rescore all live").
* **Staleness** — a score older than `DISTRICT_STALE_AFTER_S` (3 h) is flagged `stale` everywhere
  (faded dots, STALE labels, a banner) and can't be picked as a hotspot while fresh scores exist.
  A block whose live read failed keeps its previous score *and* timestamp — never a fake refresh.
* **Budget** — ~6.6k Open-Meteo calls/day at 2 h (+ ~0.9k for the 3-hourly risk grid) against a
  ~10k/day free limit; 12 USGS calls/day; no OpenWeather calls from the scan.

A district's live score is its **riskiest point**. **Alert mode**: after each scan, a district whose
freshly scored riskiest point is `SEVERE`/`CRITICAL` raises an alert — alert log entry
(`source: district_live`), WebSocket push, pulsing ring + banner on the globe, and **one
consolidated phone dispatch per refresh** via Twilio when `AUTO_ALERT_ON_HIGH_RISK` and the
Settings "auto alerts" toggle are on (voice when "voice alerts" is on or any district is
CRITICAL). A district re-notifies only when it escalates, or every `DISTRICT_ALERT_REPEAT_S` (6 h)
while it stays in alert; it clears silently when its peak drops back. Districts whose blocks all
failed their live read keep their previous state.

> **Data note:** the bundled Kaggle source alone is synthetic/near-separable (RF hit
> ~100% test accuracy on it in isolation). Folding in the real 665-event NER inventory's
> time-series precursor features + matched synthetic negatives (see below) made the
> problem meaningfully harder — current RF test metrics: **Acc 0.985 / Prec 0.979 /
> Rec 0.991 / F1 0.985 / AUC 0.998** on a real, un-balanced test split. Scale up
> `scripts/05_build_temporal_dataset.py --limit` toward the full 665 events for an even
> more realistic signal before treating the score as calibrated.

---

## Prerequisites

* **Python 3.13** (`py -3.13` on Windows / `python3.13` on Linux-macOS).
  Python 3.14 has **no wheels** for torch/numpy/pandas yet — use 3.13.
* **Node.js 18+** (tested on Node 24).
* No virtualenv is used — dependencies install into the global 3.13 interpreter.

---

## Backend — setup & run

```bash
cd backend

# 1. dependencies (global install, ~250 MB for torch CPU)
py -3.13 -m pip install --upgrade pip
py -3.13 -m pip install -r requirements.txt        # Linux/macOS: python3.13 -m pip ...

# 2. environment
copy .env.example .env        # then edit .env  (cp on Linux/macOS)

# 3. (recommended) build the time-series precursor dataset -> data/processed/temporal_dataset.csv
#    real NER events (2007-2017) + matched synthetic negatives, via free Open-Meteo/USGS APIs
py -3.13 scripts/05_build_temporal_dataset.py --limit 250     # up to 665

# 4. train the ensemble  ->  writes data/models/model.pkg (folds in the temporal dataset + SMOTE)
py -3.13 scripts/03_train_model.py

# 4. run the API
py -3.13 -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### `backend/.env` keys

| Key | Needed for | Missing ⇒ |
|---|---|---|
| `CDSE_CLIENT_ID` / `CDSE_CLIENT_SECRET` | Sentinel-1 patches | satellite path skipped, tabular-only |
| `OPENWEATHER_API_KEY` | weather `condition` text + tier-3 emergency window synthesis | Open-Meteo still gives all numbers. (Free keys cannot access OpenWeather historical data — that endpoint 401s.) |
| `TWILIO_ACCOUNT_SID` / `TWILIO_AUTH_TOKEN` / `TWILIO_PHONE_NUMBER` / `ALERT_PHONE_NUMBER` | real SMS/voice | alert service runs in **mock log** mode |
| `BHUVAN_API_TOKEN` | Bhuvan routing | corridor-heuristic route from `corridors.geojson` |
| `SATELLITE_ENABLED` | set `false` to skip the ~12 s CDSE round-trip during inference | default `true` |
| `AUTO_ALERT_ON_HIGH_RISK` | auto-fire Twilio on HIGH from `/predict/user-location` | default `true` |

### Health checks

```bash
curl http://localhost:8000/health
curl http://localhost:8000/api/v1/models/status
curl http://localhost:8000/api/v1/dashboard/summary
curl -X POST http://localhost:8000/api/v1/predict/location \
     -H "Content-Type: application/json" -d "{\"latitude\":25.57,\"longitude\":91.88}"
```

---

## Frontend — setup & run

```bash
cd frontend
copy .env.example .env      # REACT_APP_API_URL etc. — must live in frontend/ root, NOT src/
npm install
npm start                   # http://localhost:3000
```

---

## API contract (prefix `/api/v1`)

```
GET  /health
GET  /api/v1/dashboard/summary
POST /api/v1/predict/location            {latitude, longitude}
POST /api/v1/predict/user-location       {latitude, longitude, user_id?}   (auto-alert on SEVERE/CRITICAL)
GET  /api/v1/predict/high-risk-areas     each district's riskiest / moderate / safest live point
POST /api/v1/predict/high-risk-areas/refresh   synchronous full live rescan (districts + grid)
GET  /api/v1/districts/live?state        per-district summary: 3 live points (+change), stats,
                                         48 h history, stale flags, alert state, next_scan_at
GET  /api/v1/districts/live/hotspots?state&district
GET  /api/v1/districts/live/points?state&district   every scanned lat/long of one district
POST /api/v1/districts/live/refresh?state      background live rescan, alert mode included
GET  /api/v1/weather/current?lat&lon
GET  /api/v1/weather/forecast?lat&lon&days
GET  /api/v1/routing/connectivity?lat&lon
POST /api/v1/routing/shortest-path       {start_lat,start_lon,end_lat,end_lon}
POST /api/v1/routing/best-route          (alias of the above)
GET  /api/v1/geo/live-context?lat&lon&radius_km
GET  /api/v1/geo/corridors-geojson
GET  /api/v1/alerts
GET  /api/v1/alerts/status
POST /api/v1/alerts/trigger              {message, risk_level, include_call, location?, latitude?, longitude?}
GET  /api/v1/models/status
GET  /api/v1/satellite/status
GET  /api/v1/satellite/patch-meta?lat&lon
WS   /ws
```

`/predict/location` response `data`:

```jsonc
{
  "latitude": 25.57, "longitude": 91.88,
  "risk_level": "MEDIUM",
  "ensemble_score": 0.6326,
  "individual_predictions": { "pinn":0.99,"cnn":0.70,"rnn":0.12,"rf":0.94,"cnn2d":0.41 },
  "contributing_factors": { "rainfall_mm":..., "slope_angle_deg":..., "rainfall_7d_sum":..., ... },
  "temporal_precursors": {
    "window_days": 7, "rainfall_7d_sum_mm": 40.1, "rainfall_trend_mm_per_day": -0.84,
    "soil_moisture_trend": -0.022, "temp_spike_c": 1.77,
    "earthquake_7d_count": 0, "earthquake_max_magnitude": 1.5,
    "rainfall_series": [13.4,6.1,3.5,1.8,5.7,2.2,7.4],
    "narrative": "Precursor signal: 40 mm rain over the trailing week (falling, -0.8 mm/day); ..."
  },
  "satellite": { "available": true, "sensor": "Sentinel-1", "cached": false,
                 "model": "patch-statistics-heuristic", "scene_id": "S1D_IW_GRDH_...", "bbox": [...] },
  "weather_snapshot": { "temp":24.4, "humidity":73, "rainfall_24h":6.8, "condition":"Light rain", "source":"open-meteo" },
  "recommendation": "Elevated hazard. Limit non-essential travel ...",
  "timestamp": "..."
}
```

Everything is wrapped as `{ "status": "success", "data": {...}, "timestamp": "..." }`.

---

## Offline: train CNN-2D on real Sentinel-1 patches (optional)

1. Pre-fetch patches into `backend/data/satellite_cache/train/` as `(2,H,W)` `.npy`
   arrays (VV, VH in `[0,1]`).
2. Add `backend/data/satellite_cache/train/manifest.json`:
   `[{"npy": "patch_0001.npy", "label": 1}, ...]`
3. Re-run `py -3.13 scripts/03_train_model.py` — `train_cnn2d_if_available()`
   picks it up, trains `SatelliteCNN2D`, and saves it into `model.pkg`.
   `/api/v1/models/status` will then report `cnn2d_source: "trained"`.

---

## Demo click-path (works end-to-end)

1. Start backend, then frontend. Open **http://localhost:3000** → **Map** page (NER).
2. Click **“Use my location”** → browser GPS → map flies to you, crosshair pin drops.
   (GPS denied? drag the pin, click the map, or type coords on the Predict page.)
3. Click **“Assess risk”** → backend runs RF + PINN + CNN-1D + LSTM, pulls live
   Open-Meteo weather, tries a Sentinel-1 patch (+CNN-2D). Right panel shows:
   risk badge + gauge, per-model breakdown, Sentinel-1 status, live-weather strip,
   recommendation. A risk-coloured dot marks the assessed point.
4. Click **“Best safe route”** → routes to the nearest serviced town via Bhuvan
   (or the NER corridor heuristic); a dashed cyan polyline is drawn on the map.
5. Click **“Send alert”** → confirm dialog → `POST /alerts/trigger` → real Twilio
   SMS (+ voice on HIGH) to `ALERT_PHONE_NUMBER`, or a mock toast if Twilio isn't
   configured. The alert is added to the Alerts page.
6. Click anywhere else on the map and repeat from step 3.

---

## License

MIT
