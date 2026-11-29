# Landslide and Hazard Forecast

LEWS, the landslide early-warning system built in this project, scores landslide risk for any point in the nine states of north-eastern India from live weather, soil moisture, terrain, vegetation and Sentinel-1 radar. It rescans the whole region (239,206 points) every 2 hours, raises tiered alerts and shows everything on a live dashboard.

Built during the IDEAS – ISI Kolkata internship (21 Sep – 30 Nov 2026) as an extension of an earlier project that had the RNN, the feature extraction and a static risk map. The full write-up is in [`LEWS_Project_Report.pdf`](LEWS_Project_Report.pdf).

## What it does

- **Point prediction:** a six-member ensemble scores any coordinate on live inputs:
  - Random Forest
  - physics-informed network (pore-pressure factor of safety)
  - 1-D CNN with Bahdanau attention pooling
  - BiLSTM with attention
  - Conv1d → BiLSTM → Bahdanau → softmax time-series network
  - Sentinel-1 radar CNN-2D
- **Forecast:** a lead-time-conditioned head estimates the risk 0–7 days ahead.
- **Continuous monitoring:** every lattice point is rescored every 2 hours; each district keeps its riskiest, median and safest point and a 48-hour history.
- **Alerts:** a district reaching HIGH is listed in the live feed with its coordinates. SEVERE and CRITICAL send SMS and voice alerts through Twilio. SDMA contacts are listed for each recorded landslide.
- **Risk Globe:** district-wise live risk on a 3-D globe, with drill-down to a 3-D terrain map.
- **Road connectivity:** the nearest highway corridor and its status, and the safest route between two points. Closed roads are never used.
- **Catalogue fatality model** (XGBoost, NASA Global Landslide Catalog) and a **regional seasonal forecast** (Poisson GLM with rainfall anomalies).
- **Verifiable radar:** the exact Sentinel-1 scene behind a score is shown and checked against ESA's catalogue.

## Repository layout

| Path | Contents |
|---|---|
| `lews-updated-live-map/backend` | FastAPI app (`app/`), numbered pipeline scripts (`scripts/`), datasets and trained models (`data/`) |
| `lews-updated-live-map/frontend` | React 18 dashboard (MapLibre, Recharts, Tailwind) |
| `EDA/` | Exploratory data analysis: notebook, HTML and PDF report, and the script that rebuilds them |
| `source-data/` | GLC dataset export (Global Landslide Catalog, 11,033 rows) |
| Repository root (Team Yellow) | GLC dataset EDA report, Landslide Statistical Report, cleaned GLC CSV, EDA script, notebook and slides |
| `report-figures/` | Figures and dashboard screenshots used in the project report |
| `LEWS_Project_Report.pdf` / `.docx` | Internship project report |
| `LEWS_Internship_Summary.pdf` / `.docx` | Short summary of the internship work |
| `Run_LEWS.bat` | One-click launcher for Windows |

The detailed technical README is [`lews-updated-live-map/Readme.md`](lews-updated-live-map/Readme.md), and the run guide is [`START_HERE.md`](START_HERE.md).

## Run it

Requirements: Python 3.13, Node.js 18+.

```powershell
# 1. backend
cd lews-updated-live-map\backend
py -3.13 -m pip install -r requirements.txt
copy .env.example .env        # then fill in your own API keys
py -3.13 -m uvicorn app.main:app --host 127.0.0.1 --port 8000

# 2. frontend (second terminal)
cd lews-updated-live-map\frontend
npm install
npm start                     # http://localhost:3000
```

On Windows, `Run_LEWS.bat` does both steps and opens the browser.

**Keys:**
- Weather (Open-Meteo), terrain and earthquake data need no key. OpenWeather is optional and only enriches the condition text.
- Sentinel-1 needs a free Copernicus Data Space account (`CDSE_CLIENT_ID` / `CDSE_CLIENT_SECRET`).
- SMS and voice alerts need a Twilio account. Without one, alerts are written to the log.

The trained models are included, so the app runs without retraining. On first start the backend runs a full district scan, which takes about 2 minutes.

## Rebuild the models (from `backend/`)

- **Ensemble:** `scripts/05` → `06` → `09` → `03`
- **Radar CNN-2D:** `scripts/15_build_cnn2d_patches.py` → `16_train_cnn2d.py`
- **Fatality model:** `scripts/10` → `11` → `12`
- **Regional forecast:** `scripts/13` → `14`
