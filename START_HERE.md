# LEWS project: everything in one folder

This folder was copied on 28 Nov 2026 from `Downloads\lews-fixed-clean-no-leakage (1)`. The original folder is unchanged and still exists. The two copies do not sync, so pick one to keep working in.

## What's here

| Folder | Contents |
|---|---|
| `lews-updated-live-map/backend` | The FastAPI backend: ensemble, catalog fatality model, regional forecast, SDMA directory and calls. Also `data/` (raw, processed, models, caches) and `.env` (Twilio and API keys). |
| `lews-updated-live-map/frontend` | The React app, including `node_modules`. |
| `EDA/` | Exploratory data analysis of every dataset except the raw and cleaned NASA GLC. Contains `LEWS_EDA_report.pdf` / `.html` (the report), `LEWS_EDA.ipynb` (the notebook with outputs) and `build_eda.py` (run `py -3.13 build_eda.py` to rebuild all three from the current data). |
| `source-data/` | The GLC dataset export (Global Landslide Catalog, CSV). The Team Yellow EDA report and Landslide Statistical Report are in the folder root. |
| `dev-tools/scripts/` | Helper scripts written during development. They cover data profiling, API checks and headless-browser screenshots (`cdp_shot.py`, `click_red_dot.py`, `spa_proxy.py`). Most take paths as arguments. |
| `dev-tools/screenshots/` | Screenshots taken to check the map tabs, the live layers and the SDMA alert panel. |
| `dev-tools/test-build-proxy3001/` | A production build used only for those screenshots. It expects the API at `127.0.0.1:3001` through `spa_proxy.py`. It is not the app to run. |

## Run it

**Easiest:** double-click **`Run_LEWS.bat`**. It opens one window for the backend and one for the frontend, waits until both answer, then opens http://localhost:3000 in your browser. Close those two windows to stop the app. The original folder has its own copy of `Run_LEWS.bat`, which starts that folder's code. Only one copy can run at a time, because both use ports 8000 and 3000.

**By hand:**

```powershell
# backend (Python 3.13; plain `python` 3.14 has no packages)
cd lews-updated-live-map\backend
py -3.13 -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000

# frontend (second terminal)
cd lews-updated-live-map\frontend
npm start            # http://localhost:3000
```

**Behaviour on start:**
- Starting the backend runs a full district scan if the last one is more than 2 hours old. It rescans every 2 hours after that.
- Saving a backend `.py` file restarts the server under `--reload`, which stops a scan that is running.

**Twilio:**
- Alert calls use the account in `backend/.env`.
- The trial account has **expired**, so calls and SMS fail until it is upgraded or replaced.
- SDMA "calls" always ring the configured phone. They never dial the authority.

## Rebuild pipelines (run from `backend`)

- **Ensemble training data and model:** `scripts/05` → `06` → `09` → `03`
- **Catalog fatality model** (second map tab): `scripts/10_clean_glc.py` → `11_impute_glc_geo.py` → `12_train_glc_model.py`
- **Regional time series and seasonal forecast:** `scripts/13_build_regional_panels.py` → `14_train_regional_forecast.py`
