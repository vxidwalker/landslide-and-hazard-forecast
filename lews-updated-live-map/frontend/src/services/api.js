import axios from 'axios';

const API_BASE = process.env.REACT_APP_API_URL || 'http://localhost:8000/api/v1';

const api = axios.create({
  baseURL: API_BASE,
  timeout: 45000,
  headers: { 'Content-Type': 'application/json' },
});

/**
 * Turn axios failures into an Error carrying the backend's own detail string.
 * Without this every caller surfaced the useless "Request failed with status
 * code 500" (or nothing at all, for the several call sites that had no catch).
 */
export class ApiError extends Error {
  constructor(message, { status = null, url = null, cause = null } = {}) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.url = url;
    this.cause = cause;
  }
}

api.interceptors.response.use(
  (res) => res,
  (error) => {
    const url = error?.config?.url || '';
    const status = error?.response?.status ?? null;
    const detail = error?.response?.data?.detail;
    let message;
    if (detail) {
      message = typeof detail === 'string' ? detail : JSON.stringify(detail);
    } else if (error?.code === 'ECONNABORTED') {
      message = 'The request timed out.';
    } else if (!error?.response) {
      message = 'Cannot reach the backend — is it running?';
    } else {
      message = `Request failed (HTTP ${status}).`;
    }
    return Promise.reject(new ApiError(message, { status, url, cause: error }));
  },
);

/** Unwrap { status, data } envelopes from FastAPI */
const unwrap = (res) => {
  const body = res?.data;
  if (body && typeof body === 'object' && 'data' in body) return body.data;
  return body;
};

/**
 * Finite number or null — never NaN, never a string.
 *
 * `Number(null)` and `Number('')` are 0, so an absent field must be rejected
 * before the conversion; otherwise a missing rainfall reading becomes a
 * confident 0 mm.
 */
const num = (v) => {
  if (v === null || v === undefined || v === '') return null;
  const n = Number(v);
  return Number.isFinite(n) ? n : null;
};

// ============================================================ Dashboard
export const getDashboardSummary = async () => {
  const res = await api.get('/dashboard/summary');
  const d = unwrap(res) || {};
  return {
    // Live district-lattice sites the map monitors, NOT "zones at high risk".
    // Counts stay null when unknown: a 0 would read as a real reading.
    monitored_points: num(d.monitored_points),
    scored_points: num(d.scored_points),
    point_bands: d.point_bands || null,       // band split over every scanned point
    districts_in_alert: num(d.districts_in_alert),
    active_alerts: d.active_alerts ?? 0,
    total_historical_events: num(d.total_historical_events),
    total_landslides: num(d.total_landslides),
    // null when training has not written metrics.json. It used to be a
    // hardcoded 94.2 on the server side.
    model_accuracy: num(d.model_accuracy),
    model_auc: num(d.model_auc),
    model_f1: num(d.model_f1),
    model_metrics_available: !!d.model_metrics_available,
    model_trained_at: d.model_trained_at || null,
    model_loaded: d.model_loaded ?? false,
    last_updated: d.last_update || d.last_updated || new Date().toISOString(),
  };
};

/** Real held-out metrics from the last training run. */
export const getModelMetrics = async () => {
  const d = unwrap(await api.get('/models/metrics')) || {};
  return { available: !!d.available, ...d };
};

// ============================================================ Prediction
/**
 * Each district's riskiest / moderate / safest live point, riskiest first —
 * from a scan of every lat/long of every district, repeated every 2 h.
 * These used to be the recorded landslide inventory's lat/longs.
 */
export const getHighRiskAreas = async () => {
  const res = await api.get('/predict/high-risk-areas', { params: { limit: 2000 } });
  const d = unwrap(res);
  const list = Array.isArray(d) ? d : d?.areas || [];
  return list
    .map((a, i) => {
      const lat = num(a.lat ?? a.latitude);
      const lon = num(a.lon ?? a.longitude);
      return {
        ...a,
        id: a.id ?? `area-${i}`,
        name: a.name || a.title || a.location || `Site ${i + 1}`,
        lat,
        lon,
        // No default level: an unscored site has no risk, not LOW or HIGH.
        risk: a.risk || a.risk_level || null,
        probability: num(a.probability ?? a.ensemble_score),
        rainfall_24h: num(a.rain_24h ?? a.rainfall_24h ?? a.contributing_factors?.rainfall_mm),
        source: a.source,
      };
    })
    // Drop anything without usable coordinates. Several components called
    // `a.lat.toFixed(2)` directly and crashed the page on an undefined lat.
    .filter((a) => a.lat !== null && a.lon !== null);
};

/** Normalise a backend predict `data` block into the shape the UI renders. */
const normalizePrediction = (d = {}, lat, lon) => {
  const score = num(d.ensemble_score ?? d.probability) ?? 0;
  const factorsRaw = d.contributing_factors || d.factors || {};
  // Factors are passed through as plain values.
  //
  // This used to wrap every factor as `{ value, weight: 0.2, contribution:
  // 'medium' }` — a constant. The UI rendered those constants as a "Feature
  // Contributions" bar chart, so every bar was the same length and the same
  // colour regardless of the actual input. It looked like model attribution and
  // was pure decoration. Real per-feature attribution would have to come from
  // the backend (e.g. RF feature_importances_ or SHAP); until it does, the UI
  // shows the values only.
  const factors = {};
  Object.entries(factorsRaw).forEach(([key, val]) => {
    factors[key] = (val && typeof val === 'object' && 'value' in val)
      ? { value: num(val.value) }
      : { value: num(val) };
  });
  return {
    risk_level: d.risk_level || 'UNKNOWN',
    probability: score,
    ensemble_score: score,
    factors,
    contributing_factors: factorsRaw,
    individual_predictions: d.individual_predictions || {},
    satellite: d.satellite || { available: false },
    weather_snapshot: d.weather_snapshot || null,
    temporal_precursors: d.temporal_precursors || null,
    recommendation: d.recommendation || d.message || null,
    lat: num(d.latitude) ?? num(lat),
    lon: num(d.longitude) ?? num(lon),
    alert_dispatched: d.alert_dispatched || null,
    terrain: d.terrain || null,
    featureSchema: d.feature_schema || null,
    timestamp: d.timestamp,
    error: d.error || null,
    // 'live' | 'replay'; `asOf` is the date the inputs describe (YYYY-MM-DD).
    mode: d.mode || 'live',
    asOf: d.as_of || null,
    // Per input category (rainfall, soil_moisture, seismic, temporal, weather,
    // vegetation, terrain, satellite): {status, source, detail, reason, values}.
    inputs: d.inputs || null,
    raw: d,
  };
};

/**
 * `fineTerrain`: score this exact point's DEM slope (~30 m) rather than the
 * ~18 km risk-grid cell's — needed to tell nearby points apart.
 * `context` ({ lat, lon }): where weather/precursors are read — pass the
 * district centre so the score matches that district's risk surface.
 * `asOf` ('YYYY-MM-DD', a past date): replay — score the conditions as of the
 * end of that day from archived inputs instead of live ones.
 */
export const predictLocation = async (lat, lon, { fineTerrain = false, context = null, timeout, asOf = null } = {}) => {
  const res = await api.post('/predict/location', {
    latitude: Number(lat),
    longitude: Number(lon),
    ...(fineTerrain && { fine_terrain: true }),
    ...(fineTerrain && context && {
      context_latitude: Number(context.lat),
      context_longitude: Number(context.lon),
    }),
    ...(asOf && { as_of: asOf }),
  }, { timeout: timeout || (asOf ? 90000 : 45000) });   // archive reads are slower
  return normalizePrediction(unwrap(res) || {}, lat, lon);
};

/** Ensemble scored on a grid across a district, split into highest/moderate/lowest zones. */
export const getDistrictSurface = async (lat, lon, radiusKm = 5, spacingM = 300, { asOf = null } = {}) => {
  const res = await api.post('/predict/district-surface', {
    latitude: Number(lat),
    longitude: Number(lon),
    radius_km: Number(radiusKm),
    spacing_m: Number(spacingM),
    ...(asOf && { as_of: asOf }),
  }, { timeout: 90000 });   // cold start fetches weather + Sentinel-1 per block
  return unwrap(res) || { available: false, reason: 'empty response' };
};

/**
 * Recorded NER landslides to replay, deadliest first. `in_training` marks the
 * events the model was trained on (replaying those is in-sample).
 */
export const getReplayEvents = async ({ limit = 200, unseenOnly = false } = {}) => {
  const d = unwrap(await api.get('/predict/replay-events', {
    params: { limit, ...(unseenOnly && { unseen_only: true }) },
  })) || {};
  return {
    events: d.events || [],
    total: d.total ?? 0,
    inTraining: d.in_training ?? 0,
    minDate: d.min_date || '2000-01-01',
    note: d.note || '',
  };
};

export const predictUserLocation = async (lat, lon, userId) => {
  const res = await api.post('/predict/user-location', {
    latitude: Number(lat),
    longitude: Number(lon),
    user_id: userId || undefined,
  });
  return normalizePrediction(unwrap(res) || {}, lat, lon);
};

export const getModelStatus = async () => unwrap(await api.get('/models/status')) || {};

// ============================================================ Live districts
/**
 * Per-district live summary: riskiest / moderate / safest point (with change
 * since the last scan), stats, 48 h history, `stale`, alert state; plus the
 * scan cadence (`next_scan_at`, `refresh_s`), `alerting` and `auto_dispatch`.
 */
export const getDistrictLive = async (state = null) => {
  const d = unwrap(await api.get('/districts/live', { params: state ? { state } : {} })) || {};
  return { available: !!d.available, districts: [], alerting: [], stale_districts: [], ...d };
};

/** Start a live rescan (alert mode included) of every district, or one state's. */
export const refreshDistrictLive = async (state = null) =>
  unwrap(await api.post('/districts/live/refresh', null, { params: state ? { state } : {} })) || {};

/** NER state -> district hierarchy for the globe drill-down. */
export const getRegions = async () => {
  const d = unwrap(await api.get('/geo/regions')) || {};
  return {
    states: d.states || [],
    stateCount: d.state_count ?? (d.states || []).length,
    totalDistricts: d.total_districts ?? 0,
    defaultRadiusKm: d.default_radius_km ?? 5,
  };
};

/**
 * Forward risk curve: P(landslide in L days) for each trained lead time.
 * With `asOf`: the curve as issued at the end of that past day, plus
 * `observedAfter` — the rain that actually fell on the following days.
 */
export const getForecast = async (lat, lon, { asOf = null } = {}) => {
  const d = unwrap(await api.post('/predict/forecast', {
    latitude: Number(lat), longitude: Number(lon),
    ...(asOf && { as_of: asOf }),
  }, { timeout: asOf ? 90000 : 45000 })) || {};
  return {
    available: !!d.available,
    reason: d.reason || null,
    architecture: d.architecture || null,
    horizon: d.horizon || [],
    peak: d.peak || null,
    rising: !!d.rising,
    driver: d.driver || null,
    narrative: d.narrative || '',
    observed: d.observed || {},
    weatherOutlook: d.weather_outlook || [],
    observedAfter: d.observed_after || [],
    windowDays: d.window_days ?? 7,
    mode: d.mode || 'live',
    asOf: d.as_of || null,
    raw: d,
  };
};

// ============================================================ Risk database
/** Size, coverage and retention of the risk index database. */
export const getRiskDbStatus = async () => unwrap(await api.get('/risk-db/status')) || { available: false };

/** Stored scans, newest first. `layer`: 'district' | 'grid' | null (both). */
export const getRiskDbScans = async ({ layer = null, limit = 100 } = {}) => {
  const d = unwrap(await api.get('/risk-db/scans', { params: { limit, ...(layer && { layer }) } })) || {};
  return d.scans || [];
};

/** Every stored risk index of the stored point nearest to (lat, lon): per scan and per day. */
export const getPointHistory = async (lat, lon, { layer = 'district', days = 30 } = {}) =>
  unwrap(await api.get('/risk-db/point', { params: { lat: Number(lat), lon: Number(lon), layer, days } }))
  || { available: false, reason: 'empty response' };

/** One district's stored per-scan stats. */
export const getDistrictHistory = async (state, district, days = 30) =>
  unwrap(await api.get('/risk-db/district', { params: { state, district, days } }))
  || { available: false, reason: 'empty response' };

const query = (params) => {
  const q = new URLSearchParams(Object.entries(params).filter(([, v]) => v));
  const s = q.toString();
  return s ? `?${s}` : '';
};

/** Download URL: every point's score in one scan (CSV). */
export const riskDbScanCsvUrl = (scanId, { state = null, district = null } = {}) =>
  `${API_BASE}/risk-db/scans/${encodeURIComponent(scanId)}/export.csv${query({ state, district })}`;

/** Download URL: every point's peak / low / last score on one UTC day (CSV). */
export const riskDbDailyCsvUrl = (day, { state = null, district = null } = {}) =>
  `${API_BASE}/risk-db/daily/${encodeURIComponent(day)}/export.csv${query({ state, district })}`;
export const getSatelliteStatus = async () => unwrap(await api.get('/satellite/status')) || {};

// ============================================================ Weather
export const getCurrentWeather = async (lat = 26.14, lon = 91.74) => {
  const res = await api.get('/weather/current', { params: { lat, lon } });
  const d = unwrap(res) || {};
  return {
    location: d.location || `${Number(lat).toFixed(2)}°N, ${Number(lon).toFixed(2)}°E`,
    lat: num(lat),
    lon: num(lon),
    temp: num(d.temperature ?? d.temp),
    humidity: num(d.humidity),
    rainfall: num(d.precipitation ?? d.rainfall) ?? 0,
    rainfall_24h: num(d.rainfall_24h) ?? 0,
    // Open-Meteo returns wind in km/h.
    wind_speed_kmh: num(d.wind_speed),
    condition: d.condition || d.weather || d.description || '—',
    pressure: num(d.pressure),
    // No `feels_like` key: none of the providers in use supply an apparent
    // temperature here, and aliasing it to the dry-bulb temperature made the UI
    // display the same number twice under two different labels.
    source: d.source || 'api',
    raw: d,
  };
};

export const getWeatherForecast = async (lat = 26.14, lon = 91.74, days = 7) => {
  const res = await api.get('/weather/forecast', { params: { lat, lon, days } });
  const d = unwrap(res);
  const list = Array.isArray(d) ? d : d?.forecast || d?.daily || [];
  const dayNames = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat'];
  return list.map((item, i) => {
    const dateStr = item.date || item.time;
    // `new Date('2026-09-23')` parses as UTC midnight but `.getDay()` reads the
    // LOCAL day, so the weekday label was off by one west of UTC. Parsing the
    // Y-M-D parts explicitly builds a local-midnight date instead.
    let date = null;
    if (typeof dateStr === 'string') {
      const m = dateStr.match(/^(\d{4})-(\d{2})-(\d{2})/);
      date = m ? new Date(Number(m[1]), Number(m[2]) - 1, Number(m[3])) : new Date(dateStr);
      if (Number.isNaN(date.getTime())) date = null;
    }
    const mm = num(item.rain ?? item.precipitation ?? item.precipitation_sum) ?? 0;
    let icon = 'cloud';
    if (mm > 20) icon = 'storm';
    else if (mm > 5) icon = 'rain';
    else if ((num(item.temperature_max ?? item.high) ?? 30) > 32) icon = 'sun';
    return {
      key: dateStr || `d${i}`,
      date: dateStr || null,
      day: date ? dayNames[date.getDay()] : `D${i + 1}`,
      high: num(item.temperature_max ?? item.high),
      low: num(item.temperature_min ?? item.low),
      // Millimetres, the unit Open-Meteo actually returns.
      //
      // This used to be `Math.min(100, Math.round(mm * 3))` and was rendered as
      // "N% rain" — so 34 mm displayed as a 100% chance of rain. Open-Meteo's
      // daily block carries no probability-of-precipitation field at all, so
      // there was nothing to derive a percentage from.
      precip_mm: mm,
      condition: item.condition || '',
      icon,
      raw: item,
    };
  });
};

// ============================================================ Alerts
export const getAlerts = async () => {
  const res = await api.get('/alerts');
  const d = unwrap(res);
  const list = Array.isArray(d) ? d : d?.alerts || [];
  return list.map((a, i) => ({
    ...a,
    id: a.id ?? `alert-${i}`,
    level: a.level || a.risk_level || 'MODERATE',
    title: a.title || a.message || 'Alert',
    location: a.location || 'NER',
    // Absolute ISO timestamp; the UI derives the relative label with timeAgo().
    // The backend used to store the literal string 'just now', so every alert
    // claimed to be seconds old no matter how stale.
    timestamp: a.timestamp || null,
    status: a.status || 'active',
    // Removed from the dashboard feed by the user (still in the log).
    dismissed: !!a.dismissed,
  }));
};

export const getAlertStatus = async () => unwrap(await api.get('/alerts/status')) || {};

export const acknowledgeAlert = async (id) =>
  unwrap(await api.post(`/alerts/${encodeURIComponent(id)}/acknowledge`));

/** Remove an alert from the dashboard feed (kept in the Alert Hub log). */
export const dismissAlert = async (id) =>
  unwrap(await api.post(`/alerts/${encodeURIComponent(id)}/dismiss`));

/** Undo a dismiss: put the alert back in the feed. */
export const restoreAlert = async (id) =>
  unwrap(await api.post(`/alerts/${encodeURIComponent(id)}/restore`));

/** Put every removed alert back in the feed; resolves to { restored: n }. */
export const restoreDismissedAlerts = async () =>
  unwrap(await api.post('/alerts/restore-dismissed')) || { restored: 0 };

export const triggerAlert = async (payload) => {
  const body = {
    message: payload.message || payload.title || 'Landslide alert',
    risk_level: payload.level || payload.risk_level || 'HIGH',
    // Both channel flags are forwarded. `include_sms` was dropped entirely, so
    // unchecking SMS in the dispatch form did nothing.
    include_call: payload.include_call ?? !!payload.channels?.voice,
    include_sms: payload.include_sms ?? (payload.channels?.sms !== false),
    location: payload.location || null,
    latitude: num(payload.latitude ?? payload.lat),
    longitude: num(payload.longitude ?? payload.lon),
  };
  const d = unwrap(await api.post('/alerts/trigger', body)) || {};
  return { sent: !!d.sent, mode: d.mode || 'unknown', dispatch: d.dispatch || {}, alert: d.alert || null };
};

// ============================================================ Field reports
export const submitFieldReport = async (form) => {
  const body = {
    location: form.location,
    description: form.description,
    severity: form.severity || 'MODERATE',
    latitude: num(form.lat ?? form.latitude),
    longitude: num(form.lon ?? form.longitude),
  };
  return unwrap(await api.post('/reports', body));
};

export const getFieldReports = async () => {
  const d = unwrap(await api.get('/reports'));
  return Array.isArray(d) ? d : [];
};

// ============================================================ Settings
export const getSettings = async () => unwrap(await api.get('/settings')) || {};
export const saveSettings = async (patch) => unwrap(await api.patch('/settings', patch)) || {};

// ============================================================ Routing
export const checkConnectivity = async (lat, lon) => {
  const res = await api.get('/routing/connectivity', {
    params: { lat: Number(lat), lon: Number(lon) },
  });
  const d = unwrap(res) || {};
  return {
    // Default false, not true: an empty response meant "no corridor found", and
    // defaulting to `connected: true` showed a green CONNECTED badge for it.
    connected: d.connected ?? false,
    nearest_road_km: num(d.nearest_road_km ?? d.distance_km),
    nearest_town: d.nearest_town ?? null,
    nearest_town_km: num(d.nearest_town_km),
    nearest_corridor: d.nearest_corridor ?? null,
    status: d.status || (d.connected ? 'open' : 'isolated'),
    nearby_corridors: d.nearby_corridors || [],
    raw: d,
  };
};

/** Live NER corridor list with real statuses (id/name/status only by default). */
export const getCorridors = async (includeGeometry = false) => {
  const d = unwrap(await api.get('/routing/corridors', {
    params: { include_geometry: includeGeometry },
  })) || {};
  return d.corridors || [];
};

/** Best safe route from start -> end. Returns { summary, distance_km, geojson, ... } */
export const getBestRoute = async (start, end) => {
  const res = await api.post('/routing/shortest-path', {
    start_lat: Number(start.lat),
    start_lon: Number(start.lon),
    end_lat: Number(end.lat),
    end_lon: Number(end.lon),
  });
  const d = unwrap(res) || {};
  return {
    provider: d.provider || 'unknown',
    connected: d.connected ?? false,
    summary: d.summary || 'Route computed',
    distance_km: d.distance_km ?? null,
    corridor_used: d.corridor_used || null,
    geojson: d.geojson || null,
    raw: d,
  };
};

// ============================================================ Geo context
export const getLiveContext = async (lat, lon, radiusKm = 30) => {
  const res = await api.get('/geo/live-context', {
    params: { lat: Number(lat), lon: Number(lon), radius_km: Number(radiusKm) },
  });
  return unwrap(res) || {};
};

/**
 * The Sentinel-1 image the CNN-2D scores at a point (its exact 64x64 input),
 * the CNN-2D score and the acquisition record (satellite, scene ID, when it
 * was acquired, pass footprint, when LEWS fetched it, ESA catalogue link).
 */
export const getSatelliteSnapshot = async (lat, lon, { asOf = null, signal } = {}) => {
  const res = await api.get('/satellite/snapshot', {
    params: { lat: Number(lat), lon: Number(lon), ...(asOf && { as_of: asOf }) },
    timeout: 90000,        // a fresh Copernicus fetch can take a while
    signal,
  });
  return unwrap(res) || {};
};

// ============================================================ Catalog fatality-risk model (2nd map tab)
// A separate XGBoost model trained on the NASA Global Landslide Catalog:
// P(a reported landslide is fatal | place, month, trigger, setting[, size]).
const catalogParams = (s) => ({
  track: s.track,
  month: Number(s.month),
  trigger: s.trigger,
  setting: s.setting,
  ...(s.track === 'post' && { size: s.size }),
});

export const getCatalogModelStatus = async () => unwrap(await api.get('/catalog-model/status'));

export const getCatalogRiskGrid = async (scenario, { signal } = {}) =>
  unwrap(await api.get('/catalog-model/grid', { params: catalogParams(scenario), signal }));

export const getCatalogRiskPoint = async (lat, lon, scenario, { signal } = {}) =>
  unwrap(await api.get('/catalog-model/point', {
    params: { lat: Number(lat), lon: Number(lon), ...catalogParams(scenario) },
    signal,
  }));

// ============================================================ Regional time series + seasonal forecast
// dataset: 'global' (2-degree catalogue regions) | 'ner' (north-eastern India states).
// Live inputs: NASA POWER, Open-Meteo, OpenWeather.
export const getRegionalStatus = async () => unwrap(await api.get('/regional/status'));

export const getRegionalPoint = async (lat, lon, dataset = 'global', { signal } = {}) =>
  unwrap(await api.get('/regional/point', {
    params: { lat: Number(lat), lon: Number(lon), dataset },
    timeout: 60000,          // a cold region fetches NASA POWER tiles, Open-Meteo and OpenWeather
    signal,
  }));

export const getRegionalLiveMap = async (dataset = 'global', { refresh = false, signal } = {}) =>
  unwrap(await api.get('/regional/live-map', { params: { dataset, ...(refresh && { refresh: true }) }, signal }));

// ============================================================ SDMA directory + rerouted calls
// Every "call" rings the configured alert phone (Twilio) and announces which
// SDMA / number it was meant for: LEWS never dials an authority itself.
export const getSdmaDirectory = async () => unwrap(await api.get('/sdma/directory'));

export const getSdmaForPoint = async (lat, lon, { signal } = {}) =>
  unwrap(await api.get('/sdma/for-point', { params: { lat: Number(lat), lon: Number(lon) }, signal }));

export const callSdma = async (payload) => unwrap(await api.post('/sdma/call', payload, { timeout: 60000 }));

// Live risk field: the riskiest scanned point per ~5 km cell, latest ensemble
// score + percentile rank among every point of the scan.
export const getLiveField = async (cell = 0.05) =>
  unwrap(await api.get('/districts/live/field', { params: { cell }, timeout: 60000 }));

// Recorded NE-India landslides (GSI field-validated inventory + NASA catalogue): GeoJSON.
export const getRecordedLandslides = async () => {
  const res = await api.get('/geo/recorded-landslides', { timeout: 60000 });
  return res?.data || { type: 'FeatureCollection', features: [] };
};

export const getCorridorsGeoJSON = async () => {
  const res = await api.get('/geo/corridors-geojson');
  return res?.data || { type: 'FeatureCollection', features: [] };
};

export default api;
