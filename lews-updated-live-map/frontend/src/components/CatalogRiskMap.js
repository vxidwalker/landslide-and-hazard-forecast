import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import Map, {
  Source, Layer, Marker, NavigationControl, FullscreenControl, ScaleControl, AttributionControl,
} from 'react-map-gl/maplibre';
import 'maplibre-gl/dist/maplibre-gl.css';
import { useSearchParams } from 'react-router-dom';
import {
  FaGlobeAsia, FaSpinner, FaCrosshairs, FaExclamationTriangle, FaChartLine, FaInfoCircle, FaBalanceScale,
  FaSkull, FaCloudShowersHeavy,
} from 'react-icons/fa';
import toast from 'react-hot-toast';
import { MAP_STYLES } from './RiskMap';
import RegionalForecastPanel, { RegionalModelCard } from './RegionalForecastPanel';
import {
  getCatalogModelStatus, getCatalogRiskGrid, getCatalogRiskPoint, getRegionalLiveMap, getRegionalStatus,
} from '../services/api';

/*
 * Second Risk Map tab: the catalog fatality-risk model.
 *
 * A separate XGBoost model trained on the NASA Global Landslide Catalog
 * (2010-2017, chronological test on 2016-2017). For a chosen scenario
 * (month, trigger, setting, and size in the post-event track) every 0.5°
 * cell that has reported landslides is coloured by the probability that a
 * landslide reported there is FATAL. It is not a landslide-occurrence map.
 */

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
const TRACKS = [
  { id: 'pre', label: 'Pre-impact triage', hint: 'Location, month, population, setting, trigger: known before or as an alert comes in' },
  { id: 'post', label: 'Post-event impact', hint: 'Adds landslide size, known only once the slope has failed' },
];
const TIERS = {
  LOW: { label: 'Low', hex: '#22c55e', cls: 'text-neon-green border-neon-green/50 bg-neon-green/10' },
  ELEVATED: { label: 'Elevated', hex: '#f59e0b', cls: 'text-neon-amber border-neon-amber/50 bg-neon-amber/10' },
  HIGH: { label: 'High', hex: '#ef4444', cls: 'text-neon-red border-neon-red/50 bg-neon-red/10' },
};
const VIEWS = [
  { id: 'world', label: 'World', bounds: [[-170, -50], [180, 70]] },
  { id: 'himalaya', label: 'Himalaya / S. Asia', bounds: [[66, 5], [100, 38]] },
  { id: 'ner', label: 'NE India', bounds: [[87.5, 21.5], [97.5, 29.6]] },
  { id: 'ph', label: 'Philippines', bounds: [[115, 4], [128, 21]] },
  { id: 'pnw', label: 'US Pacific NW', bounds: [[-126, 40], [-116, 50]] },
];
const MODEL_LABELS = {
  xgboost: 'XGBoost (this map)',
  logistic_regression: 'Logistic regression',
  location_only_xgboost: 'Location only (lat/lon)',
  prevalence_baseline: 'Prevalence baseline',
};
const FEATURE_LABELS = {
  latitude: 'Latitude', longitude: 'Longitude', month: 'Month', population: 'Population',
  setting: 'Setting', trigger: 'Trigger', size: 'Size',
};
const CELL_SWITCH_ZOOM = 4.5; // dots below, 0.5° squares above

const pretty = (s) => (s == null ? '—' : String(s).replace(/_/g, ' '));
const pct = (p, d = 0) => (p == null || !Number.isFinite(p) ? '—' : `${(p * 100).toFixed(d)}%`);
const num3 = (v) => (v == null ? '—' : Number(v).toFixed(3));
const wrapLon = (x) => ((((x + 180) % 360) + 360) % 360) - 180;
const tierOf = (p, cut) => (p >= cut.high ? 'HIGH' : p >= cut.elevated ? 'ELEVATED' : 'LOW');

/** Strictly ascending colour stops (MapLibre rejects equal/decreasing inputs). */
const colorExpr = (cut) => {
  const raw = [
    [0, '#14532d'], [cut.elevated - 0.002, '#22c55e'], [cut.elevated, '#facc15'],
    [cut.high - 0.002, '#f59e0b'], [cut.high, '#f97316'], [0.5, '#ef4444'], [0.8, '#7f1d1d'],
  ];
  const stops = [];
  raw.forEach(([v, c]) => {
    if (!stops.length || v > stops[stops.length - 2]) stops.push(v, c);
  });
  return ['interpolate', ['linear'], ['get', 'p'], ...stops];
};

/** The same ramp as colorExpr, as a CSS gradient over 0-80 %. */
const legendGradient = (cut) => {
  const at = (v) => `${Math.max(0, Math.min(100, (v / 0.8) * 100)).toFixed(1)}%`;
  return `linear-gradient(90deg, #14532d 0%, #22c55e ${at(cut.elevated - 0.002)}, #facc15 ${at(cut.elevated)}, `
    + `#f59e0b ${at(cut.high - 0.002)}, #f97316 ${at(cut.high)}, #ef4444 ${at(0.5)}, #7f1d1d 100%)`;
};

const readInitial = (sp) => {
  const n = (k) => (sp.get(k) != null && sp.get(k) !== '' ? Number(sp.get(k)) : null);
  const lat = n('lat');
  const lon = n('lon');
  const month = n('month');
  return {
    track: sp.get('track') === 'post' ? 'post' : 'pre',
    month: month >= 1 && month <= 12 ? Math.round(month) : new Date().getMonth() + 1,
    trigger: sp.get('trigger') || 'downpour',
    setting: sp.get('setting') || 'unknown',
    size: sp.get('size') || 'medium',
    layer: sp.get('layer') === 'live' ? 'live' : 'fatality',
    pin: Number.isFinite(lat) && Number.isFinite(lon) && Math.abs(lat) <= 90 ? { lat, lon: wrapLon(lon) } : null,
  };
};

// Live-hazard layer: expected reports this month / expected at normal weather.
const RATIO_COLOR = ['interpolate', ['linear'], ['get', 'ratio'],
  0.25, '#1d4ed8', 0.6, '#60a5fa', 1, '#9ca3af', 1.6, '#f97316', 3, '#dc2626'];
const RATIO_GRADIENT = 'linear-gradient(90deg,#1d4ed8,#60a5fa 25%,#9ca3af 50%,#f97316 75%,#dc2626)';
const REGION_DEG = 2;
const regionSquare = (lat, lon) => {
  const s = Math.floor(lat / REGION_DEG) * REGION_DEG;
  const w = Math.floor(lon / REGION_DEG) * REGION_DEG;
  return {
    type: 'Feature', properties: {},
    geometry: { type: 'Polygon', coordinates: [[[w, s], [w + 2, s], [w + 2, s + 2], [w, s + 2], [w, s]]] },
  };
};

const Select = ({ label, value, onChange, options }) => (
  <label className="flex flex-col gap-1 min-w-0">
    <span className="text-[9px] uppercase tracking-widest text-gray-500 font-mono">{label}</span>
    <select
      value={value}
      onChange={(e) => onChange(e.target.value)}
      className="bg-black/50 border border-white/15 rounded-lg px-2 py-1.5 text-xs text-gray-100 focus:border-neon-cyan outline-none"
    >
      {options.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
    </select>
  </label>
);

const TierBadge = ({ tier }) => {
  if (!tier) {
    return (
      <span className="px-2 py-0.5 rounded-md border text-[10px] font-bold uppercase tracking-wider text-gray-400 border-gray-500/50 bg-white/5">
        No catalog support
      </span>
    );
  }
  const t = TIERS[tier];
  return (
    <span className={`px-2 py-0.5 rounded-md border text-[10px] font-bold uppercase tracking-wider ${t.cls}`}>
      {t.label}
    </span>
  );
};

const CatalogRiskMap = () => {
  const [searchParams, setSearchParams] = useSearchParams();
  const setParamsRef = useRef(setSearchParams);
  setParamsRef.current = setSearchParams;
  const [init] = useState(() => readInitial(searchParams));

  const [status, setStatus] = useState(null);
  const [statusError, setStatusError] = useState(null);
  const [track, setTrack] = useState(init.track);
  const [month, setMonth] = useState(init.month);
  const [trigger, setTrigger] = useState(init.trigger);
  const [setting, setSetting] = useState(init.setting);
  const [size, setSize] = useState(init.size);
  const [grid, setGrid] = useState(null);
  const [gridLoading, setGridLoading] = useState(false);
  const [pin, setPin] = useState(init.pin);
  const [point, setPoint] = useState(null);
  const [pointLoading, setPointLoading] = useState(false);
  const [pointError, setPointError] = useState(null);
  const [panel, setPanel] = useState('assessment');
  const [zoom, setZoom] = useState(init.pin ? 6 : 1.4);
  const [layer, setLayer] = useState(init.layer);           // fatality | live
  const [live, setLive] = useState(null);                   // /regional/live-map (global)
  const [liveError, setLiveError] = useState(null);
  const [regStatus, setRegStatus] = useState(null);         // /regional/status
  const mapRef = useRef(null);

  const trackInfo = status?.tracks?.[track];
  const cut = trackInfo?.threshold;
  const scenario = useMemo(() => ({ track, month, trigger, setting, size }), [track, month, trigger, setting, size]);

  // ---- model card ----------------------------------------------------------
  const [statusTry, setStatusTry] = useState(0);
  useEffect(() => {
    let cancelled = false;
    setStatusError(null);
    getCatalogModelStatus()
      .then((s) => !cancelled && setStatus(s))
      .catch((e) => !cancelled && setStatusError({ message: e.message || 'Catalog model unavailable', code: e.status }));
    return () => { cancelled = true; };
  }, [statusTry]);

  // A URL may name a level this model does not know: fall back to the default.
  const scenarioValid = useMemo(() => {
    if (!trackInfo) return false;
    const has = (key, v) => (trackInfo.options[key] || []).some((o) => o.value === v);
    return has('trigger', trigger) && has('setting', setting) && (track !== 'post' || has('size', size));
  }, [trackInfo, track, trigger, setting, size]);

  useEffect(() => {
    if (!trackInfo || scenarioValid) return;
    const pick = (key, v, dflt) => ((trackInfo.options[key] || []).some((o) => o.value === v) ? v : dflt);
    setTrigger((v) => pick('trigger', v, 'downpour'));
    setSetting((v) => pick('setting', v, 'unknown'));
    if (track === 'post') setSize((v) => pick('size', v, 'medium'));
  }, [trackInfo, scenarioValid, track]);

  // ---- keep the scenario + point in the URL (shareable / demo links) -------
  useEffect(() => {
    const current = new URLSearchParams(window.location.search);
    const next = new URLSearchParams(window.location.search);
    next.set('model', 'catalog');
    next.set('track', track);
    next.set('month', String(month));
    next.set('trigger', trigger);
    next.set('setting', setting);
    if (track === 'post') next.set('size', size); else next.delete('size');
    if (layer === 'live') next.set('layer', 'live'); else next.delete('layer');
    if (pin) {
      next.set('lat', pin.lat.toFixed(4));
      next.set('lon', pin.lon.toFixed(4));
    } else {
      next.delete('lat');
      next.delete('lon');
    }
    if (next.toString() !== current.toString()) setParamsRef.current(next, { replace: true });
  }, [track, month, trigger, setting, size, pin, layer]);

  // ---- regional forecast: model card + live-hazard layer ---------------------
  useEffect(() => {
    getRegionalStatus().then(setRegStatus).catch(() => {});
  }, []);

  useEffect(() => {
    if (layer !== 'live') return undefined;
    let cancelled = false;
    let timer = null;
    const load = () => {
      getRegionalLiveMap('global')
        .then((m) => {
          if (cancelled) return;
          setLive(m);
          setLiveError(null);
          // Poll while the background refresh (NASA POWER tiles + Open-Meteo) runs.
          if (m.status !== 'ready' || m.refreshing) timer = setTimeout(load, 8000);
        })
        .catch((e) => {
          if (cancelled) return;
          setLiveError(e.message);
          timer = setTimeout(load, 15000);
        });
    };
    load();
    return () => { cancelled = true; if (timer) clearTimeout(timer); };
  }, [layer]);

  // ---- grid for the scenario -------------------------------------------------
  useEffect(() => {
    if (!scenarioValid) return undefined;
    const ctl = new AbortController();
    setGridLoading(true);
    getCatalogRiskGrid(scenario, { signal: ctl.signal })
      .then((g) => !ctl.signal.aborted && setGrid(g))
      .catch((e) => !ctl.signal.aborted && toast.error(`Risk grid: ${e.message}`))
      .finally(() => !ctl.signal.aborted && setGridLoading(false));
    return () => ctl.abort();
  }, [scenario, scenarioValid]);

  // ---- point assessment ------------------------------------------------------
  useEffect(() => {
    if (!pin || !scenarioValid) return undefined;
    const ctl = new AbortController();
    setPointLoading(true);
    setPointError(null);
    getCatalogRiskPoint(pin.lat, pin.lon, scenario, { signal: ctl.signal })
      .then((p) => !ctl.signal.aborted && setPoint(p))
      .catch((e) => !ctl.signal.aborted && setPointError(e.message))
      .finally(() => !ctl.signal.aborted && setPointLoading(false));
    return () => ctl.abort();
  }, [pin, scenario, scenarioValid]);

  // ---- map data ----------------------------------------------------------------
  const { cellPolys, cellDots } = useMemo(() => {
    if (!grid) return { cellPolys: null, cellDots: null };
    const h = grid.cell_deg / 2;
    const polys = [];
    const dots = [];
    grid.cells.forEach(([lon, lat, p, n, nf, nk], i) => {
      const props = { id: i, p, n, nf, nk };
      polys.push({
        type: 'Feature', properties: props,
        geometry: { type: 'Polygon', coordinates: [[[lon - h, lat - h], [lon + h, lat - h], [lon + h, lat + h], [lon - h, lat + h], [lon - h, lat - h]]] },
      });
      dots.push({ type: 'Feature', properties: props, geometry: { type: 'Point', coordinates: [lon, lat] } });
    });
    return {
      cellPolys: { type: 'FeatureCollection', features: polys },
      cellDots: { type: 'FeatureCollection', features: dots },
    };
  }, [grid]);

  const fillColor = useMemo(() => (grid ? colorExpr(grid.threshold) : '#64748b'), [grid]);
  const dotLayer = useMemo(() => ({
    id: 'glc-dots', type: 'circle', maxzoom: CELL_SWITCH_ZOOM,
    layout: { 'circle-sort-key': ['get', 'p'] },
    paint: {
      'circle-color': fillColor,
      'circle-radius': ['interpolate', ['linear'], ['zoom'], 1, 2.2, 3, 3.2, CELL_SWITCH_ZOOM, 4.5],
      'circle-opacity': 0.9,
      'circle-stroke-color': '#05070f',
      'circle-stroke-width': 0.4,
    },
  }), [fillColor]);
  const fillLayer = useMemo(() => ({
    id: 'glc-cells', type: 'fill', minzoom: CELL_SWITCH_ZOOM,
    paint: { 'fill-color': fillColor, 'fill-opacity': 0.62 },
  }), [fillColor]);
  const lineLayer = useMemo(() => ({
    id: 'glc-cells-line', type: 'line', minzoom: CELL_SWITCH_ZOOM,
    paint: { 'line-color': '#05070f', 'line-width': 0.6, 'line-opacity': 0.7 },
  }), []);

  const selectedCell = useMemo(() => {
    const c = point?.support?.cell;
    if (!c) return null;
    const [w, s, e, n] = [c.lon_min, c.lat_min, c.lon_min + c.deg, c.lat_min + c.deg];
    return {
      type: 'Feature', properties: {},
      geometry: { type: 'Polygon', coordinates: [[[w, s], [e, s], [e, n], [w, n], [w, s]]] },
    };
  }, [point]);

  const liveSquares = useMemo(() => {
    if (!live?.regions?.length) return null;
    return {
      type: 'FeatureCollection',
      features: live.regions.filter((r) => r.bounds).map((r) => {
        const [w, s, e, n] = r.bounds;
        return {
          type: 'Feature',
          properties: { id: r.id, ratio: r.ratio, expected: r.expected },
          geometry: { type: 'Polygon', coordinates: [[[w, s], [e, s], [e, n], [w, n], [w, s]]] },
        };
      }),
    };
  }, [live]);
  const liveCounts = useMemo(() => {
    const busy = (live?.regions || []).filter((r) => r.expected_normal >= 0.2);
    return { busy: busy.length, wet: busy.filter((r) => r.ratio >= 1.5).length, dry: busy.filter((r) => r.ratio <= 0.67).length };
  }, [live]);
  const regionOutline = useMemo(() => (pin ? regionSquare(pin.lat, pin.lon) : null), [pin]);

  const flyTo = useCallback((bounds) => {
    mapRef.current?.fitBounds(bounds, { padding: 30, duration: 900 });
  }, []);

  const handleClick = useCallback((evt) => {
    const { lng, lat } = evt.lngLat;
    setPin({ lat: Math.max(-89.9, Math.min(89.9, lat)), lon: wrapLon(lng) });
    setPanel('assessment');
  }, []);

  // ---- options for the selectors --------------------------------------------
  const opts = (key) => (trackInfo?.options?.[key] || [])
    .filter((o) => o.value !== 'other')
    .map((o) => ({ value: o.value, label: `${pretty(o.value)} (${o.n})` }));

  if (statusError) {
    const missing = statusError.code === 503; // the model package has not been built
    return (
      <div className="glass-panel p-6 text-sm text-gray-300 space-y-3">
        <div className="flex items-center gap-2 text-neon-amber font-semibold">
          <FaExclamationTriangle /> {missing ? 'Catalog fatality-risk model not built' : 'Could not reach the catalog model'}
        </div>
        <p className="text-gray-400">{statusError.message}</p>
        {missing ? (
          <p className="text-[11px] text-gray-500 font-mono">
            Build it with: py -3.13 scripts/10_clean_glc.py → 11_impute_glc_geo.py → 12_train_glc_model.py
          </p>
        ) : (
          <button onClick={() => setStatusTry((n) => n + 1)}
            className="px-3 py-1.5 rounded-lg border border-neon-cyan/50 text-neon-cyan text-xs hover:bg-neon-cyan/10">
            Retry
          </button>
        )}
      </div>
    );
  }

  const testX = trackInfo?.test?.xgboost;
  const testTiers = trackInfo?.test_tiers;

  return (
    <div className="space-y-4 h-full flex flex-col">
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-3">
        <div>
          <div className="flex items-center gap-2 mb-1">
            <FaGlobeAsia className="text-neon-amber" />
            <span className="section-title">NASA Global Landslide Catalog · XGBoost · fatality risk</span>
          </div>
          <h1 className="font-display text-2xl font-bold tracking-wide">Landslide Fatality-Risk Map</h1>
          <p className="text-[11px] text-gray-400 mt-1 max-w-3xl">
            Chance that a <em>reported</em> landslide in each 0.5° cell is fatal (≥ 1 death), for the scenario below.
            Not the chance that a landslide happens. Separate model from the live ensemble tab.
          </p>
        </div>
        {testX && (
          <div className="flex gap-2 text-[10px] font-mono shrink-0">
            <span className="px-2 py-1 rounded-lg border border-white/10 bg-black/30 text-gray-300"
              title="Chronological test: trained on 2010-2015, scored once on 2016-2017">
              Test 2016–17 · ROC-AUC <b className="text-neon-cyan">{num3(testX.roc_auc)}</b>
            </span>
            <span className="px-2 py-1 rounded-lg border border-white/10 bg-black/30 text-gray-300"
              title={`Average precision. A random ranking scores the fatal rate, ${pct(testX.prevalence, 1)}`}>
              PR-AUC <b className="text-neon-cyan">{num3(testX.pr_auc)}</b>
              <span className="text-gray-500"> vs {num3(testX.prevalence)} base</span>
            </span>
          </div>
        )}
      </div>

      {/* scenario controls */}
      <div className="glass-panel p-3 grid grid-cols-2 md:grid-cols-3 xl:grid-cols-6 gap-3 items-end">
        <div className="col-span-2 md:col-span-3 xl:col-span-2 flex flex-col gap-1">
          <span className="text-[9px] uppercase tracking-widest text-gray-500 font-mono">Model track</span>
          <div className="flex gap-1">
            {TRACKS.map((t) => (
              <button key={t.id} onClick={() => setTrack(t.id)} title={t.hint}
                className={`flex-1 px-2 py-1.5 rounded-lg text-xs border transition-all ${track === t.id
                  ? 'bg-neon-cyan/15 border-neon-cyan text-white' : 'border-white/10 text-gray-400 hover:text-white'}`}>
                {t.label}
              </button>
            ))}
          </div>
        </div>
        <Select label="Month" value={month} onChange={(v) => setMonth(Number(v))}
          options={MONTHS.map((m, i) => ({ value: i + 1, label: m }))} />
        <Select label="Trigger" value={trigger} onChange={setTrigger} options={opts('trigger')} />
        <Select label="Setting" value={setting} onChange={setSetting} options={opts('setting')} />
        {track === 'post' ? (
          <Select label="Size (post-event)" value={size} onChange={setSize} options={opts('size')} />
        ) : (
          <div className="text-[10px] text-gray-500 leading-snug">
            Size is not used before impact. Switch to <span className="text-gray-300">Post-event impact</span> to add it.
          </div>
        )}
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-4 gap-4 flex-1 min-h-0">
        {/* map */}
        <div className="xl:col-span-3 glass-panel overflow-hidden flex flex-col min-h-[560px] relative">
          <div className="px-4 py-2 border-b border-white/5 flex flex-wrap items-center justify-between gap-2 text-xs text-gray-400 bg-black/30">
            <span className="flex items-center gap-2">
              <span className="flex gap-1">
                {[['fatality', 'Fatality risk', FaSkull], ['live', 'Live hazard now', FaCloudShowersHeavy]].map(([id, label, Icon]) => (
                  <button key={id} onClick={() => setLayer(id)}
                    title={id === 'live'
                      ? 'Expected reported landslides this month per 2° region, from NASA POWER rain + soil wetness and the Open-Meteo forecast'
                      : 'P(a reported landslide is fatal) for the scenario above'}
                    className={`px-2 py-0.5 rounded border text-[10px] flex items-center gap-1 ${layer === id
                      ? 'bg-neon-cyan/15 border-neon-cyan text-white' : 'border-white/10 text-gray-400 hover:text-white'}`}>
                    <Icon /> {label}
                  </button>
                ))}
              </span>
              <FaCrosshairs className="text-neon-cyan" />
              Click the map for its score, drivers, regional time series and seasonal forecast.
            </span>
            <span className="flex gap-1">
              {VIEWS.map((v) => (
                <button key={v.id} onClick={() => flyTo(v.bounds)}
                  className="px-2 py-0.5 rounded border border-white/10 text-[10px] text-gray-300 hover:border-neon-cyan hover:text-white">
                  {v.label}
                </button>
              ))}
            </span>
          </div>
          <div className="flex-1 min-h-[500px] relative">
            <Map
              initialViewState={init.pin
                ? { latitude: init.pin.lat, longitude: init.pin.lon, zoom: 6 }
                : { latitude: 22, longitude: 25, zoom: 1.4 }}
              onZoom={(e) => setZoom(e.viewState.zoom)}
              ref={mapRef}
              onClick={handleClick}
              mapStyle={MAP_STYLES.dark.style}
              cursor="crosshair"
              style={{ width: '100%', height: '100%' }}
              attributionControl={false}
            >
              <NavigationControl position="top-right" />
              <FullscreenControl position="top-right" />
              <ScaleControl position="bottom-right" unit="metric" maxWidth={110} />
              <AttributionControl position="bottom-right" compact />

              {layer === 'fatality' && cellDots && (
                <Source id="glc-dot-data" type="geojson" data={cellDots}>
                  <Layer {...dotLayer} beforeId="state-label" />
                </Source>
              )}
              {layer === 'fatality' && cellPolys && (
                <Source id="glc-cell-data" type="geojson" data={cellPolys}>
                  <Layer {...fillLayer} beforeId="state-label" />
                  <Layer {...lineLayer} beforeId="state-label" />
                </Source>
              )}
              {layer === 'live' && liveSquares && (
                <Source id="glc-live-data" type="geojson" data={liveSquares}>
                  <Layer id="glc-live-fill" type="fill" beforeId="state-label"
                    paint={{
                      'fill-color': RATIO_COLOR,
                      // faint where little is expected this month (quiet season / few reports)
                      'fill-opacity': ['interpolate', ['linear'], ['get', 'expected'], 0, 0.12, 0.1, 0.3, 1, 0.6, 5, 0.85],
                    }} />
                  <Layer id="glc-live-line" type="line" beforeId="state-label"
                    paint={{ 'line-color': '#05070f', 'line-width': 0.5, 'line-opacity': 0.6 }} />
                </Source>
              )}
              {regionOutline && (
                <Source id="glc-region-outline" type="geojson" data={regionOutline}>
                  <Layer id="glc-region-outline-line" type="line"
                    paint={{ 'line-color': '#00f0ff', 'line-width': 1.5, 'line-dasharray': [2, 2] }} />
                </Source>
              )}
              {layer === 'fatality' && selectedCell && (
                <Source id="glc-selected" type="geojson" data={selectedCell}>
                  <Layer id="glc-selected-line" type="line"
                    paint={{ 'line-color': '#ffffff', 'line-width': 2.5 }} />
                </Source>
              )}
              {pin && (
                <Marker latitude={pin.lat} longitude={pin.lon} anchor="center">
                  <div className="relative flex items-center justify-center pointer-events-none">
                    <span className="absolute w-7 h-7 rounded-full bg-neon-cyan/30 animate-ping" />
                    <div className="w-4 h-4 rounded-full bg-black/80 border-2 border-neon-cyan shadow-[0_0_12px_#00f0ff]" />
                  </div>
                </Marker>
              )}
            </Map>

            {layer === 'fatality' && gridLoading && (
              <div className="absolute top-3 left-3 glass-panel px-2.5 py-1.5 text-[11px] font-mono text-neon-cyan flex items-center gap-2">
                <FaSpinner className="animate-spin" /> Scoring cells…
              </div>
            )}

            {/* live-hazard legend */}
            {layer === 'live' && (
              <div className="absolute bottom-3 left-3 glass-panel px-3 py-2 text-[10px] space-y-1.5 max-w-[80%]">
                <div className="flex items-center gap-2">
                  <span className="text-gray-400 uppercase tracking-wider font-semibold">This month vs normal weather</span>
                  <span className="font-mono text-gray-500">×0.25</span>
                  <span className="w-28 h-2 rounded" style={{ background: RATIO_GRADIENT }} />
                  <span className="font-mono text-gray-500">×3+</span>
                </div>
                {live?.status === 'ready' ? (
                  <>
                    <div className="text-gray-300">
                      {live.month} · {live.regions.length} regions · of {liveCounts.busy} regions expecting ≥ 0.2 reports at
                      normal weather: <span className="text-neon-red">{liveCounts.wet} wetter (×1.5+)</span>,{' '}
                      <span className="text-sky-300">{liveCounts.dry} drier (×0.67−)</span>
                    </div>
                    <div className="text-gray-500">
                      NASA POWER rain + root-zone soil wetness to ~3 days ago, then {live.forecast_source}. Faint = little
                      expected this month. Updated {new Date(live.generated_at).toLocaleString()}
                      {live.refreshing ? ' · refreshing…' : ''}
                    </div>
                  </>
                ) : (
                  <div className="text-neon-cyan font-mono flex items-center gap-2">
                    <FaSpinner className="animate-spin" />
                    {liveError
                      ? `Live map unavailable: ${liveError}`
                      : `Fetching live weather for every region${live?.progress ? ` — ${live.progress.stage} ${live.progress.done}/${live.progress.total}` : '…'}`}
                  </div>
                )}
              </div>
            )}

            {/* legend */}
            {layer === 'fatality' && grid && cut && (
              <div className="absolute bottom-3 left-3 glass-panel px-3 py-2 text-[10px] space-y-1.5 max-w-[78%]">
                <div className="flex items-center gap-2">
                  <span className="text-gray-400 uppercase tracking-wider font-semibold">P(fatal | reported)</span>
                  <span className="font-mono text-gray-500">0%</span>
                  <span className="w-28 h-2 rounded" style={{ background: legendGradient(cut) }} />
                  <span className="font-mono text-gray-500">80%+</span>
                </div>
                <div className="flex flex-wrap gap-x-3 gap-y-1 font-mono text-gray-300">
                  <span><span className="inline-block w-2 h-2 rounded-sm mr-1" style={{ background: TIERS.LOW.hex }} />
                    Low &lt; {pct(cut.elevated, 1)} ({grid.tier_counts?.LOW || 0})</span>
                  <span><span className="inline-block w-2 h-2 rounded-sm mr-1" style={{ background: TIERS.ELEVATED.hex }} />
                    Elevated ({grid.tier_counts?.ELEVATED || 0})</span>
                  <span><span className="inline-block w-2 h-2 rounded-sm mr-1" style={{ background: TIERS.HIGH.hex }} />
                    High ≥ {pct(cut.high, 1)} ({grid.tier_counts?.HIGH || 0})</span>
                </div>
                <div className="text-gray-500">
                  {grid.cells.length.toLocaleString()} cells with ≥ 1 reported landslide 2010–2017 ·{' '}
                  {MONTHS[month - 1]} · {pretty(trigger)} · {pretty(setting)}{track === 'post' ? ` · ${pretty(size)}` : ''}
                  {zoom < CELL_SWITCH_ZOOM && ' · zoom in for 0.5° squares'}
                </div>
              </div>
            )}
          </div>
        </div>

        {/* side panel */}
        <div className="glass-panel overflow-hidden flex flex-col max-h-[820px]">
          <div className="flex items-center border-b border-white/5 text-xs font-display">
            {[['assessment', 'Assessment'], ['model', 'Model card']].map(([id, label]) => (
              <button key={id} onClick={() => setPanel(id)}
                className={`flex-1 px-3 py-2.5 transition-all ${panel === id
                  ? 'bg-neon-cyan/10 text-white border-b-2 border-neon-cyan' : 'text-gray-500 hover:text-white'}`}>
                {label}
              </button>
            ))}
          </div>

          {panel === 'assessment' && (
            <div className="flex-1 overflow-y-auto p-4 space-y-4">
              {!pin && (
                <div className="py-10 text-center text-sm text-gray-500 px-4">
                  <FaCrosshairs className="mx-auto text-3xl text-neon-cyan/30 mb-3" />
                  Click a cell on the map to score it for this scenario.
                </div>
              )}
              {pin && pointLoading && !point && (
                <div className="py-10 flex flex-col items-center gap-3 text-gray-500">
                  <div className="w-10 h-10 rounded-full border-2 border-neon-cyan/20 border-t-neon-cyan animate-spin" />
                  <span className="text-xs font-mono uppercase tracking-widest">Scoring…</span>
                </div>
              )}
              {pin && pointError && (
                <p className="text-xs text-neon-red">{pointError}</p>
              )}
              {pin && point && (
                <div className={`space-y-4 ${pointLoading ? 'opacity-60' : ''}`}>
                  {/* where */}
                  <div className="p-3 rounded-xl bg-white/[0.03] border border-white/10 space-y-1 text-xs">
                    <div className="font-mono text-sm text-neon-cyan font-semibold">
                      {pin.lat.toFixed(3)}°, {pin.lon.toFixed(3)}°
                      {point.support.cell?.country && <span className="text-gray-400 font-sans text-xs"> · {point.support.cell.country}</span>}
                    </div>
                    {point.support.cell ? (
                      <p className="text-gray-400">
                        Scored on its 0.5° cell: {point.support.cell.events} reported landslides 2010–17,{' '}
                        {point.support.cell.fatal_events} fatal of {point.support.cell.known_fatality_events} with a known count.
                      </p>
                    ) : (
                      <p className="text-neon-amber">
                        No reported landslide in this 0.5° cell. Scored at the point; the nearest reported event is{' '}
                        {point.support.nearest_event_km.toLocaleString()} km away.
                      </p>
                    )}
                  </div>

                  {/* verdict */}
                  <div className="p-4 rounded-xl bg-white/[0.03] border border-white/10 space-y-2">
                    <div className="flex items-center justify-between">
                      <span className="section-title">P(fatal | reported)</span>
                      <TierBadge tier={point.tier} />
                    </div>
                    <div className="flex items-end gap-3">
                      <span className="font-display text-4xl font-bold"
                        style={{ color: point.tier ? TIERS[point.tier].hex : '#9ca3af' }}>
                        {pct(point.probability, 0)}
                      </span>
                      <span className="text-[11px] text-gray-400 pb-1.5">
                        vs {pct(point.baseline_probability, 0)} for an average reported event
                      </span>
                    </div>
                    {point.support.extrapolation ? (
                      <p className="text-[11px] text-gray-400 bg-black/30 border border-white/5 rounded-lg p-2">
                        <FaExclamationTriangle className="inline text-neon-amber mr-1" />
                        Outside catalog coverage: nothing reported within 100 km, so this number is an
                        extrapolation and gets no tier.
                      </p>
                    ) : testTiers && (
                      <p className="text-[11px] text-gray-300 bg-black/30 border border-white/5 rounded-lg p-2">
                        On the 2016–17 test events, <b>{TIERS[point.tier].label}</b>-tier events were fatal{' '}
                        {testTiers[point.tier].fatal_rate_pct}% of the time ({testTiers[point.tier].events_pct}% of events).
                        High ≥ {pct(cut.high, 1)} is the F1-optimal threshold on the 2015 validation PR curve.
                      </p>
                    )}
                  </div>

                  {/* drivers */}
                  <div className="p-3.5 rounded-xl bg-white/[0.03] border border-white/10 space-y-2">
                    <span className="section-title flex items-center gap-1.5">
                      <FaBalanceScale className="text-neon-cyan" /> Top risk drivers (SHAP)
                    </span>
                    {(() => {
                      const max = Math.max(...point.drivers.map((d) => Math.abs(d.contribution)), 0.01);
                      return point.drivers.map((d) => {
                        const w = (Math.abs(d.contribution) / max) * 50;
                        const up = d.contribution > 0;
                        return (
                          <div key={d.feature}>
                            <div className="flex justify-between text-[11px] mb-0.5 gap-2">
                              <span className="text-gray-300 truncate">
                                {d.label} <span className="text-gray-500">· {pretty(d.value)}</span>
                              </span>
                              <span className={`font-mono shrink-0 ${up ? 'text-neon-red' : 'text-neon-green'}`}>
                                {up ? '+' : ''}{d.contribution.toFixed(2)}
                              </span>
                            </div>
                            <div className="relative h-1.5 rounded-full bg-void-900">
                              <div className="absolute top-0 bottom-0 w-px bg-white/20" style={{ left: '50%' }} />
                              <div className={`absolute top-0 bottom-0 rounded-full ${up ? 'bg-neon-red/80' : 'bg-neon-green/80'}`}
                                style={up ? { left: '50%', width: `${w}%` } : { right: '50%', width: `${w}%` }} />
                            </div>
                          </div>
                        );
                      });
                    })()}
                    <p className="text-[10px] text-gray-500 leading-snug">
                      TreeSHAP contributions in log-odds, measured from the average reported event
                      ({pct(point.baseline_probability, 0)}). Red pushes toward fatal; together they add up exactly to this score.
                    </p>
                  </div>

                </div>
              )}
              {pin && (
                <div className="p-3.5 rounded-xl bg-white/[0.03] border border-white/10 space-y-2">
                  <span className="section-title flex items-center gap-1.5">
                    <FaChartLine className="text-neon-amber" /> Regional time series &amp; seasonal forecast (2° region)
                  </span>
                  <RegionalForecastPanel lat={pin.lat} lon={pin.lon} dataset="global" />
                </div>
              )}
            </div>
          )}

          {panel === 'model' && trackInfo && (
            <div className="flex-1 overflow-y-auto p-4 space-y-4 text-xs">
              <div className="space-y-1">
                <span className="section-title flex items-center gap-1.5"><FaInfoCircle className="text-neon-cyan" /> {trackInfo.label}</span>
                <p className="text-gray-400 text-[11px]">{status.target}.</p>
                <p className="text-gray-500 text-[10px] font-mono">features: {trackInfo.features.join(', ')}</p>
                <p className="text-gray-500 text-[10px] font-mono">never used: {status.not_used_as_features.join(', ')}</p>
              </div>

              <div className="space-y-1.5">
                <span className="section-title">Chronological test · 2016–2017</span>
                <table className="w-full text-[11px] font-mono">
                  <thead>
                    <tr className="text-gray-500 text-[9px] uppercase">
                      <th className="text-left font-normal py-1">Model</th>
                      <th className="text-right font-normal">ROC</th>
                      <th className="text-right font-normal">PR</th>
                      <th className="text-right font-normal">Brier</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(trackInfo.test).map(([k, m]) => (
                      <tr key={k} className={`border-t border-white/5 ${k === 'xgboost' ? 'text-white' : 'text-gray-400'}`}>
                        <td className="py-1 font-sans">{MODEL_LABELS[k] || k}</td>
                        <td className="text-right">{num3(m.roc_auc)}</td>
                        <td className="text-right">{num3(m.pr_auc)}</td>
                        <td className="text-right">{num3(m.brier)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                <p className="text-[10px] text-gray-500">
                  {testX.n.toLocaleString()} events, {testX.fatal} fatal ({pct(testX.prevalence, 1)}). At High ≥ {pct(cut.high, 1)}:
                  precision {pct(testX.precision)}, recall {pct(testX.recall)}, F1 {num3(testX.f1)}; flags {testX.flagged_pct}% of events.
                </p>
              </div>

              {testTiers && (
                <div className="space-y-1.5">
                  <span className="section-title">Risk tiers on the test events</span>
                  <table className="w-full text-[11px] font-mono">
                    <thead>
                      <tr className="text-gray-500 text-[9px] uppercase">
                        <th className="text-left font-normal py-1">Tier</th>
                        <th className="text-right font-normal">Events</th>
                        <th className="text-right font-normal">Fatal rate</th>
                        <th className="text-right font-normal">Of all fatal</th>
                      </tr>
                    </thead>
                    <tbody>
                      {['LOW', 'ELEVATED', 'HIGH'].map((t) => (
                        <tr key={t} className="border-t border-white/5 text-gray-300">
                          <td className="py-1" style={{ color: TIERS[t].hex }}>{TIERS[t].label}</td>
                          <td className="text-right">{testTiers[t].events_pct}%</td>
                          <td className="text-right">{testTiers[t].fatal_rate_pct}%</td>
                          <td className="text-right">{testTiers[t].share_of_fatal_pct}%</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  <p className="text-[10px] text-gray-500">{trackInfo.threshold.rule}.</p>
                </div>
              )}

              <div className="space-y-1.5">
                <span className="section-title">What drives the model (mean |SHAP|, test)</span>
                {(() => {
                  const imp = trackInfo.global_importance_test;
                  const max = Math.max(...imp.map((r) => r.mean_abs_shap));
                  return imp.map((r) => (
                    <div key={r.feature} className="flex items-center gap-2">
                      <span className="w-20 text-gray-400 text-[11px]">{FEATURE_LABELS[r.feature] || r.feature}</span>
                      <div className="flex-1 h-1.5 rounded-full bg-void-900">
                        <div className="h-full rounded-full bg-neon-cyan/70" style={{ width: `${(r.mean_abs_shap / max) * 100}%` }} />
                      </div>
                      <span className="w-10 text-right font-mono text-[10px] text-gray-400">{r.mean_abs_shap.toFixed(2)}</span>
                    </div>
                  ));
                })()}
              </div>

              <div className="space-y-1">
                <span className="section-title">Training</span>
                <p className="text-[10px] text-gray-400 font-mono leading-relaxed">
                  train 2010–14: {trackInfo.rows.train_2010_2014} · validation 2015: {trackInfo.rows.validation_2015} ·
                  test 2016–17: {trackInfo.rows.test_2016_2017} · deployed fit 2010–17: {trackInfo.rows.deployed_fit_2010_2017}
                </p>
                <p className="text-[10px] text-gray-400 font-mono leading-relaxed">
                  depth {trackInfo.selected.params.max_depth}, min_child_weight {trackInfo.selected.params.min_child_weight},
                  {' '}{trackInfo.selected.n_estimators} trees, lr {trackInfo.selected.params.learning_rate}
                  {trackInfo.selected.class_weighted ? ' · class-weighted, Platt-recalibrated on 2015' : ' · unweighted'}
                </p>
                <p className="text-[10px] text-gray-500">Trained {new Date(status.trained_at).toLocaleString()} · {status.version}</p>
              </div>

              {regStatus && (
                <div className="pt-2 border-t border-white/5">
                  <RegionalModelCard status={regStatus} dataset="global" />
                </div>
              )}

              <div className="space-y-1">
                <span className="section-title flex items-center gap-1.5"><FaExclamationTriangle className="text-neon-amber" /> Read with care</span>
                <ul className="list-disc pl-4 space-y-1 text-[10px] text-gray-400">
                  {status.caveats.map((c) => <li key={c}>{c}</li>)}
                </ul>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

export default CatalogRiskMap;
