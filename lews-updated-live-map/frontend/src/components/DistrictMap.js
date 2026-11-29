import React, { useEffect, useRef, useState, useCallback } from 'react';
import maplibregl from 'maplibre-gl';
import 'maplibre-gl/dist/maplibre-gl.css';
import toast from 'react-hot-toast';
import { FaLocationArrow, FaSpinner, FaCopy, FaExpand, FaMountain, FaBell } from 'react-icons/fa';
import { bandForScore, bandForLevel, fmt, timeAgo, timeUntil } from '../utils/helpers';
import { predictLocation } from '../services/api';
import {
  GLYPHS,
  SPRITE,
  OSM_SKY,
  osmSource,
  demSource,
  contourSource,
  hillshadeLayer,
  contourLayers,
  osmLayers,
  OSM_ROAD_LEGEND,
  HOTSPOT_KINDS,
  KIND_STYLE,
  changeText,
  flyToGround,
} from '../utils/mapStyle';

const EMPTY = { type: 'FeatureCollection', features: [] };

const OSM = osmLayers();
const [CONTOUR_LINE, CONTOUR_LABEL] = contourLayers({
  color: '#a0845c', majorColor: '#8a6d45', opacity: 0.55,
  labelMinzoom: 13, labelColor: '#7a5d38', halo: '#f2efe9',
});

/** OpenStreetMap (Carto look) in 3D: DEM terrain, hillshade, contours, extruded buildings. */
const buildStyle = () => ({
  version: 8,
  glyphs: GLYPHS,
  sprite: SPRITE,
  sources: {
    osm: osmSource(),
    dem: demSource(),
    'hillshade-dem': demSource(),
    contours: contourSource(),
  },
  layers: [
    ...OSM.base,
    hillshadeLayer({ exaggeration: 0.4, highlight: 'rgba(255,255,255,0.3)', shadow: 'rgba(70,55,40,0.42)', accent: 'rgba(0,0,0,0.12)' }),
    CONTOUR_LINE,
    ...OSM.waterways,
    ...OSM.roads,
    ...OSM.buildings,
    CONTOUR_LABEL,
    ...OSM.labels,
  ],
  terrain: { source: 'dem', exaggeration: 1.3 },
  sky: OSM_SKY,
});

const circlePolygon = (lat, lon, radiusKm = 5, steps = 64) => {
  const R = 6371;
  const coords = [];
  const latR = (lat * Math.PI) / 180;
  for (let i = 0; i <= steps; i++) {
    const b = (i / steps) * 2 * Math.PI;
    const dLat = (radiusKm / R) * Math.cos(b);
    const dLon = ((radiusKm / R) * Math.sin(b)) / Math.cos(latR);
    coords.push([lon + (dLon * 180) / Math.PI, lat + (dLat * 180) / Math.PI]);
  }
  return [coords];
};

const haversineM = (a, b) => {
  const r = (d) => (d * Math.PI) / 180;
  const x = Math.sin(r(b.lat - a.lat) / 2) ** 2 +
    Math.cos(r(a.lat)) * Math.cos(r(b.lat)) * Math.sin(r(b.lon - a.lon) / 2) ** 2;
  return 2 * 6371000 * Math.asin(Math.sqrt(x));
};

// Live GPS: re-assess once the fix moves this far (or half its accuracy, if
// worse), or when this long has passed since the last assessment.
const GPS_MIN_MOVE_M = 30;
const GPS_REASSESS_MS = 60000;

const SOURCE_LABEL = {
  hq: 'District HQ',
  manual: 'Placed by hand',
  riskiest: 'District riskiest point',
  moderate: 'District moderate point',
  safest: 'District safest point',
  gps: 'Live GPS',
};

/* Marker DOM is built by hand (maplibre owns these nodes, not React). */
const pointerElement = () => {
  const el = document.createElement('div');
  el.style.cssText = 'position:relative;width:30px;height:30px;cursor:grab;';
  el.innerHTML = `
    <span data-role="ping" class="animate-ping" style="position:absolute;inset:-6px;border-radius:50%;background:rgba(59,130,246,.35);display:none"></span>
    <div data-role="label" style="position:absolute;bottom:36px;left:50%;transform:translateX(-50%);padding:1px 6px;border-radius:4px;background:rgba(0,0,0,.85);border:1px solid;font:600 10px/1.5 'JetBrains Mono',monospace;white-space:nowrap"></div>
    <div data-role="ring" style="position:absolute;inset:0;border-radius:50%;background:rgba(0,0,0,.7);border:2px solid;display:flex;align-items:center;justify-content:center">
      <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke-width="2.5"><circle cx="12" cy="12" r="7"/><path d="M12 1v5M12 18v5M1 12h5M18 12h5"/></svg>
    </div>`;
  return el;
};

const stylePointer = (el, source) => {
  const gps = source === 'gps';
  const color = gps ? '#3b82f6' : '#00f0ff';
  const label = el.querySelector('[data-role=label]');
  const ring = el.querySelector('[data-role=ring]');
  label.textContent = gps ? 'LIVE GPS' : source === 'hq' ? 'DRAG TO ASSESS' : 'ASSESSED POINT';
  label.style.borderColor = color;
  label.style.color = color;
  ring.style.borderColor = color;
  ring.style.boxShadow = `0 0 14px ${color}`;
  el.querySelector('svg').setAttribute('stroke', color);
  el.querySelector('[data-role=ping]').style.display = gps ? 'block' : 'none';
};

/** Pill marker for one of the district's live points (riskiest / moderate / safest). */
const hotspotElement = (h) => {
  const z = KIND_STYLE[h.kind];
  const el = document.createElement('div');
  el.title = `${z.label} live point in this district · score ${Math.round(h.score * 100)} · ` +
    `slope ${h.slope_deg ?? '—'}° · ${changeText(h.delta, h.moved_km)} — click to assess here`;
  el.style.cssText = `display:flex;flex-direction:column;align-items:center;cursor:pointer;${h.stale ? 'opacity:.45;' : ''}`;
  el.innerHTML = `
    <div style="padding:2px 7px;border-radius:999px;background:rgba(5,7,15,.9);border:1px solid ${z.hex};color:${z.hex};font:700 10px/1.4 'JetBrains Mono',monospace;white-space:nowrap;box-shadow:0 0 10px ${z.hex}66">${z.glyph} ${z.label.toUpperCase()} ${Math.round(h.score * 100)}${h.stale ? ' · STALE' : ''}</div>
    <div style="width:2px;height:10px;background:${z.hex}"></div>
    <div style="width:10px;height:10px;border-radius:50%;background:${z.hex};border:2px solid #05070f"></div>`;
  return el;
};

/**
 * Detailed per-district view on OpenStreetMap in 3D: DEM terrain, hillshade,
 * contours, land use, water, the full OSM road network with names, extruded
 * OSM buildings, named POIs and peaks, the NER highway corridors, and the
 * computed evacuation route animated to show direction of travel.
 *
 * Live district points: every lat/long of the district (~1.1 km grid) is
 * scored live every 2 h; only its riskiest, moderate and safest points are
 * shown, each with its change since the previous scan. Clicking one assesses it.
 *
 * The moving dashes on the route are a DIRECTION-OF-TRAVEL cue derived from the
 * routing engine — not live traffic. There is no free live-traffic feed for this
 * region, so nothing here claims to be one.
 *
 * The pointer — dragged, clicked, or following live GPS — sends its exact
 * coordinates for a fine-terrain assessment. It uses the side-effect-free
 * /predict/location, never the auto-alerting user-location endpoint, so
 * tracking cannot page anyone.
 */
const DistrictMap = ({
  district,
  score = null,
  live = null,         // this district's live summary (hotspots, alert, counts)
  nextScanAt = null,
  corridors = null,
  route = null,
  weather = null,
  onClose,
}) => {
  const containerRef = useRef(null);
  const mapRef = useRef(null);
  const readyRef = useRef(false);
  const dashRef = useRef(null);
  const [status, setStatus] = useState({ state: 'loading', message: '' });
  const [pitch, setPitch] = useState(60);

  const [point, setPoint] = useState({ state: 'idle' }); // assessment of the pointer
  const [tracking, setTracking] = useState(false);
  const [gpsFix, setGpsFix] = useState(null);           // { lat, lon, accuracy, at }
  const pointerRef = useRef(null);
  const hotspotRefs = useRef([]);
  const watchRef = useRef(null);
  const trackingRef = useRef(false);
  const mountedRef = useRef(true);
  // One request in flight at a time; newer positions replace the queued one.
  const assessQ = useRef({ inFlight: false, pending: null, lastSent: null, lastSentAt: 0 });

  useEffect(() => {
    mountedRef.current = true;
    return () => { mountedRef.current = false; };
  }, []);

  const assess = useCallback((lat, lon, source) => {
    const q = assessQ.current;
    q.pending = { lat, lon, source };
    q.lastSent = { lat, lon };
    q.lastSentAt = Date.now();
    if (q.inFlight) return;
    const run = async () => {
      const job = q.pending;
      q.pending = null;
      if (!job || !mountedRef.current) return;
      q.inFlight = true;
      setPoint((p) => ({ ...p, state: 'loading', job }));
      try {
        // This spot's own DEM slope and its own ~5 km weather cell.
        const data = await predictLocation(job.lat, job.lon, { fineTerrain: true, timeout: 120000 });
        // resultJob survives the next 'loading' so the old result stays shown (dimmed)
        if (mountedRef.current) setPoint({ state: 'ready', job, resultJob: job, data, at: new Date() });
      } catch (e) {
        if (mountedRef.current) {
          setPoint({ state: 'error', job, message: e?.response?.data?.detail || e?.message || 'Assessment failed' });
        }
      } finally {
        q.inFlight = false;
        if (q.pending) run();
      }
    };
    run();
  }, []);

  const placePointer = useCallback((lat, lon, source) => {
    const m = pointerRef.current;
    if (m) {
      m.setLngLat([lon, lat]);
      stylePointer(m.getElement(), source);
    }
  }, []);

  const stopTracking = useCallback(() => {
    if (watchRef.current != null) navigator.geolocation?.clearWatch(watchRef.current);
    watchRef.current = null;
    trackingRef.current = false;
    setTracking(false);
    try { mapRef.current?.getSource('gps-accuracy')?.setData(EMPTY); } catch (_) { /* map gone */ }
  }, []);

  /** Drag / click / hotspot: move the pointer and assess that exact spot. */
  const pointAt = useCallback((lat, lon, source = 'manual') => {
    if (trackingRef.current) {
      stopTracking();
      toast('Live GPS paused — pointer moved by hand', { icon: '✋' });
    }
    placePointer(lat, lon, source);
    assess(lat, lon, source);
  }, [assess, placePointer, stopTracking]);

  const startTracking = useCallback(() => {
    if (!navigator.geolocation) {
      toast.error('Geolocation is not supported by this browser');
      return;
    }
    if (watchRef.current != null) return;   // already watching
    trackingRef.current = true;
    setTracking(true);
    let first = true;
    watchRef.current = navigator.geolocation.watchPosition(
      (pos) => {
        if (!trackingRef.current) return;
        const fix = {
          lat: pos.coords.latitude,
          lon: pos.coords.longitude,
          accuracy: pos.coords.accuracy,
          at: new Date(pos.timestamp || Date.now()),
        };
        setGpsFix(fix);
        placePointer(fix.lat, fix.lon, 'gps');

        const map = mapRef.current;
        try {
          map?.getSource('gps-accuracy')?.setData({
            type: 'Feature',
            properties: {},
            geometry: { type: 'Polygon', coordinates: circlePolygon(fix.lat, fix.lon, Math.max(fix.accuracy, 5) / 1000) },
          });
          if (map && (first || !map.getBounds().contains([fix.lon, fix.lat]))) {
            map.easeTo({ center: [fix.lon, fix.lat], duration: 900 });
          }
        } catch (_) { /* map gone */ }

        const q = assessQ.current;
        const moved = q.lastSent ? haversineM(q.lastSent, fix) : Infinity;
        if (first || moved >= Math.max(GPS_MIN_MOVE_M, fix.accuracy / 2) ||
            Date.now() - q.lastSentAt >= GPS_REASSESS_MS) {
          assess(fix.lat, fix.lon, 'gps');
        }
        first = false;
      },
      (err) => {
        if (err.code === 1) {
          toast.error('Location permission denied — drag the pointer instead.');
          stopTracking();
        } else if (err.code === 2) {
          toast.error('GPS position unavailable — still trying…', { id: 'gps-unavailable' });
        }
        // code 3 (timeout): keep watching; the next fix will arrive on its own
      },
      { enableHighAccuracy: true, maximumAge: 5000, timeout: 20000 },
    );
  }, [assess, placePointer, stopTracking]);

  // ------------------------------------------------------------------ init
  useEffect(() => {
    if (!district || mapRef.current || !containerRef.current) return undefined;

    let map;
    try {
      map = new maplibregl.Map({
        container: containerRef.current,
        style: buildStyle(),
        center: [district.lon, district.lat],
        zoom: 13,
        pitch: 60,
        bearing: -20,
        maxPitch: 85,
        attributionControl: false,
      });
    } catch (err) {
      setStatus({ state: 'error', message: String(err?.message || err) });
      return undefined;
    }
    mapRef.current = map;
    if (process.env.NODE_ENV !== 'production') window.__districtMap = map;

    map.addControl(new maplibregl.NavigationControl({ visualizePitch: true }), 'bottom-right');
    map.addControl(new maplibregl.AttributionControl({ compact: true }), 'bottom-left');
    map.addControl(new maplibregl.ScaleControl({ maxWidth: 120, unit: 'metric' }), 'bottom-left');

    map.on('error', (e) => {
      const msg = String(e?.error?.message || e?.error || '');
      if (/glyph|sprite|tile|404|timed out/i.test(msg)) {   // cosmetic, e.g. a contour tile
        console.warn('[DistrictMap]', msg);
        return;
      }
      console.error('[DistrictMap]', msg);
    });

    let ro;
    if (typeof ResizeObserver !== 'undefined') {
      ro = new ResizeObserver(() => { try { map.resize(); } catch (_) {} });
      ro.observe(containerRef.current);
    }

    let done = false;
    const setup = () => {
      // Needs only the parsed style (the flag react-map-gl also checks).
      // isStyleLoaded() additionally waits for every satellite/DEM/contour tile,
      // which held the overlays and pointer back for tens of seconds.
      if (done || !map.style?._loaded) return;
      done = true;

      // NER highway corridors (connectivity), coloured by status
      map.addSource('corridors', { type: 'geojson', data: corridors || EMPTY });
      map.addLayer({
        id: 'corridor-line', type: 'line', source: 'corridors',
        layout: { 'line-cap': 'round', 'line-join': 'round' },
        paint: {
          'line-color': [
            'match', ['get', 'status'],
            'open', '#22c55e', 'watch', '#eab308',
            'seasonal', '#f97316', 'high', '#ef4444', '#3b82f6',
          ],
          'line-width': ['interpolate', ['linear'], ['zoom'], 8, 3, 14, 7],
          'line-opacity': 0.85,
        },
      });

      // evacuation route + animated direction-of-travel dashes
      map.addSource('route', { type: 'geojson', data: route || EMPTY });
      map.addLayer({
        id: 'route-casing', type: 'line', source: 'route',
        layout: { 'line-cap': 'round', 'line-join': 'round' },
        paint: { 'line-color': '#000', 'line-width': 10, 'line-opacity': 0.5 },
      });
      map.addLayer({
        id: 'route-line', type: 'line', source: 'route',
        layout: { 'line-cap': 'round', 'line-join': 'round' },
        paint: { 'line-color': '#00f0ff', 'line-width': 5, 'line-opacity': 0.95 },
      });
      map.addLayer({
        id: 'route-flow', type: 'line', source: 'route',
        layout: { 'line-cap': 'butt' },
        paint: {
          'line-color': '#ffffff', 'line-width': 3, 'line-opacity': 0.9,
          'line-dasharray': [0, 4, 3],
        },
      });

      // live GPS accuracy circle
      map.addSource('gps-accuracy', { type: 'geojson', data: EMPTY });
      map.addLayer({
        id: 'gps-accuracy-fill', type: 'fill', source: 'gps-accuracy',
        paint: { 'fill-color': '#3b82f6', 'fill-opacity': 0.12 },
      });
      map.addLayer({
        id: 'gps-accuracy-line', type: 'line', source: 'gps-accuracy',
        paint: { 'line-color': '#60a5fa', 'line-width': 1.5, 'line-opacity': 0.8 },
      });

      // assessment pointer — starts on the district HQ (replaces the old HQ pin)
      const pEl = pointerElement();
      stylePointer(pEl, 'hq');
      const pm = new maplibregl.Marker({ element: pEl, draggable: true, anchor: 'center' })
        .setLngLat([district.lon, district.lat])
        .addTo(map);
      pm.on('dragend', () => {
        const { lat, lng } = pm.getLngLat();
        pointAt(lat, lng);
      });
      pointerRef.current = pm;
      assess(district.lat, district.lon, 'hq');

      map.on('click', (e) => {
        if (e.originalEvent?.target?.closest?.('.maplibregl-marker')) return;
        pointAt(e.lngLat.lat, e.lngLat.lng);
      });

      readyRef.current = true;
      setStatus({ state: 'ready', message: '' });
      try { map.resize(); } catch (_) {}

      // "ant path" dash animation — pure direction cue, no data claim
      const seq = [
        [0, 4, 3], [0.5, 4, 2.5], [1, 4, 2], [1.5, 4, 1.5], [2, 4, 1],
        [2.5, 4, 0.5], [3, 4, 0], [0, 0.5, 3, 3.5], [0, 1, 3, 3], [0, 1.5, 3, 2.5],
        [0, 2, 3, 2], [0, 2.5, 3, 1.5], [0, 3, 3, 1], [0, 3.5, 3, 0.5],
      ];
      let step = 0;
      dashRef.current = setInterval(() => {
        step = (step + 1) % seq.length;
        try { map.setPaintProperty('route-flow', 'line-dasharray', seq[step]); } catch (_) {}
      }, 90);
    };

    map.on('load', setup);
    map.on('styledata', setup);
    map.on('idle', setup);
    map.on('pitchend', () => setPitch(Math.round(map.getPitch())));

    return () => {
      if (dashRef.current) clearInterval(dashRef.current);
      if (ro) ro.disconnect();
      stopTracking();
      try { map.remove(); } catch (_) {}
      mapRef.current = null;
      readyRef.current = false;
      pointerRef.current = null;
      hotspotRefs.current = [];
      assessQ.current = { inFlight: false, pending: null, lastSent: null, lastSentAt: 0 };
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [district?.name, district?.state]);

  // the district's live riskiest / moderate / safest points — redrawn on every scan
  const hot = live?.hotspots;
  useEffect(() => {
    const map = mapRef.current;
    if (!map || status.state !== 'ready') return;
    hotspotRefs.current.forEach((m) => m.remove());
    hotspotRefs.current = [];
    HOTSPOT_KINDS.forEach((kind) => {
      const h = hot?.[kind];
      if (!h) return;
      const el = hotspotElement(h);
      el.addEventListener('click', (ev) => {
        ev.stopPropagation();
        pointAt(h.lat, h.lon, kind);
      });
      hotspotRefs.current.push(
        new maplibregl.Marker({ element: el, anchor: 'bottom' }).setLngLat([h.lon, h.lat]).addTo(map)
      );
    });
  }, [hot, status.state, pointAt]);

  // push updated overlays without rebuilding the map
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !readyRef.current) return;
    try {
      if (corridors && map.getSource('corridors')) map.getSource('corridors').setData(corridors);
      if (route && map.getSource('route')) map.getSource('route').setData(route);
    } catch (_) { /* style not ready yet */ }
  }, [corridors, route]);

  const setView = useCallback((p) => {
    const map = mapRef.current;
    if (!map) return;
    map.easeTo({ pitch: p, duration: 800 });
    setPitch(p);
  }, []);

  /** Frame the whole district (every scanned point lies inside this box). */
  const bbox = live?.bbox;
  const showExtent = useCallback(() => {
    const map = mapRef.current;
    if (!map || !bbox) return;
    map.fitBounds([[bbox[0], bbox[1]], [bbox[2], bbox[3]]], { padding: 70, pitch: 45, duration: 1600 });
    setPitch(45);
  }, [bbox]);

  /** Fly to one of the live points and assess it there. */
  const goTo = useCallback((kind) => {
    const map = mapRef.current;
    const h = hot?.[kind];
    if (!map || !h) return;
    flyToGround(map, { center: [h.lon, h.lat], zoom: 14.5, pitch: 60, duration: 2200, essential: true },
      h.elevation_m);
    setPitch(60);
    pointAt(h.lat, h.lon, kind);
  }, [hot, pointAt]);

  if (!district) return null;
  const band = score != null ? bandForScore(score) : null;
  const alertOn = !!live?.alert?.active;

  const job = point.job;
  const res = point.data;
  const resBand = res && res.risk_level !== 'UNKNOWN' ? bandForLevel(res.risk_level, res.ensemble_score) : null;

  const copyJob = () => {
    if (!job) return;
    navigator.clipboard?.writeText(`${job.lat.toFixed(5)}, ${job.lon.toFixed(5)}`);
    toast.success('Coordinates copied');
  };

  return (
    <div className="fixed inset-0 z-50 bg-void-950/95 backdrop-blur-sm flex flex-col">
      {/* header */}
      <div className="flex items-center justify-between px-5 py-3 border-b border-white/10 bg-void-900/90">
        <div className="min-w-0">
          <div className="flex items-center gap-2.5">
            <h2 className="font-display text-lg font-bold text-white truncate">{district.name}</h2>
            {band && (
              <span className="px-2 py-0.5 rounded-full text-[10px] font-bold font-display"
                title={hot?.riskiest ? 'Riskiest live point in the district' : 'Point assessment'}
                style={{ color: band.hex, backgroundColor: `rgba(${band.rgb},0.15)`, border: `1px solid rgba(${band.rgb},0.4)` }}>
                {hot?.riskiest ? 'LIVE RISKIEST ' : ''}{band.label.toUpperCase()} · {(score <= 1 ? score * 100 : score).toFixed(0)}
              </span>
            )}
            {alertOn && (
              <span className="px-2 py-0.5 rounded-full text-[10px] font-bold font-display flex items-center gap-1
                               bg-neon-red/20 border border-neon-red/60 text-neon-red animate-pulse">
                <FaBell /> ALERT MODE · {live.alert.level} since {timeAgo(live.alert.since)}
              </span>
            )}
          </div>
          <p className="text-[11px] text-gray-400 truncate">{district.address}</p>
          <p className="text-[10px] text-gray-600 font-mono">
            HQ {district.lat.toFixed(4)}°N {district.lon.toFixed(4)}°E
            {live && ` · ${live.n_scored.toLocaleString()} of ${live.n_points.toLocaleString()} points scanned live`}
            {live?.scored_at && ` · ${timeAgo(live.scored_at)}`}
            {nextScanAt && ` · next scan ${timeUntil(nextScanAt)}`}
          </p>
        </div>
        <div className="flex items-center gap-2 shrink-0">
          {bbox && (
            <button onClick={showExtent} title="Frame the whole district"
              className="px-2.5 py-1.5 rounded-lg text-[10px] font-mono border bg-white/5 border-white/10
                         text-gray-300 hover:text-white flex items-center gap-1.5 transition-all">
              <FaExpand /> Whole district
            </button>
          )}
          {hot?.riskiest && (
            <button onClick={() => goTo('riskiest')} title="Fly to and assess the riskiest live point"
              className="px-2.5 py-1.5 rounded-lg text-[10px] font-mono border bg-white/5 border-white/10
                         text-gray-300 hover:text-white flex items-center gap-1.5 transition-all">
              <FaMountain /> Riskiest point
            </button>
          )}
          {[0, 45, 70].map((p) => (
            <button key={p} onClick={() => setView(p)}
              className={`px-2.5 py-1.5 rounded-lg text-[10px] font-mono border transition-all ${
                pitch === p ? 'bg-neon-cyan/20 border-neon-cyan text-neon-cyan'
                            : 'bg-white/5 border-white/10 text-gray-400 hover:text-white'}`}>
              {p === 0 ? '2D' : `${p}°`}
            </button>
          ))}
          <button onClick={onClose}
            className="px-3 py-1.5 rounded-lg bg-white/5 border border-white/15 text-gray-200
                       text-xs hover:bg-white/10 transition-all">
            Close ✕
          </button>
        </div>
      </div>

      {/* map */}
      <div className="relative flex-1 min-h-0">
        <div ref={containerRef}
          style={{ position: 'absolute', top: 0, right: 0, bottom: 0, left: 0 }} />

        {status.state !== 'ready' && (
          <div className="absolute inset-0 z-20 flex flex-col items-center justify-center gap-3 pointer-events-none">
            {status.state === 'loading' ? (
              <>
                <div className="w-12 h-12 rounded-full border-2 border-neon-cyan/20 border-t-neon-cyan animate-spin" />
                <span className="text-[11px] font-mono uppercase tracking-widest text-gray-500">
                  Loading OpenStreetMap &amp; terrain…
                </span>
              </>
            ) : (
              <span className="text-sm text-neon-red">{status.message}</span>
            )}
          </div>
        )}

        {/* legend / live strip */}
        <div className="absolute top-3 left-3 z-10 px-3 py-2.5 rounded-xl bg-void-900/90 backdrop-blur-md
                        border border-white/10 space-y-2 max-w-[230px] max-h-[calc(100%-1.5rem)] overflow-y-auto">
          {/* the district's live riskiest / moderate / safest points */}
          <div className="space-y-1.5 pb-2 border-b border-white/10">
            <div className="flex items-center justify-between">
              <span className="text-[9px] uppercase tracking-widest text-gray-500 font-display">Live district points</span>
              {live?.stale && <span className="text-[9px] font-bold text-neon-amber">STALE</span>}
            </div>
            {!hot && <p className="text-[10px] text-gray-500">This district hasn&apos;t been scanned yet.</p>}
            {hot && HOTSPOT_KINDS.map((k) => {
              const h = hot[k];
              if (!h) return null;
              const b = bandForScore(h.score);
              return (
                <button key={k} onClick={() => goTo(k)} title="Fly there and assess it"
                  className={`w-full text-left rounded-lg px-1.5 py-1 hover:bg-white/5 ${h.stale ? 'opacity-50' : ''}`}>
                  <div className="flex items-center gap-2 text-[10px]">
                    <span className="w-3 h-3 rounded-full shrink-0" style={{ background: KIND_STYLE[k].hex }} />
                    <span className="text-gray-200 w-14">{KIND_STYLE[k].label}</span>
                    <span className="font-mono font-bold" style={{ color: b.hex }}>{Math.round(h.score * 100)}</span>
                    <span className="text-gray-500 truncate">{b.label} · {fmt(h.slope_deg, 0)}°</span>
                  </div>
                  <div className="text-[9px] text-gray-500 font-mono pl-5">{changeText(h.delta, h.moved_km)}</div>
                </button>
              );
            })}
            {live && (
              <p className="text-[9px] text-gray-500 leading-snug">
                Picked from all {live.n_points.toLocaleString()} points of the district (~1.1 km grid, DEM slope each,
                live weather &amp; precursors per ~25 km block), rescanned every 2 h — scanned {timeAgo(live.scored_at)}.
                Relative to this district: riskiest = max, safest = min, moderate = nearest the median
                ({fmt(live.stats?.median != null ? live.stats.median * 100 : null, 0)}).
              </p>
            )}
          </div>

          <div className="text-[9px] uppercase tracking-widest text-gray-500 font-display">OpenStreetMap · 3D</div>
          <div className="space-y-1 text-[10px] text-gray-300">
            {OSM_ROAD_LEGEND.map((r) => (
              <div key={r.label} className="flex items-center gap-2">
                <span className="w-3 h-1.5 rounded" style={{ background: r.color, outline: '1px solid rgba(0,0,0,0.35)' }} /> {r.label}
              </div>
            ))}
            <div className="flex items-center gap-2"><span className="w-3 h-2 rounded-sm" style={{ background: '#d9d0c9' }} /> 3D buildings · names on POIs</div>
            <div className="flex items-center gap-2"><span className="w-3 h-1 rounded bg-neon-cyan" /> Evacuation route</div>
            <div className="flex items-center gap-2"><span className="w-3 h-2 rounded-sm" style={{ background: '#aad3df' }} /> Water bodies / rivers</div>
            <div className="flex items-center gap-2"><span className="w-3 h-px" style={{ background: '#a0845c' }} /> Contours (major labelled, m)</div>
            <div className="flex items-center gap-2"><span className="w-3 h-px border-t border-dashed" style={{ borderColor: '#9e6c9c' }} /> State / district boundary</div>
            <div className="flex items-center gap-2">
              <span className="flex gap-0.5">
                <span className="w-1.5 h-2 rounded-sm" style={{ background: '#add19e' }} />
                <span className="w-1.5 h-2 rounded-sm" style={{ background: '#eef0d5' }} />
                <span className="w-1.5 h-2 rounded-sm" style={{ background: '#e0dfdf' }} />
              </span>
              Forest · farmland · built-up
            </div>
          </div>
          {weather && (
            <div className="pt-2 border-t border-white/10">
              <div className="text-[9px] uppercase tracking-widest text-gray-500 font-display mb-1">
                Live conditions
              </div>
              <div className="flex items-center gap-1.5 text-[10px] text-gray-300">
                <span className="relative flex h-1.5 w-1.5">
                  <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-neon-cyan opacity-75" />
                  <span className="relative inline-flex rounded-full h-1.5 w-1.5 bg-neon-cyan" />
                </span>
                {weather.condition || '—'} · {weather.rainfall_24h ?? 0} mm/24h · {weather.temp ?? '—'}°C
              </div>
            </div>
          )}
          <p className="text-[9px] text-gray-400 leading-snug pt-2 border-t border-white/10">
            <span className="text-neon-amber font-semibold">Note:</span> route dashes show
            direction of travel, not live traffic — no public live-vehicle feed
            exists for this region.
          </p>
        </div>

        {/* pointer assessment + live GPS */}
        <div className="absolute top-3 right-3 z-10 w-[270px] max-w-[calc(100%-1.5rem)] px-3 py-2.5 rounded-xl
                        bg-void-900/90 backdrop-blur-md border border-white/10 space-y-2.5">
          <div className="flex items-center justify-between gap-2">
            <span className="text-[9px] uppercase tracking-widest text-gray-500 font-display">Point assessment</span>
            <button
              onClick={tracking ? stopTracking : startTracking}
              aria-pressed={tracking}
              className={`map-pill text-[10px] ${tracking ? 'is-active' : ''}`}
              title="Follow this device's live GPS and assess each new position"
            >
              <FaLocationArrow className={tracking ? 'animate-pulse' : ''} />
              {tracking ? 'Tracking GPS' : 'Track live GPS'}
            </button>
          </div>

          {job && (
            <div className="space-y-0.5">
              <div className="flex items-center justify-between">
                <span className="font-mono text-[12px] text-neon-cyan font-semibold">
                  {job.lat.toFixed(5)}°N, {job.lon.toFixed(5)}°E
                </span>
                <button onClick={copyJob} className="text-gray-500 hover:text-neon-cyan text-[10px]" title="Copy coordinates">
                  <FaCopy />
                </button>
              </div>
              <div className="text-[10px] text-gray-400">
                {SOURCE_LABEL[job.source] || 'Pointer'}
                {job.source === 'gps' && gpsFix
                  ? ` · ±${Math.round(gpsFix.accuracy)} m · fix ${gpsFix.at.toLocaleTimeString()}`
                  : ''}
              </div>
            </div>
          )}

          {point.state === 'loading' && !res && (
            <div className="flex items-center gap-2 text-[11px] text-gray-400">
              <FaSpinner className="animate-spin text-neon-cyan" /> Running ensemble…
            </div>
          )}
          {point.state === 'error' && <p className="text-[11px] text-neon-red">{point.message}</p>}

          {res && (
            <div className={`space-y-1.5 transition-opacity ${point.state === 'loading' ? 'opacity-50' : ''}`}>
              <div className="flex items-baseline gap-2">
                <span className="font-display text-2xl font-bold" style={{ color: resBand?.hex || '#94a3b8' }}>
                  {resBand ? Math.round(res.ensemble_score * 100) : '—'}
                </span>
                <span className="text-xs font-bold" style={{ color: resBand?.hex || '#94a3b8' }}>{res.risk_level}</span>
                {point.state === 'loading' && <FaSpinner className="animate-spin text-neon-cyan text-[10px] ml-auto" />}
              </div>
              {res.terrain && (
                <div className="text-[10px] text-gray-400 font-mono">
                  slope {res.terrain.slope_deg ?? '—'}°
                  {res.terrain.elevation_m != null && ` · ${res.terrain.elevation_m} m asl`}
                  {res.terrain.resolution_m ? ` · ${res.terrain.resolution_m} m DEM` : ' · coarse grid slope'}
                  <div className="font-sans text-gray-500">weather &amp; precursors: this spot’s ~5 km cell</div>
                </div>
              )}
              {res.recommendation && (
                <p className="text-[10px] text-gray-300 leading-snug line-clamp-3" title={res.recommendation}>
                  {res.recommendation}
                </p>
              )}
              {point.at && (
                <div className="text-[9px] text-gray-600 font-mono">
                  assessed {point.at.toLocaleTimeString()} · {Object.keys(res.individual_predictions || {}).length} models
                </div>
              )}
            </div>
          )}

          <p className="text-[9px] text-gray-500 leading-snug border-t border-white/10 pt-2">
            Drag the pointer, click the map or one of the live points, or track live GPS to assess any spot.
          </p>
        </div>
      </div>
    </div>
  );
};

export default DistrictMap;
