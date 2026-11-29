import React, { useEffect, useRef, useState, useCallback } from 'react';
import maplibregl from 'maplibre-gl';
import 'maplibre-gl/dist/maplibre-gl.css';
import { bandForScore, RISK_BANDS } from '../utils/helpers';
import {
  GLYPHS,
  SPRITE,
  FONT,
  osmSource,
  satelliteSource,
  demSource,
  contourSource,
  hillshadeLayer,
  waterLayers,
  placeLabelLayers,
  contourLayers,
  osmLayers,
  OSM_ROADS_FIRST,
  OSM_LABELS_FIRST,
  hotspotsGeoJSON,
  hotspotLayers,
  hotspotPopupHtml,
  flyToGround,
} from '../utils/mapStyle';

/**
 * Style is built inline rather than fetched. Two reasons: a hosted style JSON
 * added ~20s to first paint here, and we want imagery (not a vector basemap) as
 * the globe surface.
 *
 * Two basemaps in one style, handed over by zoom: satellite imagery for the
 * globe and the state view, then — from district zoom (OSM_FROM) — the
 * OpenStreetMap vector map in 3D: roads with names, extruded buildings, POIs,
 * peaks, contours, over the DEM terrain. Every overlay is zoom-gated (MapLibre
 * skips a source whose layers are all out of range), so the spinning globe
 * requests no OSM, DEM or contour tiles.
 */
const OSM_FROM = 9.5;          // OSM starts dissolving in here…
const OSM_FADE = 0.9;          // …and is opaque this many zoom levels later
const SAT_LABELS_MAX = 10;     // white-on-imagery labels hand over to OSM's

const osm = osmLayers({ minzoom: OSM_FROM, fade: OSM_FADE });
const [CONTOUR_LINE, CONTOUR_LABEL] = contourLayers({
  color: '#a0845c', majorColor: '#8a6d45', opacity: 0.5, minzoom: 11,
  labelMinzoom: 13, labelColor: '#7a5d38', halo: '#f2efe9',
});
const satOnly = (layers) => layers.map((l) => ({ ...l, maxzoom: SAT_LABELS_MAX }));

const GLOBE_STYLE = {
  version: 8,
  glyphs: GLYPHS,
  sprite: SPRITE,
  sources: {
    satellite: satelliteSource(),
    osm: osmSource(),
    'hillshade-dem': demSource(),
    contours: contourSource(),
  },
  layers: [
    { id: 'space', type: 'background', paint: { 'background-color': '#04070f' } },
    // imagery stops (and stops fetching) once the OSM map is opaque
    { id: 'satellite', type: 'raster', source: 'satellite', maxzoom: OSM_FROM + OSM_FADE + 0.6 },
    ...osm.base,
    hillshadeLayer({
      minzoom: 5,
      exaggeration: ['interpolate', ['linear'], ['zoom'], 9, 0.3, 11, 0.4],
      highlight: ['interpolate', ['linear'], ['zoom'], 9, 'rgba(255,255,255,0.06)', 11, 'rgba(255,255,255,0.3)'],
      shadow: ['interpolate', ['linear'], ['zoom'], 9, 'rgba(0,0,0,0.55)', 11, 'rgba(70,55,40,0.4)'],
      accent: ['interpolate', ['linear'], ['zoom'], 9, 'rgba(0,0,0,0)', 11, 'rgba(0,0,0,0.12)'],
    }),
    CONTOUR_LINE,
    ...satOnly(waterLayers({ fill: null, outline: '#6fd3ef', outlineOpacity: 0.6, river: '#5ec8ff', riverOpacity: 0.65, minzoom: 6 })),
    ...osm.waterways,
    ...osm.roads,
    ...osm.buildings,
    CONTOUR_LABEL,
    ...satOnly(placeLabelLayers({ minzoom: 5, minorColor: '#e2e8f0', stateColor: '#cbd5e1', halo: '#000000', haloWidth: 1.8 })),
    ...osm.labels,
  ],
};

// Night-side space at globe zoom, daylight over the OSM map at district zoom.
const zoomSky = (lo, hi) => ['interpolate', ['linear'], ['zoom'], 6, lo, 10.5, hi];
const GLOBE_SKY = {
  'sky-color': zoomSky('#04070f', '#8fb9e0'),
  'sky-horizon-blend': 0.6,
  'horizon-color': zoomSky('#0a1a33', '#dfe9f2'),
  'horizon-fog-blend': 0.6,
  'fog-color': zoomSky('#05070f', '#eef2f5'),
  'fog-ground-blend': zoomSky(0.7, 0.55),
  'atmosphere-blend': ['interpolate', ['linear'], ['zoom'], 0, 1, 5, 1, 8, 0],
};

const EARTH_R = 6371;

/** Geodesic circle polygon (~radiusKm) so the footprint is true metres, not pixels. */
const circlePolygon = (lat, lon, radiusKm = 5, steps = 48) => {
  const coords = [];
  const latR = (lat * Math.PI) / 180;
  for (let i = 0; i <= steps; i++) {
    const brg = (i / steps) * 2 * Math.PI;
    const dLat = (radiusKm / EARTH_R) * Math.cos(brg);
    const dLon = ((radiusKm / EARTH_R) * Math.sin(brg)) / Math.cos(latR);
    coords.push([lon + (dLon * 180) / Math.PI, lat + (dLat * 180) / Math.PI]);
  }
  return [coords];
};

const UNSCORED_COLOR = '#475569';   // slate — "not assessed", NOT "low risk"

const toFeatures = (points = []) =>
  points
    .filter((p) => Number.isFinite(p.lat) && Number.isFinite(p.lon))
    .map((p) => {
      // Distinguish "scored 0" from "never scored". Rendering an unassessed
      // district in green would claim a safety result we do not have.
      const scored = p.score != null && Number.isFinite(Number(p.score));
      const s100 = scored ? (p.score <= 1 ? p.score * 100 : p.score) : null;
      const band = scored ? bandForScore(s100) : null;
      const alert = !!p.alertLevel;
      return {
        type: 'Feature',
        geometry: { type: 'Polygon', coordinates: circlePolygon(p.lat, p.lon, p.radius_km || 5) },
        properties: {
          name: p.name || '',
          state: p.state || '',
          address: p.address || '',
          lat: p.lat,
          lon: p.lon,
          scored,
          alert,
          score: scored ? Math.round(s100) : -1,
          label: `${alert ? `ALERT ${p.alertLevel} · ` : ''}${p.name || ''}  ${scored ? Math.round(s100) : '–'}`,
          level: scored ? band.key : 'UNSCORED',
          color: scored ? band.hex : UNSCORED_COLOR,
          // Height encodes severity; unassessed stays a low disc so it reads as
          // a placeholder rather than a result.
          height: scored ? 150 + s100 * 45 : 60,
          opacity: scored ? 0.45 : 0.18,
        },
      };
    });

const EMPTY = { type: 'FeatureCollection', features: [] };

const GlobeMap = ({
  points = [],
  hotspots = [],       // each district's live riskiest / moderate / safest point
  focus = null,        // { lat, lon, zoom?, pitch? }
  autoRotate = true,
  onPointClick = null,
  height = '100%',
}) => {
  const containerRef = useRef(null);
  const mapRef = useRef(null);
  const rotateRef = useRef(autoRotate);
  const rafRef = useRef(null);
  const readyRef = useRef(false);
  const roRef = useRef(null);
  const styleTimerRef = useRef(null);
  const pulseRef = useRef(null);
  const popupRef = useRef(null);
  const onClickRef = useRef(onPointClick);
  onClickRef.current = onPointClick;

  // 'loading' | 'ready' | 'error' — drives the on-canvas status overlay so a
  // failure is visible instead of presenting as an empty black panel.
  const [status, setStatus] = useState({ state: 'loading', message: '' });
  const [basemap, setBasemap] = useState('satellite');

  rotateRef.current = autoRotate;

  // ---------------------------------------------------------------- init
  useEffect(() => {
    if (mapRef.current || !containerRef.current) return;

    let map;
    try {
      map = new maplibregl.Map({
        container: containerRef.current,
        style: GLOBE_STYLE,
        center: [93.0, 26.0],
        zoom: 2.2,
        pitch: 0,
        bearing: 0,
        attributionControl: false,
        maxPitch: 85,
      });
    } catch (err) {
      console.error('[GlobeMap] construction failed', err);
      setStatus({ state: 'error', message: String(err?.message || err) });
      return undefined;
    }
    mapRef.current = map;
    if (process.env.NODE_ENV !== 'production') window.__globeMap = map;  // dev inspection

    // Only surface HARD failures. MapLibre emits routine 'error' events for
    // things like missing glyph ranges, which must not blank the whole view.
    map.on('error', (e) => {
      const msg = String(e?.error?.message || e?.error || 'unknown map error');
      // cosmetic, keep going — incl. a contour/DEM tile that timed out
      if (/glyph|sprite|tile|404|timed out/i.test(msg)) {
        console.warn('[GlobeMap] map warning:', msg);
        return;
      }
      console.error('[GlobeMap] map error:', msg);
      setStatus((s) => (s.state === 'ready' ? s : { state: 'error', message: msg }));
    });

    // The panel is laid out by flexbox after mount, so the canvas can be sized
    // 0x0 at construction time. Without this the map renders nothing at all.
    let ro;
    if (typeof ResizeObserver !== 'undefined') {
      ro = new ResizeObserver(() => {
        try { map.resize(); } catch (_) { /* map torn down */ }
      });
      ro.observe(containerRef.current);
    }
    roRef.current = ro;

    // Last-resort style fallback. Deliberately generous: swapping the style
    // ABORTS an in-flight load and restarts from scratch, so a short timeout
    // actively makes a merely-slow basemap worse. Measured cold load of the
    // Carto style here is ~20s, hence 45s.
    styleTimerRef.current = setTimeout(() => {
      if (readyRef.current) return;
      console.warn('[GlobeMap] style still not ready after 45s — trying demotiles');
      try {
        map.setStyle('https://demotiles.maplibre.org/style.json');
      } catch (err) {
        console.error('[GlobeMap] fallback style failed', err);
      }
    }, 45000);

    map.addControl(new maplibregl.NavigationControl({ visualizePitch: true }), 'bottom-right');
    map.addControl(new maplibregl.AttributionControl({
      compact: true,
      customAttribution: '&copy; <a href="https://www.openstreetmap.org/copyright" target="_blank">OpenStreetMap</a> contributors · OpenFreeMap',
    }), 'bottom-left');

    // Terrain is meaningless at globe zoom and its DEM tiles are the single
    // biggest thing delaying first paint — attach it only once the user is
    // actually close enough to see relief, then leave it attached.
    const attachTerrain = () => {
      if (map.getTerrain?.() || map.getZoom() < 7) return;
      try {
        if (!map.getSource('terrain-dem')) map.addSource('terrain-dem', demSource());
        map.setTerrain({ source: 'terrain-dem', exaggeration: 1.4 });
      } catch (e) {
        console.warn('[GlobeMap] terrain unavailable', e);
      }
    };
    const trackBasemap = () => setBasemap(map.getZoom() >= OSM_FROM + OSM_FADE / 2 ? 'osm' : 'satellite');
    map.on('zoomend', attachTerrain);
    map.on('moveend', attachTerrain);
    map.on('zoomend', trackBasemap);
    map.on('moveend', trackBasemap);

    // Set up exactly once, as soon as the STYLE is parsed. Deliberately not
    // gated on 'load': that also waits for every initial tile, which measured
    // ~20s cold here and left the user staring at a spinner over a map that
    // was already perfectly renderable.
    let didSetup = false;
    const setup = () => {
      if (didSetup || !map.isStyleLoaded?.()) return;
      didSetup = true;

      // --- globe projection (MapLibre GL v5) ---
      try {
        map.setProjection({ type: 'globe' });
      } catch (e) {
        console.warn('[GlobeMap] globe projection unavailable, using mercator', e);
      }

      // --- atmosphere, then daylight over the OSM map ---
      try {
        map.setSky(GLOBE_SKY);
      } catch (e) {
        /* sky is cosmetic — ignore on unsupported styles */
      }

      // The demotiles fallback style has none of the OSM layers.
      const before = (id) => (map.getLayer(id) ? id : undefined);

      // --- district footprints (HQ discs) ---
      map.addSource('risk-zones', { type: 'geojson', data: EMPTY });
      // flat tinted disc (visible when zoomed out / low pitch) — under the roads
      map.addLayer({
        id: 'risk-fill',
        type: 'fill',
        source: 'risk-zones',
        paint: {
          'fill-color': ['get', 'color'],
          // `zoom` must be the direct input of a top-level interpolate/step —
          // it cannot be nested inside another expression such as `*`.
          'fill-opacity': [
            'interpolate', ['linear'], ['zoom'],
            3, ['*', ['get', 'opacity'], 1.2],
            9, ['*', ['get', 'opacity'], 0.6],
            11, ['*', ['get', 'opacity'], 0.12],
          ],
        },
      }, before(OSM_ROADS_FIRST));
      map.addLayer({
        id: 'risk-outline',
        type: 'line',
        source: 'risk-zones',
        paint: {
          'line-color': ['get', 'color'],
          'line-width': ['interpolate', ['linear'], ['zoom'], 3, 0.8, 10, 2.2],
          'line-opacity': 0.9,
          'line-dasharray': [3, 2],
        },
      }, before(OSM_ROADS_FIRST));

      // --- live points: every district's riskiest / moderate / safest ---
      map.addSource('live-sites', { type: 'geojson', data: EMPTY });
      hotspotLayers({ source: 'live-sites', minzoom: 5.5, fullLabelZoom: 9.5 })
        .forEach((l) => map.addLayer(l, before(OSM_LABELS_FIRST)));

      // --- alert mode: pulsing ring round every district in alert ---
      map.addLayer({
        id: 'risk-alert-ring',
        type: 'line',
        source: 'risk-zones',
        filter: ['==', ['get', 'alert'], true],
        paint: { 'line-color': '#ef4444', 'line-width': 3, 'line-opacity': 0.9, 'line-blur': 1 },
      });

      // 3D column — appears as you zoom in, height encodes risk; it dissolves
      // before district zoom so it never stands over the street map.
      map.addLayer({
        id: 'risk-extrusion',
        type: 'fill-extrusion',
        source: 'risk-zones',
        minzoom: 6,
        maxzoom: 11,
        paint: {
          'fill-extrusion-color': ['get', 'color'],
          'fill-extrusion-height': ['get', 'height'],
          'fill-extrusion-base': 0,
          'fill-extrusion-opacity': ['interpolate', ['linear'], ['zoom'], 6, 0.45, 9.5, 0.4, 10.5, 0],
        },
        filter: ['==', ['get', 'scored'], true],   // only raise columns for real results
      });

      // --- labels ---
      map.addSource('risk-labels', { type: 'geojson', data: EMPTY });
      map.addLayer({
        id: 'risk-label',
        type: 'symbol',
        source: 'risk-labels',
        minzoom: 4.5,
        maxzoom: 11,
        layout: {
          'text-field': ['get', 'label'],
          // must name a stack OpenFreeMap serves; the default stack 404s
          'text-font': FONT,
          'text-size': ['interpolate', ['linear'], ['zoom'], 5, 10, 11, 14],
          'text-offset': [0, -1.2],
          'text-allow-overlap': false,
          'symbol-sort-key': ['case', ['get', 'alert'], 0, 1],
        },
        paint: {
          'text-color': ['case', ['get', 'alert'], '#fecaca', '#e8f4ff'],
          'text-halo-color': ['case', ['get', 'alert'], '#7f1d1d', '#05070f'],
          'text-halo-width': 1.6,
        },
      });

      readyRef.current = true;
      clearTimeout(styleTimerRef.current);
      try { map.resize(); } catch (_) { /* noop */ }
      setStatus({ state: 'ready', message: '' });
      map.fire('lews.ready');

      // Globe projection needs real GPU shaders. On software renderers
      // (SwiftShader/llvmpipe — headless CI, VMs, some locked-down laptops) it
      // never loads a single tile and the user just sees black. Verified:
      // mercator loads fine on the same machine. So watchdog it and downgrade
      // rather than present an empty map. The test is "no imagery tile at
      // all" — not "every tile loaded" (isStyleLoaded), which on a slow
      // connection flattened a perfectly working globe.
      setTimeout(() => {
        try {
          if (!mapRef.current) return;
          const stillGlobe = mapRef.current.getProjection?.()?.type === 'globe';
          if (stillGlobe && satTiles === 0) {
            console.warn('[GlobeMap] globe projection not rendering — downgrading to mercator');
            mapRef.current.setProjection({ type: 'mercator' });
            setStatus({ state: 'ready', message: '' });
          }
        } catch (_) { /* map gone */ }
      }, 12000);
    };

    let satTiles = 0;             // imagery tiles delivered — see the watchdog in setup()
    map.on('sourcedata', (e) => { if (e.sourceId === 'satellite' && e.tile) satTiles += 1; });

    map.on('load', setup);        // normal path
    map.on('styledata', setup);   // fires far earlier; guarded by isStyleLoaded()
    map.on('idle', setup);        // belt-and-braces

    // One click handler, in priority order: a live site shows its reading; a
    // district disc/column opens that district.
    const handleClick = (e) => {
      if (!readyRef.current) return;
      const hit = (ids) => {
        const layers = ids.filter((id) => map.getLayer(id));
        return layers.length ? map.queryRenderedFeatures(e.point, { layers })[0] : null;
      };
      const site = hit(['live-sites-dot']);
      if (site) {
        popupRef.current?.remove();
        popupRef.current = new maplibregl.Popup({ offset: 10, maxWidth: '280px' })
          .setLngLat(site.geometry.coordinates)
          .setHTML(hotspotPopupHtml(site.properties))
          .addTo(map);
        return;
      }
      const f = hit(['risk-fill', 'risk-extrusion']);
      if (!f) return;
      const p = f.properties || {};
      if (onClickRef.current) {
        onClickRef.current({
          name: p.name, state: p.state, address: p.address,
          lat: Number(p.lat), lon: Number(p.lon),
          score: Number(p.score), level: p.level,
        });
      }
    };
    map.on('click', handleClick);
    ['risk-fill', 'risk-extrusion', 'live-sites-dot'].forEach((id) => {
      map.on('mouseenter', id, () => { map.getCanvas().style.cursor = 'pointer'; });
      map.on('mouseleave', id, () => { map.getCanvas().style.cursor = ''; });
    });

    // pause rotation while the user is interacting
    const pause = () => { rotateRef.current = false; };
    map.on('mousedown', pause);
    map.on('touchstart', pause);
    map.on('wheel', pause);

    return () => {
      clearTimeout(styleTimerRef.current);
      if (pulseRef.current) clearInterval(pulseRef.current);
      popupRef.current?.remove();
      if (roRef.current) { roRef.current.disconnect(); roRef.current = null; }
      try { map.remove(); } catch (_) { /* already gone */ }
      mapRef.current = null;
      readyRef.current = false;
    };
  }, []);

  // ------------------------------------------------------- auto rotation
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    let last = performance.now();

    const tick = (now) => {
      const dt = (now - last) / 1000;
      last = now;
      if (rotateRef.current && map.getZoom() < 5 && !map.isMoving()) {
        const c = map.getCenter();
        map.setCenter([c.lng + dt * 4.5, c.lat]); // ~4.5 deg/sec
      }
      rafRef.current = requestAnimationFrame(tick);
    };
    rafRef.current = requestAnimationFrame(tick);
    return () => rafRef.current && cancelAnimationFrame(rafRef.current);
  }, []);

  // -------------------------------------------------------- data updates
  const pushData = useCallback(() => {
    const map = mapRef.current;
    if (!map || !map.getSource || !map.getSource('risk-zones')) return;
    const feats = toFeatures(points);
    map.getSource('risk-zones').setData({ type: 'FeatureCollection', features: feats });
    map.getSource('risk-labels').setData({
      type: 'FeatureCollection',
      features: feats.map((f) => ({
        type: 'Feature',
        geometry: { type: 'Point', coordinates: [f.properties.lon, f.properties.lat] },
        properties: f.properties,
      })),
    });

    // Alert-mode pulse: only animates while some district is in alert.
    const anyAlert = feats.some((f) => f.properties.alert);
    if (anyAlert && !pulseRef.current) {
      let t = 0;
      pulseRef.current = setInterval(() => {
        t += 0.12;
        const k = (Math.sin(t) + 1) / 2;
        try {
          map.setPaintProperty('risk-alert-ring', 'line-width', 2 + k * 6);
          map.setPaintProperty('risk-alert-ring', 'line-opacity', 0.35 + k * 0.6);
        } catch (_) { /* style reloading */ }
      }, 60);
    } else if (!anyAlert && pulseRef.current) {
      clearInterval(pulseRef.current);
      pulseRef.current = null;
    }
  }, [points]);

  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    if (readyRef.current) pushData();
    else map.once('lews.ready', pushData);
  }, [pushData]);

  const pushSites = useCallback(() => {
    const src = mapRef.current?.getSource?.('live-sites');
    if (src) src.setData(hotspotsGeoJSON(hotspots));
  }, [hotspots]);

  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    if (readyRef.current) pushSites();
    else map.once('lews.ready', pushSites);
  }, [pushSites]);

  // ---------------------------------------------------------- fly to focus
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !focus || !Number.isFinite(focus.lat)) return;
    const go = () => {
      rotateRef.current = false;
      // Land on the target's real ground elevation when we know it, so a
      // valley-to-ridge flight can't end with the camera inside the terrain.
      flyToGround(map, {
        center: [focus.lon, focus.lat],
        zoom: focus.zoom ?? 11,
        pitch: focus.pitch ?? 62,
        bearing: focus.bearing ?? -20,
        duration: focus.duration ?? 3200,
        essential: true,
      }, focus.elevation);
    };
    if (readyRef.current) go();
    else map.once('lews.ready', go);
  }, [focus]);

  return (
    <div className="relative w-full" style={{ height, minHeight: 420 }}>
      {/* Sizing MUST be inline. MapLibre stamps its own `maplibregl-map` class on
          this element, and maplibre-gl.css (imported after Tailwind) sets
          `position: relative` — which beats a Tailwind `absolute` class and
          collapses the div to height 0, leaving a blank 950x300 canvas. */}
      <div
        ref={containerRef}
        className="rounded-xl overflow-hidden"
        style={{ position: 'absolute', top: 0, right: 0, bottom: 0, left: 0 }}
      />

      {status.state !== 'ready' && (
        <div className="absolute inset-0 z-20 flex flex-col items-center justify-center
                        gap-3 pointer-events-none px-6 text-center">
          {status.state === 'loading' ? (
            <>
              <div className="w-12 h-12 rounded-full border-2 border-neon-cyan/20
                              border-t-neon-cyan animate-spin" />
              <span className="text-[11px] font-mono uppercase tracking-widest text-gray-500">
                Initialising globe…
              </span>
            </>
          ) : (
            <>
              <span className="text-neon-red text-2xl">⚠</span>
              <span className="text-sm text-neon-red font-semibold">Globe failed to load</span>
              <span className="text-[11px] text-gray-400 font-mono max-w-md break-words">
                {status.message}
              </span>
              <span className="text-[10px] text-gray-600">
                Check the browser console for <span className="font-mono">[GlobeMap]</span> entries.
              </span>
            </>
          )}
        </div>
      )}

      {/* risk band legend */}
      <div className="absolute top-3 left-3 z-10 px-3 py-2 rounded-xl bg-void-900/85 backdrop-blur-md
                      border border-white/10 shadow-glass">
        <div className="text-[9px] uppercase tracking-widest text-gray-500 font-display mb-1.5">
          Live risk score
        </div>
        <div className="space-y-1">
          {RISK_BANDS.map((b) => (
            <div key={b.key} className="flex items-center gap-2">
              <span className="w-3 h-3 rounded-sm" style={{ backgroundColor: b.hex, boxShadow: `0 0 8px ${b.hex}` }} />
              <span className="text-[10px] text-gray-300 font-mono w-12">{b.range}</span>
              <span className="text-[10px] text-gray-500">{b.label}</span>
            </div>
          ))}
          <div className="pt-1 mt-1 border-t border-white/10 text-[10px] text-gray-400 leading-snug">
            Dots: each district&apos;s riskiest (large),<br />moderate &amp; safest live point
          </div>
          <div className="flex items-center gap-2">
            <span className="w-3 h-3 rounded-full border-2 border-gray-400 opacity-50" />
            <span className="text-[10px] text-gray-400">Stale score</span>
          </div>
          <div className="flex items-center gap-2">
            <span className="w-3 h-3 rounded-full border-2 border-neon-red animate-pulse" />
            <span className="text-[10px] text-neon-red font-semibold">Alert mode</span>
          </div>
        </div>
      </div>

      {/* which basemap is showing */}
      {status.state === 'ready' && (
        <div className="absolute top-3 right-3 z-10 px-2.5 py-1 rounded-lg bg-void-900/85 backdrop-blur-md
                        border border-white/10 text-[10px] font-mono text-gray-300">
          {basemap === 'osm'
            ? 'OpenStreetMap · 3D terrain · buildings'
            : 'Satellite · zoom to a district for OpenStreetMap 3D'}
        </div>
      )}
    </div>
  );
};

export default GlobeMap;
