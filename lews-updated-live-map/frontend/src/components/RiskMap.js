import React, { useState, useCallback, useMemo, useRef, useEffect } from 'react';
import Map, {
  Marker,
  Popup,
  NavigationControl,
  FullscreenControl,
  GeolocateControl,
  ScaleControl,
  AttributionControl,
  Source,
  Layer,
} from 'react-map-gl/maplibre';
import 'maplibre-gl/dist/maplibre-gl.css';
import { FaCrosshairs, FaRoad, FaSatellite, FaMoon, FaMountain, FaFire, FaDotCircle, FaPhoneAlt } from 'react-icons/fa';
import RiskBadge from './RiskBadge';
import { NER_CENTER, RISK_BANDS, bandForLevel, fmt, timeAgo, toScore100 } from '../utils/helpers';
import {
  GLYPHS,
  SKY,
  osmSource,
  satelliteSource,
  demSource,
  contourSource,
  hillshadeLayer,
  waterLayers,
  contourLayers,
  boundaryLayer,
  roadLayers,
  roadLabelLayers,
  buildingLayer,
  placeLabelLayers,
  changeText,
} from '../utils/mapStyle';

const BACKGROUND = { id: 'background', type: 'background', paint: { 'background-color': '#05070f' } };

const DARK_ROAD_COLORS = [
  'match', ['get', 'class'],
  'motorway', '#2de2f0',
  'trunk', '#22c7d9',
  'primary', '#1aa9bd',
  'secondary', '#168a9c',
  'tertiary', '#126f7e',
  '#0e5563',
];

/** Every style shares the OSM vector, DEM and contour sources — only paint differs. */
const vectorStyle = ({ base, sources = {}, theme }) => {
  const [contourLine, contourLabel] = contourLayers(theme.contours);
  return {
    version: 8,
    glyphs: GLYPHS,
    sources: {
      osm: osmSource(),
      dem: demSource(),
      'hillshade-dem': demSource(),
      contours: contourSource(),
      ...sources,
    },
    layers: [
      ...base,
      hillshadeLayer(theme.hillshade),
      ...waterLayers(theme.water),
      contourLine,
      boundaryLayer(theme.boundary),
      ...roadLayers(theme.roads),
      contourLabel,
      buildingLayer(theme.buildings),
      ...roadLabelLayers(theme.roadLabels),
      ...placeLabelLayers(theme.places),
    ],
    sky: SKY,
  };
};

export const MAP_STYLES = {
  streets: {
    id: 'streets',
    name: 'Streets & Buildings (OSM vector)',
    icon: FaRoad,
    style: vectorStyle({
      base: [BACKGROUND],
      theme: {
        hillshade: { exaggeration: 0.5, highlight: 'rgba(150,190,230,0.16)', accent: 'rgba(0,0,0,0.4)' },
        water: { fill: '#0c2740', river: '#1f5d8c' },
        contours: { color: '#5b7185', majorColor: '#8aa0b4', opacity: 0.45 },
        boundary: { color: '#8b93a7', opacity: 0.5 },
        roads: {},
        roadLabels: { halo: '#05070f' },
        buildings: {},
        places: {},
      },
    }),
  },
  satellite: {
    id: 'satellite',
    name: 'Satellite Hybrid',
    icon: FaSatellite,
    style: vectorStyle({
      base: [BACKGROUND, { id: 'satellite', type: 'raster', source: 'satellite' }],
      sources: { satellite: satelliteSource() },
      theme: {
        hillshade: { exaggeration: 0.25, highlight: 'rgba(255,255,255,0.06)', shadow: 'rgba(0,0,0,0.55)', accent: 'rgba(0,0,0,0)' },
        // imagery already shows water — just trace it
        water: { fill: null, outline: '#6fd3ef', outlineOpacity: 0.55, river: '#5ec8ff', riverOpacity: 0.6 },
        contours: { color: '#ffffff', majorColor: '#ffffff', opacity: 0.28, labelColor: '#ffffff', halo: '#000000' },
        boundary: { color: '#ffffff', opacity: 0.6 },
        roads: { casingOpacity: 0.6 },
        roadLabels: { halo: '#000000' },
        buildings: {},
        places: { minorColor: '#f1f5f9', stateColor: '#e2e8f0', halo: '#000000', haloWidth: 2 },
      },
    }),
  },
  dark: {
    id: 'dark',
    name: 'Dark Operations',
    icon: FaMoon,
    style: vectorStyle({
      base: [BACKGROUND],
      theme: {
        hillshade: { exaggeration: 0.45, highlight: 'rgba(0,240,255,0.09)', accent: 'rgba(0,50,70,0.45)' },
        water: { fill: '#071b2b', river: '#0f4c69' },
        contours: { color: '#0f4a52', majorColor: '#177a85', opacity: 0.7, labelColor: '#3fb8c6' },
        boundary: { color: '#1b7584', opacity: 0.75 },
        roads: { colors: DARK_ROAD_COLORS, opacity: 0.85, casingOpacity: 0.5 },
        roadLabels: { color: '#7fe7f2', refColor: '#00f0ff', halo: '#05070f' },
        buildings: {
          color: ['interpolate', ['linear'], ['coalesce', ['get', 'render_height'], 6], 0, '#0d2a33', 40, '#15505c'],
          opacity: 0.55,
        },
        places: { color: '#9befff', minorColor: '#5fa9b5', stateColor: '#3c8894' },
      },
    }),
  },
};

const TERRAIN = { source: 'dem', exaggeration: 1.2 };

// Each style exists in a flat and a terrain variant, built once so the object
// identity is stable (react-map-gl calls setStyle whenever it changes). The
// variant handed to setStyle must match the live terrain state: style diffs
// compare against map.getTerrain(), and MapLibre 5.24's diff `setTerrain` op
// calls map.setTerrain with the Style as `this`, throws, and falls back to a
// full style rebuild — which, while 3D terrain is active, crashes the render
// loop (terrainDepth -> style.projection undefined). So terrain itself is only
// ever toggled through the `terrain` prop, never through a style swap.
const STYLE_VARIANTS = Object.fromEntries(
  Object.values(MAP_STYLES).map((s) => [s.id, { flat: s.style, terrain: { ...s.style, terrain: TERRAIN } }])
);
const styleFor = (id, withTerrain) => STYLE_VARIANTS[id][withTerrain ? 'terrain' : 'flat'];

const HEAT_POINTS_ID = 'risk-heat-points';
const SITE_POINTS_ID = 'risk-sites';

// Recorded landslides (red dots): GSI field-validated inventory (small) and
// dated NASA-catalogue events (larger, white ring; thicker ring if fatal).
const SLIDE_GSI_ID = 'recorded-gsi';
const SLIDE_NASA_ID = 'recorded-nasa';
const slideGsiLayer = {
  id: SLIDE_GSI_ID,
  type: 'circle',
  filter: ['==', ['get', 'src'], 'gsi'],
  paint: {
    'circle-radius': ['interpolate', ['linear'], ['zoom'], 5, 1.8, 9, 3.4, 13, 6],
    'circle-color': '#dc2626',
    'circle-opacity': 0.8,
    'circle-stroke-color': '#450a0a',
    'circle-stroke-width': 0.5,
  },
};
const slideNasaLayer = {
  id: SLIDE_NASA_ID,
  type: 'circle',
  filter: ['==', ['get', 'src'], 'nasa'],
  paint: {
    'circle-radius': ['interpolate', ['linear'], ['zoom'], 5, 3, 9, 5.5, 13, 9],
    'circle-color': '#ff2d2d',
    'circle-opacity': 0.95,
    'circle-stroke-color': '#ffffff',
    'circle-stroke-width': ['case', ['>', ['coalesce', ['get', 'fatalities'], 0], 0], 2, 1],
  },
};
const SLIDE_IDS = [SLIDE_GSI_ID, SLIDE_NASA_ID];

// Live risk field: the riskiest live point of every ~5 km cell, coloured by its
// rank in the latest scan (absolute scores stay in the popup).
const LIVE_FIELD_ID = 'live-field';
const LIVE_RANK_COLOR = ['step', ['get', 'pct'], '#22c55e', 0.6, '#eab308', 0.85, '#f97316', 0.95, '#ef4444'];
const liveFieldLayer = {
  id: LIVE_FIELD_ID,
  type: 'circle',
  layout: { 'circle-sort-key': ['get', 'pct'] },        // reddest drawn on top
  paint: {
    'circle-radius': ['interpolate', ['linear'], ['zoom'],
      5, ['case', ['>=', ['get', 'pct'], 0.95], 3.2, 2],
      8, ['case', ['>=', ['get', 'pct'], 0.95], 5, 3.4],
      11, ['case', ['>=', ['get', 'pct'], 0.95], 8, 6]],
    'circle-color': LIVE_RANK_COLOR,
    'circle-opacity': ['case', ['>=', ['get', 'pct'], 0.6], 0.95, 0.55],
    'circle-stroke-color': '#05070f',
    'circle-stroke-width': ['case', ['>=', ['get', 'pct'], 0.95], 0.8, 0.3],
  },
};

// Whole covered region (Darjeeling/Sikkim hills to eastern Arunachal), so the
// first view shows every site. Centred on the pin at a fixed zoom, the
// Sikkim/Darjeeling cluster — the riskiest sites in the monsoon — sat off-screen.
const COVERED_BOUNDS = [[88.0, 21.9], [97.5, 29.6]];

// Sites are drawn as a GL circle layer, not DOM <Marker>s. With terrain on,
// every DOM marker does a synchronous gl.readPixels depth test up to every
// 100 ms (Marker._updateOpacity -> terrain.depthAtPoint); across ~540 sites
// that stalled the page for minutes whenever the camera moved.
const siteHaloLayer = {
  id: 'risk-sites-halo',
  type: 'circle',
  filter: ['==', ['get', 'urgent'], true],
  paint: {
    'circle-radius': ['interpolate', ['linear'], ['zoom'], 5, 9, 9, 15, 13, 22],
    'circle-color': ['get', 'color'],
    'circle-opacity': 0.25,
    'circle-blur': 0.6,
  },
};

const siteLayer = {
  id: SITE_POINTS_ID,
  type: 'circle',
  // riskiest drawn last, so a dense cluster shows its worst site on top
  layout: { 'circle-sort-key': ['get', 'rank'] },
  paint: {
    'circle-radius': ['interpolate', ['linear'], ['zoom'], 5, 4, 9, 7, 13, 10],
    'circle-color': ['get', 'color'],
    'circle-stroke-color': '#05070f',
    'circle-stroke-width': 1.5,
    'circle-opacity': 0.95,
  },
};

const heatLayer = {
  id: 'risk-heat',
  type: 'heatmap',
  paint: {
    'heatmap-weight': ['get', 'weight'],
    'heatmap-intensity': ['interpolate', ['linear'], ['zoom'], 5, 0.8, 12, 2.2],
    'heatmap-radius': ['interpolate', ['linear'], ['zoom'], 5, 18, 9, 38, 13, 70],
    // same green → red ramp as the risk bands
    'heatmap-color': [
      'interpolate', ['linear'], ['heatmap-density'],
      0, 'rgba(0,0,0,0)',
      0.15, 'rgba(34,197,94,0.45)',
      0.35, 'rgba(59,130,246,0.6)',
      0.55, 'rgba(234,179,8,0.75)',
      0.75, 'rgba(249,115,22,0.85)',
      1, 'rgba(239,68,68,0.95)',
    ],
    'heatmap-opacity': ['interpolate', ['linear'], ['zoom'], 12, 0.85, 15, 0.45],
  },
};

// Corridor + route layer specs.
//
// These are hoisted to module scope so their object identity is stable. They
// used to be rebuilt inside the component body on every render — and `onMove`
// calls setViewState on every animation frame, so react-map-gl re-diffed all
// four layer specs continuously while the user panned.
const corridorLayer = {
  id: 'corridor-lines',
  type: 'line',
  paint: {
    'line-width': ['interpolate', ['linear'], ['zoom'], 6, 2, 12, 5, 16, 8],
    'line-color': [
      'match', ['get', 'status'],
      'open', '#22c55e',
      'watch', '#eab308',
      'seasonal', '#f97316',
      'restricted', '#f97316',
      'high', '#ef4444',
      // Impassable corridors read RED, same as high risk. They previously fell
      // through to the blue "unknown" fallback and looked benign.
      'closed', '#ef4444',
      'blocked', '#ef4444',
      '#3b82f6', // unknown
    ],
    'line-opacity': 0.85,
  },
};

const corridorCasing = {
  id: 'corridor-casing',
  type: 'line',
  paint: {
    'line-width': ['interpolate', ['linear'], ['zoom'], 6, 4, 12, 8, 16, 12],
    'line-color': '#000000',
    'line-opacity': 0.6,
  },
};

const routeCasing = {
  id: 'route-casing',
  type: 'line',
  layout: { 'line-cap': 'round', 'line-join': 'round' },
  paint: {
    'line-width': ['interpolate', ['linear'], ['zoom'], 6, 6, 12, 12, 16, 18],
    'line-color': '#000000',
    'line-opacity': 0.55,
  },
};

const routeLine = {
  id: 'route-line',
  type: 'line',
  layout: { 'line-cap': 'round', 'line-join': 'round' },
  paint: {
    'line-width': ['interpolate', ['linear'], ['zoom'], 6, 3, 12, 6, 16, 10],
    'line-color': '#00f0ff',
    'line-opacity': 0.95,
    'line-dasharray': [1.5, 1.2],
  },
};

// Small clickable cores so popups still work while the pins are hidden.
const heatPointLayer = {
  id: HEAT_POINTS_ID,
  type: 'circle',
  minzoom: 7,
  paint: {
    'circle-radius': ['interpolate', ['linear'], ['zoom'], 7, 2.5, 12, 5, 16, 8],
    'circle-color': ['get', 'color'],
    'circle-stroke-color': '#05070f',
    'circle-stroke-width': 1,
    'circle-opacity': 0.9,
  },
};

const RiskMap = ({
  areas = [],
  height = '100%',
  onLocationSelect,
  interactive = true,
  selectedId = null,
  activePin = null, // { lat, lon }
  onPinDrag = null, // (coords) => void
  showDraggablePin = true,
  corridorsGeoJSON = null,
  routeGeoJSON = null, // GeoJSON FeatureCollection with a LineString
  predictionMarker = null, // { lat, lon, color, level }
  // Sentinel-1 snapshot the CNN-2D scored: { key, url, bbox: [w,s,e,n], footprint (GeoJSON), visible, label }
  satelliteOverlay = null,
  focusBounds = null, // { bounds: [w,s,e,n], nonce } — fit the view to it whenever nonce changes
  recordedSlides = null, // GeoJSON of recorded landslides (red dots)
  onAlertRequest = null, // (target) => void — "Alert SDMA for this dot"
  liveField = null,      // /districts/live/field payload (live risk dots)
}) => {
  const mapRef = useRef(null);
  const lastDragEndRef = useRef(0);
  const [selectedStyle, setSelectedStyle] = useState('streets');
  const [terrainOn, setTerrainOn] = useState(true);
  const [heatOn, setHeatOn] = useState(false);
  const [slidesOn, setSlidesOn] = useState(false);   // static catalogue dots: opt-in
  const [liveOn, setLiveOn] = useState(true);
  const [hoverPoint, setHoverPoint] = useState(false);
  const liveFieldData = useMemo(() => {
    if (!liveField?.lat?.length) return null;
    const dn = liveField.districts || [];
    return {
      type: 'FeatureCollection',
      features: liveField.lat.map((lat, i) => {
        const d = dn[liveField.district_index[i]] || {};
        return {
          type: 'Feature',
          geometry: { type: 'Point', coordinates: [liveField.lon[i], lat] },
          properties: { score: liveField.score[i], pct: liveField.pct[i], district: d.district, state: d.state },
        };
      }),
    };
  }, [liveField]);
  const interactiveIds = useMemo(
    () => [heatOn ? HEAT_POINTS_ID : SITE_POINTS_ID,
      ...(liveOn && liveFieldData ? [LIVE_FIELD_ID] : []),
      ...(slidesOn && recordedSlides ? SLIDE_IDS : [])],
    [heatOn, slidesOn, recordedSlides, liveOn, liveFieldData],
  );
  // Chosen at switch time (not derived from terrainOn) so toggling terrain
  // never triggers a setStyle — see STYLE_VARIANTS.
  const [mapStyle, setMapStyle] = useState(() => styleFor('streets', true));
  const [viewState, setViewState] = useState(() => {
    // Opened on a place (e.g. an alert from the feed): start zoomed in there.
    // The load event — which waits for every style/terrain resource and can
    // take seconds — only refines it, instead of the map sitting zoomed out.
    const b = focusBounds?.bounds;
    if (b) return { latitude: (b[1] + b[3]) / 2, longitude: (b[0] + b[2]) / 2, zoom: 12 };
    return {
      latitude: activePin?.lat ?? NER_CENTER.lat,
      longitude: activePin?.lon ?? NER_CENTER.lon,
      zoom: 6, // replaced by the fit to COVERED_BOUNDS once the map loads
    };
  });
  const [popup, setPopup] = useState(null);
  const [userLocation, setUserLocation] = useState(null);

  // Sync viewState when activePin is explicitly updated from outside.
  // `!= null` + finite check, not truthiness: lat 0 / lon 0 are valid.
  useEffect(() => {
    if (Number.isFinite(activePin?.lat) && Number.isFinite(activePin?.lon)) {
      setViewState((prev) => ({
        ...prev,
        latitude: activePin.lat,
        longitude: activePin.lon,
      }));
    }
  }, [activePin?.lat, activePin?.lon]);

  const focusedRef = useRef(null);      // last bounds we were asked to show
  useEffect(() => {
    const b = focusBounds?.bounds;
    if (!b) return;
    focusedRef.current = b;
    const map = mapRef.current;
    if (map) map.fitBounds([[b[0], b[1]], [b[2], b[3]]], { padding: 90, duration: 1200, maxZoom: 13 });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [focusBounds?.nonce]);

  // First load fits the covered region — unless a focus (e.g. a quick GPS
  // fix) already came in, which the late load event must not undo.
  const handleLoad = useCallback((evt) => {
    const b = focusedRef.current;
    if (b) evt.target.fitBounds([[b[0], b[1]], [b[2], b[3]]], { padding: 90, duration: 0, maxZoom: 13 });
    else evt.target.fitBounds(COVERED_BOUNDS, { padding: 24, duration: 0 });
  }, []);

  const satBboxData = useMemo(() => {
    const b = satelliteOverlay?.bbox;
    if (!b) return null;
    return {
      type: 'Feature', properties: {},
      geometry: { type: 'Polygon', coordinates: [[[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]], [b[0], b[1]]]] },
    };
  }, [satelliteOverlay?.bbox]);

  const satFootprintData = useMemo(() => (
    satelliteOverlay?.footprint
      ? { type: 'Feature', properties: {}, geometry: satelliteOverlay.footprint }
      : null
  ), [satelliteOverlay?.footprint]);

  const selectStyle = (id) => {
    setSelectedStyle(id);
    setMapStyle(styleFor(id, terrainOn));
  };

  const toggleTerrain = () => {
    const next = !terrainOn;
    // Only the `terrain` prop changes here. Swapping mapStyle too made
    // react-map-gl run setStyle (while the OLD terrain was still live) before
    // setTerrain, hitting the MapLibre diff bug above and crashing the map.
    // mapStyle may now be the other variant; that's harmless because setStyle
    // only runs when mapStyle changes, and selectStyle() picks the variant that
    // matches the live terrain.
    setTerrainOn(next);
    // Relief is invisible top-down — tilt in so switching it on shows something.
    const map = mapRef.current;
    if (next && map && map.getPitch() < 20) map.easeTo({ pitch: 55, duration: 900 });
  };

  // Click handler to move pin and evaluate location
  const handleClick = useCallback(
    (evt) => {
      // heatmap mode: a click on a site core opens its popup instead of moving the pin
      const hit = evt.features && evt.features[0];
      if (hit && hit.layer?.id === LIVE_FIELD_ID) {
        const [lon, lat] = hit.geometry.coordinates;
        setPopup({ ...hit.properties, kind: 'live', lat, lon });
        return;
      }
      if (hit && SLIDE_IDS.includes(hit.layer?.id)) {
        const [lon, lat] = hit.geometry.coordinates;
        setPopup({ ...hit.properties, kind: 'recorded', lat, lon });
        return;
      }
      if (hit) {
        const area = areas.find((a) => String(a.id) === String(hit.properties.id));
        if (area) {
          setPopup(area);
          return;
        }
      }
      if (!interactive) return;
      // Releasing a dragged pin can also fire a map click at the cursor (a few
      // px off the pin's tip) — the drag already placed the pin.
      if (Date.now() - lastDragEndRef.current < 500) return;
      const { lng, lat } = evt.lngLat;
      if (onLocationSelect) {
        onLocationSelect({ lat, lon: lng }, 'click');
      }
      if (onPinDrag) {
        onPinDrag({ lat, lon: lng }, 'click');
      }
    },
    [areas, interactive, onLocationSelect, onPinDrag]
  );

  // Drag marker handler
  const handleMarkerDrag = useCallback(
    (evt) => {
      lastDragEndRef.current = Date.now();
      const { lng, lat } = evt.lngLat;
      if (onPinDrag) {
        onPinDrag({ lat, lon: lng }, 'drag');
      }
    },
    [onPinDrag]
  );

  // Handle geolocation event (the map's own locate control)
  const handleGeolocate = useCallback(
    (e) => {
      const coords = { lat: e.coords.latitude, lon: e.coords.longitude, accuracy: e.coords.accuracy };
      setUserLocation(coords);
      if (onPinDrag) {
        onPinDrag(coords, 'gps');
      }
      if (onLocationSelect) {
        onLocationSelect(coords, 'gps');
      }
    },
    [onPinDrag, onLocationSelect]
  );

  // Site points. Points without finite coordinates are dropped — MapLibre
  // throws on a NaN lngLat, and the popup below called `popup.lat.toFixed(3)`
  // directly.
  const siteData = useMemo(
    () => ({
      type: 'FeatureCollection',
      features: areas
        .filter((a) => Number.isFinite(a.lat) && Number.isFinite(a.lon))
        .map((a) => {
          const band = bandForLevel(a.risk, a.probability);
          return {
            type: 'Feature',
            geometry: { type: 'Point', coordinates: [a.lon, a.lat] },
            properties: {
              id: a.id,
              color: band.hex,
              rank: a.probability ?? -1,
              urgent: ['HIGH', 'SEVERE', 'CRITICAL'].includes(band.key),
            },
          };
        }),
    }),
    [areas]
  );

  const selectedLayer = useMemo(() => ({
    id: 'risk-sites-selected',
    type: 'circle',
    filter: ['==', ['get', 'id'], selectedId ?? ''],
    paint: {
      'circle-radius': ['interpolate', ['linear'], ['zoom'], 5, 8, 9, 11, 13, 14],
      'circle-color': ['get', 'color'],
      'circle-stroke-color': '#ffffff',
      'circle-stroke-width': 2.5,
    },
  }), [selectedId]);

  // Heatmap input: each scored site weighted by its live risk. Unscored sites
  // are left out rather than given an invented weight.
  const heatData = useMemo(
    () => ({
      type: 'FeatureCollection',
      features: areas
        .filter((a) => Number.isFinite(a.lat) && Number.isFinite(a.lon)
          && a.probability != null && Number.isFinite(Number(a.probability)))
        .map((a) => {
          const band = bandForLevel(a.risk, a.probability);
          const weight = toScore100(a.probability) / 100;
          return {
            type: 'Feature',
            geometry: { type: 'Point', coordinates: [a.lon, a.lat] },
            properties: { id: a.id, weight: Math.min(1, Math.max(0.05, weight)), color: band.hex },
          };
        }),
    }),
    [areas]
  );

  return (
    <div className="relative w-full rounded-2xl overflow-hidden border border-white/10 shadow-2xl" style={{ height }}>
      <Map
        ref={mapRef}
        {...viewState}
        onMove={(evt) => setViewState(evt.viewState)}
        onLoad={handleLoad}
        onClick={handleClick}
        mapStyle={mapStyle}
        terrain={terrainOn ? TERRAIN : null}
        maxPitch={85}
        interactiveLayerIds={interactiveIds}
        onMouseEnter={() => setHoverPoint(true)}
        onMouseLeave={() => setHoverPoint(false)}
        cursor={hoverPoint ? 'pointer' : undefined}
        style={{ width: '100%', height: '100%' }}
        attributionControl={false}
      >
        <NavigationControl position="top-right" visualizePitch />
        <FullscreenControl position="top-right" />
        <GeolocateControl
          position="top-right"
          trackUserLocation={true}
          showUserLocation={true}
          positionOptions={{ enableHighAccuracy: true }}
          onGeolocate={handleGeolocate}
        />
        <ScaleControl position="bottom-right" unit="metric" maxWidth={110} />
        <AttributionControl position="bottom-right" compact />

        {/* Risk heatmap (optional) — slotted under the place labels */}
        {heatOn && (
          <Source id="risk-heat-data" type="geojson" data={heatData}>
            <Layer {...heatLayer} beforeId="state-label" />
            <Layer {...heatPointLayer} beforeId="state-label" />
          </Source>
        )}

        {/* Sentinel-1: the pass footprint (dashed), the exact 64x64 image the
            CNN-2D scored, and its 6 km outline */}
        {satFootprintData && (
          <Source id="s1-footprint" type="geojson" data={satFootprintData}>
            <Layer id="s1-footprint-fill" type="fill" paint={{ 'fill-color': '#fbbf24', 'fill-opacity': 0.04 }} />
            <Layer id="s1-footprint-line" type="line"
              paint={{ 'line-color': '#fbbf24', 'line-width': 1.5, 'line-dasharray': [3, 2], 'line-opacity': 0.85 }} />
          </Source>
        )}
        {satelliteOverlay?.url && satelliteOverlay.visible && satelliteOverlay.bbox && (
          <Source
            key={satelliteOverlay.key}
            id="s1-snapshot"
            type="image"
            url={satelliteOverlay.url}
            coordinates={[
              [satelliteOverlay.bbox[0], satelliteOverlay.bbox[3]],
              [satelliteOverlay.bbox[2], satelliteOverlay.bbox[3]],
              [satelliteOverlay.bbox[2], satelliteOverlay.bbox[1]],
              [satelliteOverlay.bbox[0], satelliteOverlay.bbox[1]],
            ]}
          >
            {/* Default (linear) resampling: 'nearest' renders an image source
                black. The caller passes a pre-upscaled image so pixels stay crisp. */}
            <Layer id="s1-snapshot-img" type="raster"
              paint={{ 'raster-opacity': 0.92, 'raster-fade-duration': 0 }} />
          </Source>
        )}
        {satBboxData && (
          // Marks the area when the image is hidden; the image carries its own
          // border (MapPage), since MapLibre stacks by add order, not JSX order.
          <Source id="s1-bbox" type="geojson" data={satBboxData}>
            <Layer id="s1-bbox-line" type="line" paint={{ 'line-color': '#00f0ff', 'line-width': 2 }} />
          </Source>
        )}

        {/* Recorded landslides (red dots), under the live site circles */}
        {slidesOn && recordedSlides && (
          <Source id="recorded-slides" type="geojson" data={recordedSlides}>
            <Layer {...slideGsiLayer} />
            <Layer {...slideNasaLayer} />
          </Source>
        )}

        {/* Live risk field: riskiest live point per ~5 km cell (under the district pins) */}
        {liveOn && liveFieldData && (
          <Source id="live-field-data" type="geojson" data={liveFieldData}>
            <Layer {...liveFieldLayer} />
          </Source>
        )}

        {/* Road Corridors GeoJSON lines */}
        {corridorsGeoJSON && (
          <Source id="corridors-data" type="geojson" data={corridorsGeoJSON}>
            <Layer {...corridorCasing} />
            <Layer {...corridorLayer} />
          </Source>
        )}

        {/* Suggested evacuation route */}
        {routeGeoJSON && (
          <Source id="route-data" type="geojson" data={routeGeoJSON}>
            <Layer {...routeCasing} />
            <Layer {...routeLine} />
          </Source>
        )}

        {/* Recorded sites, coloured by live risk (the heatmap replaces them) */}
        {!heatOn && (
          <Source id="risk-sites-data" type="geojson" data={siteData}>
            <Layer {...siteHaloLayer} />
            <Layer {...siteLayer} />
            <Layer {...selectedLayer} />
          </Source>
        )}

        {/* Ensemble assessment marker (risk-coloured) */}
        {predictionMarker && (
          <Marker latitude={predictionMarker.lat} longitude={predictionMarker.lon} anchor="center">
            <div className="relative flex items-center justify-center">
              <span
                className="absolute rounded-full animate-ping"
                style={{ width: 34, height: 34, backgroundColor: predictionMarker.color, opacity: 0.35 }}
              />
              <div
                className="rounded-full border-2 border-white"
                style={{
                  width: 18, height: 18, backgroundColor: predictionMarker.color,
                  boxShadow: `0 0 14px ${predictionMarker.color}`,
                }}
                title={`Assessed risk: ${predictionMarker.level}`}
              />
            </div>
          </Marker>
        )}

        {/* Live Draggable Pointer */}
        {showDraggablePin && activePin && (
          <Marker
            latitude={activePin.lat}
            longitude={activePin.lon}
            anchor="bottom"
            draggable={true}
            onDragEnd={handleMarkerDrag}
          >
            <div className="flex flex-col items-center cursor-grab active:cursor-grabbing group">
              <div className="px-2 py-0.5 rounded bg-black/85 border border-neon-cyan text-[10px] font-mono text-neon-cyan shadow-lg whitespace-nowrap mb-1 animate-bounce">
                Slide me anywhere!
              </div>
              <div className="relative">
                <span className="absolute -inset-2 rounded-full bg-neon-cyan/40 animate-ping pointer-events-none" />
                <div className="w-8 h-8 rounded-full bg-black/70 border-2 border-neon-cyan flex items-center justify-center shadow-[0_0_15px_#00f0ff]">
                  <FaCrosshairs className="text-neon-cyan text-sm" />
                </div>
              </div>
            </div>
          </Marker>
        )}

        {/* User Real GPS Marker (if located) */}
        {userLocation && (
          <Marker latitude={userLocation.lat} longitude={userLocation.lon} anchor="center">
            <div className="relative flex items-center justify-center">
              <span className="absolute w-8 h-8 rounded-full bg-blue-500/30 animate-ping" />
              <div className="w-4 h-4 rounded-full bg-blue-500 border-2 border-white shadow-md shadow-blue-500" />
            </div>
          </Marker>
        )}

        {/* Popup */}
        {popup && (
          <Popup
            latitude={popup.lat}
            longitude={popup.lon}
            onClose={() => setPopup(null)}
            closeOnClick={false}
            // No fixed anchor: MapLibre flips the popup to stay in view. Pinned
            // above the point, a northern site's popup slid under the toolbar.
            offset={12}
            // MapLibre's default 240px cap clipped the right-hand values.
            maxWidth="300px"
          >
            {popup.kind === 'live' ? (
              <div className="p-3 w-[280px] text-gray-800">
                <div className="flex items-start justify-between gap-2 mb-1 pr-5">
                  <h4 className="font-semibold text-sm text-gray-900 leading-snug">
                    {popup.district ? `${popup.district} · live point` : 'Live risk point'}
                  </h4>
                  <RiskBadge score={popup.score} size="sm" pulse={popup.pct >= 0.95} />
                </div>
                <p className="text-[11px] text-gray-500 mb-2">{popup.state || ''} · ensemble, latest district scan</p>
                <div className="space-y-1 text-xs text-gray-600">
                  <div className="flex justify-between gap-3"><span>Live score</span>
                    <span className="font-mono font-bold">{fmt(popup.score * 100, 0)}%</span></div>
                  <div className="flex justify-between gap-3"><span>Rank now</span>
                    <span className={`font-mono font-bold ${popup.pct >= 0.95 ? 'text-red-700' : ''}`}>
                      top {Math.max(0.1, (1 - popup.pct) * 100).toFixed(popup.pct > 0.99 ? 1 : 0)}% of{' '}
                      {liveField?.points_scored?.toLocaleString() ?? '—'}
                    </span></div>
                  {liveField?.scored_at && (
                    <div className="flex justify-between gap-3"><span>Scanned</span>
                      <span className="font-mono">{timeAgo(liveField.scored_at)}</span></div>
                  )}
                  <div className="flex justify-between gap-3"><span>Coordinates</span>
                    <span className="font-mono text-[10px]">{fmt(popup.lat, 3)}, {fmt(popup.lon, 3)}</span></div>
                </div>
                {onAlertRequest && (
                  <button
                    onClick={() => {
                      onAlertRequest({
                        lat: popup.lat, lon: popup.lon, kind: 'live',
                        name: popup.district ? `${popup.district} live point` : 'Live risk point',
                        risk: bandForLevel(null, popup.score).key, probability: popup.score,
                        detail: `Live score ${Math.round(popup.score * 100)}% · top ${Math.max(0.1, (1 - popup.pct) * 100).toFixed(popup.pct > 0.99 ? 1 : 0)}% of the latest scan`,
                      });
                      setPopup(null);
                    }}
                    className="mt-2 w-full px-2 py-1.5 rounded-md bg-red-600 hover:bg-red-700 text-white text-xs font-semibold flex items-center justify-center gap-1.5"
                  >
                    <FaPhoneAlt /> Alert SDMA for this dot
                  </button>
                )}
              </div>
            ) : popup.kind === 'recorded' ? (
              <div className="p-3 w-[280px] text-gray-800">
                <div className="flex items-start justify-between gap-2 mb-1 pr-5">
                  <h4 className="font-semibold text-sm text-gray-900 leading-snug">
                    {popup.name || 'Recorded landslide'}
                  </h4>
                  <span className="shrink-0 px-1.5 py-0.5 rounded bg-red-600 text-white text-[9px] font-bold uppercase">
                    Recorded
                  </span>
                </div>
                <p className="text-[11px] text-gray-500 mb-2">
                  {popup.src === 'nasa' ? 'NASA Global Landslide Catalog' : 'GSI field-validated inventory'}
                  {popup.district ? ` · ${popup.district}` : ''}{popup.state ? ` · ${popup.state}` : ''}
                </p>
                <div className="space-y-1 text-xs text-gray-600">
                  {popup.date && (
                    <div className="flex justify-between gap-3"><span>Date</span><span className="font-mono">{popup.date}</span></div>
                  )}
                  {popup.trigger && (
                    <div className="flex justify-between gap-3"><span>Trigger</span><span className="font-mono">{String(popup.trigger).replace(/_/g, ' ')}</span></div>
                  )}
                  {popup.fatalities != null && (
                    <div className="flex justify-between gap-3"><span>Deaths</span>
                      <span className={`font-mono font-bold ${popup.fatalities > 0 ? 'text-red-700' : ''}`}>{popup.fatalities}</span></div>
                  )}
                  {(popup.material || popup.movement) && (
                    <div className="flex justify-between gap-3"><span>Type</span>
                      <span className="font-mono text-right">{[popup.material, popup.movement].filter(Boolean).join(' · ')}</span></div>
                  )}
                  <div className="flex justify-between gap-3">
                    <span>Coordinates</span>
                    <span className="font-mono text-[10px]">{fmt(popup.lat, 3)}, {fmt(popup.lon, 3)}</span>
                  </div>
                </div>
                {onAlertRequest && (
                  <button
                    onClick={() => {
                      onAlertRequest({
                        lat: popup.lat, lon: popup.lon, kind: 'recorded',
                        name: popup.name || 'Recorded landslide',
                        detail: `${popup.src === 'nasa' ? `NASA catalogue${popup.date ? `, ${popup.date}` : ''}` : 'GSI field-validated slide'}`
                          + `${popup.fatalities > 0 ? ` · ${popup.fatalities} deaths` : ''}`,
                      });
                      setPopup(null);
                    }}
                    className="mt-2 w-full px-2 py-1.5 rounded-md bg-red-600 hover:bg-red-700 text-white text-xs font-semibold flex items-center justify-center gap-1.5"
                  >
                    <FaPhoneAlt /> Alert SDMA for this dot
                  </button>
                )}
              </div>
            ) : (
            <div className="p-3 w-[280px] text-gray-800">
              {/* pr-5 keeps the badge clear of the popup's close button */}
              <div className="flex items-start justify-between gap-2 mb-1 pr-5">
                <h4 className="font-semibold text-sm text-gray-900 leading-snug">{popup.name}</h4>
                <RiskBadge level={popup.risk} score={popup.probability} size="sm" pulse />
              </div>
              {popup.state && (
                <p className="text-[11px] text-gray-500 mb-2">
                  {popup.district ? `${popup.district} district · ${popup.state}` : popup.state}
                </p>
              )}
              <div className="space-y-1 text-xs text-gray-600">
                <div className="flex justify-between gap-3">
                  <span>Live risk</span>
                  <span className={`font-mono font-bold text-right ${popup.stale ? 'text-red-700' : ''}`}>
                    {popup.probability != null
                      ? `${fmt(popup.probability * 100, 0)}%${popup.as_of ? ` · ${timeAgo(popup.as_of)}` : ''}${popup.stale ? ' · STALE' : ''}`
                      : 'not scored yet'}
                  </span>
                </div>
                {popup.kind && (
                  <div className="flex justify-between gap-3">
                    <span>Change</span>
                    <span className="font-mono text-right">{changeText(popup.delta, popup.moved_km)}</span>
                  </div>
                )}
                {(popup.event_date || popup.trigger) && (
                  <div className="flex justify-between gap-3">
                    <span>Recorded slide</span>
                    <span className="font-mono text-right">
                      {[popup.event_date, popup.trigger && popup.trigger.replace(/_/g, ' ')]
                        .filter(Boolean).join(' · ')}
                    </span>
                  </div>
                )}
                {popup.fatalities > 0 && (
                  <div className="flex justify-between gap-3">
                    <span>Fatalities</span>
                    <span className="font-mono">{popup.fatalities}</span>
                  </div>
                )}
                {popup.slope_deg != null && (
                  <div className="flex justify-between gap-3">
                    <span>Terrain</span>
                    <span className="font-mono">
                      {fmt(popup.slope_deg, 0)}° slope
                      {popup.elevation_m != null && ` · ${Math.round(popup.elevation_m).toLocaleString()} m`}
                    </span>
                  </div>
                )}
                {popup.rain_24h != null && (
                  <div className="flex justify-between gap-3">
                    <span>Rain 24 h / 7 d</span>
                    <span className="font-mono">{fmt(popup.rain_24h, 1)} / {fmt(popup.rain_7d, 0)} mm</span>
                  </div>
                )}
                <div className="flex justify-between gap-3">
                  <span>Coordinates</span>
                  <span className="font-mono text-[10px]">
                    {fmt(popup.lat, 3)}, {fmt(popup.lon, 3)}
                  </span>
                </div>
              </div>
              {onAlertRequest && (
                <button
                  onClick={() => {
                    onAlertRequest({
                      lat: popup.lat, lon: popup.lon, kind: 'site', name: popup.name,
                      risk: popup.risk, probability: popup.probability,
                      detail: [popup.district && `${popup.district} district`, popup.state].filter(Boolean).join(' · '),
                    });
                    setPopup(null);
                  }}
                  className="mt-2 w-full px-2 py-1.5 rounded-md bg-red-600 hover:bg-red-700 text-white text-xs font-semibold flex items-center justify-center gap-1.5"
                >
                  <FaPhoneAlt /> Alert SDMA for this dot
                </button>
              )}
            </div>
            )}
          </Popup>
        )}
      </Map>

      {/* Which satellite pass the overlay came from */}
      {satelliteOverlay?.label && (
        <div className="absolute top-14 left-3 z-10 glass-panel px-2.5 py-1.5 text-[10px] font-mono text-gray-200 flex items-center gap-2 max-w-[70%]">
          <FaSatellite className="text-neon-amber shrink-0" />
          <span className="truncate">{satelliteOverlay.label}</span>
        </div>
      )}

      {/* Top Left: Map Style Switcher (Streets / Satellite / Dark) + layer toggles */}
      <div className="absolute top-3 left-3 glass-panel p-1 flex items-center gap-1 z-10 text-xs">
        {Object.values(MAP_STYLES).map((s) => {
          const Icon = s.icon;
          return (
            <button
              key={s.id}
              onClick={() => selectStyle(s.id)}
              className={`map-pill ${selectedStyle === s.id ? 'is-active' : ''}`}
              title={s.name}
            >
              <Icon />
              <span className="hidden sm:inline">{s.name.split(' ')[0]}</span>
            </button>
          );
        })}
        <span className="w-px h-5 bg-white/10 mx-0.5" aria-hidden="true" />
        <button
          onClick={toggleTerrain}
          className={`map-pill ${terrainOn ? 'is-active' : ''}`}
          title="3D terrain relief (DEM, 1.2× exaggeration)"
          aria-pressed={terrainOn}
        >
          <FaMountain />
          <span className="hidden sm:inline">Terrain</span>
        </button>
        <button
          onClick={() => setHeatOn((v) => !v)}
          className={`map-pill ${heatOn ? 'is-active' : ''}`}
          title="Risk heatmap"
          aria-pressed={heatOn}
        >
          <FaFire />
          <span className="hidden sm:inline">Heat</span>
        </button>
        {liveFieldData && (
          <button
            onClick={() => setLiveOn((v) => !v)}
            className={`map-pill ${liveOn ? 'is-active' : ''}`}
            title="Live risk field: riskiest live point of every ~5 km cell from the latest district scan"
            aria-pressed={liveOn}
          >
            <span className="w-2.5 h-2.5 rounded-full bg-[#ef4444] shadow-[0_0_6px_#ef4444]" />
            <span className="hidden sm:inline">Live</span>
          </button>
        )}
        {recordedSlides && (
          <button
            onClick={() => setSlidesOn((v) => !v)}
            className={`map-pill ${slidesOn ? 'is-active' : ''}`}
            title="Recorded landslides: GSI field-validated inventory + NASA catalogue events (red dots)"
            aria-pressed={slidesOn}
          >
            <FaDotCircle className="text-red-500" />
            <span className="hidden sm:inline">Slides</span>
          </button>
        )}
      </div>

      {/* Bottom Road Corridors Legend */}
      <div className="absolute bottom-3 left-3 max-w-[65%] glass-panel px-3 py-2 flex flex-col gap-1.5 text-[10px] uppercase tracking-wider z-10">
        {heatOn && (
          <div className="flex items-center gap-1.5">
            <span className="text-gray-400 font-semibold flex items-center gap-1">
              <FaFire className="text-neon-amber" /> Risk density:
            </span>
            <span
              className="w-20 h-1.5 rounded"
              style={{ background: `linear-gradient(90deg, ${RISK_BANDS.map((b) => b.hex).join(', ')})` }}
            />
            <span className="text-gray-300">Low → Critical</span>
          </div>
        )}
        {liveOn && liveFieldData && (
          <div className="flex flex-wrap items-center gap-2 normal-case tracking-normal">
            <span className="text-gray-400 font-semibold uppercase tracking-wider">Live · rank in latest scan:</span>
            <span className="w-2.5 h-2.5 rounded-full bg-[#ef4444]" /><span className="text-gray-300">top 5%</span>
            <span className="w-2.5 h-2.5 rounded-full bg-[#f97316]" /><span className="text-gray-300">next 10%</span>
            <span className="w-2.5 h-2.5 rounded-full bg-[#eab308]" /><span className="text-gray-300">next 25%</span>
            <span className="w-2.5 h-2.5 rounded-full bg-[#22c55e]" /><span className="text-gray-300">rest</span>
            <span className="text-gray-500">
              · {liveField.cells.toLocaleString()} cells of {liveField.points_scored.toLocaleString()} points
              {liveField.scored_at ? ` · scanned ${timeAgo(liveField.scored_at)}` : ''}
              {liveField.score_quantiles ? ` · max ${Math.round(liveField.score_quantiles.max * 100)}%` : ''}
            </span>
          </div>
        )}
        {slidesOn && recordedSlides && (
          <div className="flex flex-wrap items-center gap-2 normal-case tracking-normal">
            <span className="w-2.5 h-2.5 rounded-full bg-[#ff2d2d] border border-white" />
            <span className="text-gray-300">NASA catalogue slide ({recordedSlides.counts?.nasa ?? '—'}, ring = fatal)</span>
            <span className="w-2 h-2 rounded-full bg-[#dc2626]" />
            <span className="text-gray-300">GSI field-validated slide ({recordedSlides.counts?.gsi?.toLocaleString() ?? '—'})</span>
          </div>
        )}
        <div className="flex flex-wrap items-center gap-3">
          <span className="text-gray-400 font-semibold flex items-center gap-1">
            <FaRoad className="text-neon-cyan" /> Corridors:
          </span>
          <div className="flex items-center gap-1">
            <span className="w-3 h-1 rounded bg-[#22c55e]" />
            <span className="text-gray-300">Open</span>
          </div>
          <div className="flex items-center gap-1">
            <span className="w-3 h-1 rounded bg-[#eab308]" />
            <span className="text-gray-300">Watch</span>
          </div>
          <div className="flex items-center gap-1">
            <span className="w-3 h-1 rounded bg-[#f97316]" />
            <span className="text-gray-300">Seasonal</span>
          </div>
          <div className="flex items-center gap-1">
            <span className="w-3 h-1 rounded bg-[#ef4444]" />
            <span className="text-gray-300">High Risk</span>
          </div>
        </div>
      </div>
    </div>
  );
};

export default RiskMap;
