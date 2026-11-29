/* ==========================================================================
   Shared cartography for every MapLibre view (RiskMap, GlobeMap, DistrictMap).
   All sources are free and keyless:
     - OpenFreeMap  — OSM vector tiles (OpenMapTiles schema) + glyphs
     - AWS Terrarium — DEM for terrain, hillshade and contour lines
     - Esri World Imagery — satellite raster
   Layer builders return plain style-spec objects so each map composes its own
   style inline (no remote style.json fetch → no ~20s first-paint stall).
   ========================================================================== */
import maplibregl from 'maplibre-gl';
import mlcontour from 'maplibre-contour';
import { bandForLevel, fmt, timeAgo } from './helpers';

export const TERRAIN_TILES = 'https://elevation-tiles-prod.s3.amazonaws.com/terrarium/{z}/{x}/{y}.png';
export const SATELLITE_TILES =
  'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}';
export const SATELLITE_ATTRIBUTION = 'Imagery &copy; Esri, Maxar, Earthstar Geographics';
export const OSM_VECTOR = 'https://tiles.openfreemap.org/planet';
export const GLYPHS = 'https://tiles.openfreemap.org/fonts/{fontstack}/{range}.pbf';
// OpenFreeMap's sprite: POI icons and road-number shields for the OSM layers.
export const SPRITE = 'https://tiles.openfreemap.org/sprites/ofm_f384/ofm';

// The only stacks OpenFreeMap serves — any other name 404s and the text vanishes.
export const FONT = ['Noto Sans Regular'];
export const FONT_BOLD = ['Noto Sans Bold'];
export const FONT_ITALIC = ['Noto Sans Italic'];

// Prefer English/Latin names: raw `name` in NER is often Bengali/Devanagari,
// which MapLibre cannot shape correctly.
export const NAME = ['coalesce', ['get', 'name:en'], ['get', 'name_en'], ['get', 'name:latin'], ['get', 'name']];

export const ROAD_COLORS = [
  'match', ['get', 'class'],
  'motorway', '#ff8a3d',
  'trunk', '#ffb03d',
  'primary', '#ffd93d',
  'secondary', '#9fe870',
  'tertiary', '#6fd3ef',
  '#8aa0b4',
];

export const SKY = {
  'sky-color': '#0a1a33',
  'sky-horizon-blend': 0.5,
  'horizon-color': '#12304f',
  'horizon-fog-blend': 0.6,
  'fog-color': '#05070f',
  'fog-ground-blend': 0.8,
};

// Daylight sky for the light OpenStreetMap basemap in 3D.
export const OSM_SKY = {
  'sky-color': '#8fb9e0',
  'sky-horizon-blend': 0.5,
  'horizon-color': '#dfe9f2',
  'horizon-fog-blend': 0.5,
  'fog-color': '#eef2f5',
  'fog-ground-blend': 0.55,
};

const OSM = 'osm';
export const osmSource = () => ({ type: 'vector', url: OSM_VECTOR });
export const satelliteSource = () => ({
  type: 'raster', tiles: [SATELLITE_TILES], tileSize: 256, maxzoom: 19,
  attribution: SATELLITE_ATTRIBUTION,
});
// Terrain and hillshade each get their own raster-dem source (same URL, so
// the browser cache serves the second fetch). MapLibre renders both worse —
// and warns — when a single source feeds both.
export const demSource = () => ({
  type: 'raster-dem', tiles: [TERRAIN_TILES], tileSize: 256,
  encoding: 'terrarium', maxzoom: 13,
});

/* ---------------------------------------------------------------- contours
   MapLibre has no native contour layer; maplibre-contour turns the DEM into
   contour vector tiles in a web worker, exposed through a custom protocol. */
const contourDem = new mlcontour.DemSource({
  url: TERRAIN_TILES,
  encoding: 'terrarium',
  maxzoom: 13,
  worker: true,
  cacheSize: 100,
  timeoutMs: 10000,
});
contourDem.setupMaplibre(maplibregl);
// maplibre-contour 0.1.1 creates `manager.loaded` for its worker handshake and
// never awaits it. When the worker takes >timeoutMs to boot (easy while the
// page, terrain and hillshade all load at once) it rejects "timed out" with no
// handler — the red "Uncaught runtime errors" overlay in dev. The worker still
// registers the manager on receipt, so contours keep working; this only
// consumes the stray rejection.
contourDem.manager?.loaded?.catch?.(() => {});

// [minor, major] interval in metres per zoom. NER slopes are steep, so the
// intervals are chosen to keep minor lines ≥ ~4 px apart on a 20° slope.
export const contourSource = () => ({
  type: 'vector',
  tiles: [contourDem.contourProtocolUrl({
    multiplier: 1,
    thresholds: {
      10: [250, 1000],
      11: [100, 500],
      12: [50, 250],
      13: [25, 100],
      14: [20, 100],
      15: [10, 50],
    },
    contourLayer: 'contours',
    elevationKey: 'ele',
    levelKey: 'level',
    extent: 4096,
    buffer: 1,
  })],
  maxzoom: 15,
});

const fadeIn = (minzoom, value) => ['interpolate', ['linear'], ['zoom'], minzoom, 0, minzoom + 1, value];

/* ------------------------------------------------------------------ layers */

export const hillshadeLayer = ({
  exaggeration = 0.4,
  shadow = '#000000',
  highlight = 'rgba(255,255,255,0.15)',
  accent = 'rgba(0,0,0,0.35)',
  minzoom,
} = {}) => ({
  id: 'hillshade',
  type: 'hillshade',
  source: 'hillshade-dem',
  ...(minzoom != null && { minzoom }),
  paint: {
    'hillshade-exaggeration': exaggeration,
    'hillshade-shadow-color': shadow,
    'hillshade-highlight-color': highlight,
    'hillshade-accent-color': accent,
  },
});

/** Forest / farmland / grass / wetland tint plus built-up areas. */
export const landcoverLayers = ({ opacity = 0.22 } = {}) => [
  {
    id: 'landcover',
    type: 'fill',
    source: OSM,
    'source-layer': 'landcover',
    filter: ['match', ['get', 'class'], ['wood', 'farmland', 'grass', 'wetland'], true, false],
    paint: {
      'fill-color': [
        'match', ['get', 'class'],
        'wood', '#2f8f4e',
        'farmland', '#d4b85a',
        'grass', '#8cc46a',
        'wetland', '#3fa3a0',
        '#000000',
      ],
      'fill-opacity': opacity,
    },
  },
  {
    id: 'landuse-built',
    type: 'fill',
    source: OSM,
    'source-layer': 'landuse',
    filter: ['match', ['get', 'class'], ['residential', 'commercial', 'industrial', 'retail'], true, false],
    paint: { 'fill-color': '#d9735f', 'fill-opacity': opacity * 0.9 },
  },
];

/** Lakes/rivers (polygons) + river/stream centre-lines. `fill: null` skips the fill. */
export const waterLayers = ({
  fill = '#0c2740',
  fillOpacity = 1,
  outline = null,
  outlineOpacity = 0.6,
  river = '#1f5d8c',
  riverOpacity = 0.9,
  minzoom = 0,
} = {}) => {
  const layers = [];
  if (fill) {
    layers.push({
      id: 'water-fill',
      type: 'fill',
      source: OSM,
      'source-layer': 'water',
      minzoom,
      filter: ['!=', ['get', 'class'], 'swimming_pool'],
      paint: { 'fill-color': fill, 'fill-opacity': fillOpacity },
    });
  }
  if (outline) {
    layers.push({
      id: 'water-outline',
      type: 'line',
      source: OSM,
      'source-layer': 'water',
      minzoom,
      // coastline is already obvious; outline inland water only
      filter: ['match', ['get', 'class'], ['ocean', 'swimming_pool'], false, true],
      paint: {
        'line-color': outline,
        'line-opacity': outlineOpacity,
        'line-width': ['interpolate', ['linear'], ['zoom'], 6, 0.5, 14, 1.5],
      },
    });
  }
  layers.push({
    id: 'waterway',
    type: 'line',
    source: OSM,
    'source-layer': 'waterway',
    minzoom,
    filter: ['!=', ['get', 'brunnel'], 'tunnel'],
    layout: { 'line-cap': 'round', 'line-join': 'round' },
    paint: {
      'line-color': river,
      'line-opacity': riverOpacity,
      'line-width': ['interpolate', ['exponential', 1.3], ['zoom'],
        6, ['match', ['get', 'class'], 'river', 0.8, 0.2],
        12, ['match', ['get', 'class'], 'river', 2.5, 'canal', 1.5, 0.8],
        18, ['match', ['get', 'class'], 'river', 8, 'canal', 4, 2],
      ],
    },
  });
  return layers;
};

/** Contour lines (major lines heavier) + elevation labels on major lines. */
export const contourLayers = ({
  color = '#8aa0b4',
  majorColor = '#b8c7d6',
  opacity = 0.45,
  minzoom = 10,
  labelMinzoom = 12,
  labelColor = '#c9d6e3',
  halo = '#05070f',
} = {}) => [
  {
    id: 'contour-line',
    type: 'line',
    source: 'contours',
    'source-layer': 'contours',
    minzoom,
    paint: {
      'line-color': ['case', ['==', ['get', 'level'], 1], majorColor, color],
      'line-width': ['case', ['==', ['get', 'level'], 1], 1.1, 0.5],
      'line-opacity': fadeIn(minzoom, opacity),
    },
  },
  {
    id: 'contour-label',
    type: 'symbol',
    source: 'contours',
    'source-layer': 'contours',
    minzoom: labelMinzoom,
    filter: ['==', ['get', 'level'], 1],
    layout: {
      'symbol-placement': 'line',
      'symbol-spacing': 320,
      'text-field': ['concat', ['to-string', ['get', 'ele']], ' m'],
      'text-font': FONT,
      'text-size': 10,
    },
    paint: { 'text-color': labelColor, 'text-halo-color': halo, 'text-halo-width': 1.3 },
  },
];

/** Country + state borders. Disputed claim lines are left out deliberately. */
export const boundaryLayer = ({ color = '#8b93a7', opacity = 0.5 } = {}) => ({
  id: 'boundary',
  type: 'line',
  source: OSM,
  'source-layer': 'boundary',
  filter: ['all',
    ['<=', ['get', 'admin_level'], 4],
    ['!=', ['get', 'maritime'], 1],
    ['!=', ['get', 'disputed'], 1],
  ],
  layout: { 'line-join': 'round' },
  paint: {
    'line-color': color,
    'line-opacity': opacity,
    'line-dasharray': [3, 2],
    'line-width': ['interpolate', ['linear'], ['zoom'],
      4, ['match', ['get', 'admin_level'], 2, 1.2, 0.6],
      12, ['match', ['get', 'admin_level'], 2, 2.6, 1.4],
    ],
  },
});

const ROAD_CLASSES = ['motorway', 'trunk', 'primary', 'secondary', 'tertiary', 'minor', 'service', 'track'];
const byClass = (major, primary, secondary, tertiary, minor) => [
  'match', ['get', 'class'],
  ['motorway', 'trunk'], major,
  'primary', primary,
  'secondary', secondary,
  'tertiary', tertiary,
  minor,
];
const ROAD_WIDTH = ['interpolate', ['exponential', 1.5], ['zoom'],
  6, byClass(1.1, 0.8, 0.5, 0.3, 0.2),
  10, byClass(2.2, 1.6, 1.2, 0.9, 0.5),
  14, byClass(5, 4, 3.2, 2.6, 1.6),
  18, byClass(18, 15, 12, 10, 7),
];
const CASING_WIDTH = ['interpolate', ['exponential', 1.5], ['zoom'],
  6, byClass(2, 1.5, 1, 0.6, 0.4),
  10, byClass(3.6, 2.8, 2.2, 1.7, 1.1),
  14, byClass(7.5, 6.2, 5.2, 4.4, 3),
  18, byClass(22, 19, 16, 13.5, 10),
];

/** Dark casing under a class-coloured fill; major roads drawn on top. */
export const roadLayers = ({
  colors = ROAD_COLORS,
  opacity = 0.92,
  casing = '#000000',
  casingOpacity = 0.55,
} = {}) => {
  const base = {
    type: 'line',
    source: OSM,
    'source-layer': 'transportation',
    filter: ['match', ['get', 'class'], ROAD_CLASSES, true, false],
  };
  const layout = {
    'line-cap': 'round',
    'line-join': 'round',
    'line-sort-key': ['match', ['get', 'class'],
      'motorway', 6, 'trunk', 5, 'primary', 4, 'secondary', 3, 'tertiary', 2, 1],
  };
  return [
    { ...base, id: 'road-casing', layout, paint: { 'line-color': casing, 'line-opacity': casingOpacity, 'line-width': CASING_WIDTH } },
    { ...base, id: 'road-fill', layout, paint: { 'line-color': colors, 'line-opacity': opacity, 'line-width': ROAD_WIDTH } },
  ];
};

/** Highway refs (NH 10…) at regional zoom, street names once zoomed in. */
export const roadLabelLayers = ({ color = '#eaf4ff', refColor = '#ffd93d', halo = '#000000' } = {}) => [
  {
    id: 'road-ref',
    type: 'symbol',
    source: OSM,
    'source-layer': 'transportation_name',
    minzoom: 8,
    maxzoom: 13,
    filter: ['all', ['has', 'ref'], ['match', ['get', 'class'], ['motorway', 'trunk', 'primary'], true, false]],
    layout: {
      'symbol-placement': 'line',
      'symbol-spacing': 400,
      'text-field': ['get', 'ref'],
      'text-font': FONT_BOLD,
      'text-size': 10,
    },
    paint: { 'text-color': refColor, 'text-halo-color': halo, 'text-halo-width': 1.8 },
  },
  {
    id: 'road-label',
    type: 'symbol',
    source: OSM,
    'source-layer': 'transportation_name',
    minzoom: 13,
    layout: {
      'symbol-placement': 'line',
      'text-field': NAME,
      'text-font': FONT,
      'text-size': ['interpolate', ['linear'], ['zoom'], 13, 10, 17, 13],
    },
    paint: { 'text-color': color, 'text-halo-color': halo, 'text-halo-width': 1.6 },
  },
];

/** OSM footprints extruded; untagged rural buildings get a nominal 6 m. */
export const buildingLayer = ({
  color = ['interpolate', ['linear'], ['coalesce', ['get', 'render_height'], 6],
    0, '#5c6b7a', 20, '#8d9db0', 60, '#c3d0de'],
  opacity = 0.85,
  minzoom = 14,
} = {}) => ({
  id: 'buildings-3d',
  type: 'fill-extrusion',
  source: OSM,
  'source-layer': 'building',
  minzoom,
  filter: ['!=', ['get', 'hide_3d'], true],
  paint: {
    'fill-extrusion-color': color,
    'fill-extrusion-height': ['coalesce', ['get', 'render_height'], 6],
    'fill-extrusion-base': ['coalesce', ['get', 'render_min_height'], 0],
    'fill-extrusion-opacity': ['interpolate', ['linear'], ['zoom'], minzoom, 0, minzoom + 0.8, opacity],
  },
});

/**
 * State names at regional zoom, then city → town → village by class/rank.
 * Layer ids `state-label` / `place-label` are stable across every RiskMap
 * style so overlays can be slotted beneath them with `beforeId`.
 */
export const placeLabelLayers = ({
  color = '#ffffff',
  minorColor = '#c7d2df',
  stateColor = '#8aa0b4',
  halo = '#05070f',
  haloWidth = 1.6,
  minzoom = 0,
} = {}) => [
  {
    id: 'state-label',
    type: 'symbol',
    source: OSM,
    'source-layer': 'place',
    minzoom: Math.max(minzoom, 4),
    maxzoom: 9,
    filter: ['==', ['get', 'class'], 'state'],
    layout: {
      'text-field': NAME,
      'text-font': FONT_BOLD,
      'text-size': ['interpolate', ['linear'], ['zoom'], 4, 10, 8, 13],
      'text-transform': 'uppercase',
      'text-letter-spacing': 0.18,
      'text-max-width': 8,
    },
    paint: { 'text-color': stateColor, 'text-halo-color': halo, 'text-halo-width': haloWidth },
  },
  {
    id: 'place-label',
    type: 'symbol',
    source: OSM,
    'source-layer': 'place',
    minzoom,
    filter: ['match', ['get', 'class'], ['city', 'town', 'village', 'hamlet', 'suburb'], true, false],
    layout: {
      'text-field': NAME,
      'text-font': ['match', ['get', 'class'], 'city', ['literal', FONT_BOLD], ['literal', FONT]],
      'text-size': ['interpolate', ['linear'], ['zoom'],
        6, ['match', ['get', 'class'], 'city', 13, 'town', 11, 9],
        14, ['match', ['get', 'class'], 'city', 20, 'town', 16, 'village', 13, 11],
      ],
      'text-max-width': 8,
      'text-padding': 4,
      'symbol-sort-key': ['coalesce', ['get', 'rank'], 99],
    },
    paint: {
      'text-color': ['match', ['get', 'class'], ['city', 'town'], color, minorColor],
      'text-halo-color': halo,
      'text-halo-width': haloWidth,
      'text-halo-blur': 0.5,
    },
  },
];

/* ==========================================================================
   OpenStreetMap "Standard" look, in 3D.
   The OSM data (OpenFreeMap vector tiles) drawn with the openstreetmap.org
   Carto palette: land use, water, the full road network with casings, rail,
   extruded buildings, admin boundaries and the labels — road names and
   highway numbers, named buildings/POIs with icons, peaks with heights,
   house numbers, places. Used by DistrictMap, and by GlobeMap once the camera
   is at district zoom (below that the globe stays on satellite imagery).
   ========================================================================== */
const CARTO = {
  land: '#f2efe9',
  water: '#aad3df',
  waterText: '#4d80b3',
  text: '#2b2b2b',
  halo: '#ffffff',
  building: '#d9d0c9',
  boundary: '#9e6c9c',
};

export const OSM_ROAD_LEGEND = [
  { label: 'Motorway / trunk', color: '#e892a2' },
  { label: 'Primary', color: '#fcd6a4' },
  { label: 'Secondary', color: '#f7fabf' },
  { label: 'Tertiary / local', color: '#ffffff' },
  { label: 'Track / path', color: '#a87b4f' },
];

// Classes with an `<class>_11` icon in the OpenFreeMap sprite; anything else
// gets a plain dot, so no POI ever references a missing image.
const POI_ICONS = [
  'aerialway', 'airfield', 'airport', 'alcohol_shop', 'amusement_park', 'aquarium', 'art_gallery',
  'attraction', 'bakery', 'bank', 'bar', 'beer', 'bicycle', 'bicycle_rental', 'building', 'bus',
  'butcher', 'cafe', 'campsite', 'car', 'castle', 'cemetery', 'cinema', 'clothing_store', 'college',
  'commercial', 'cricket', 'dam', 'dentist', 'doctors', 'drinking_water', 'embassy', 'entrance',
  'fast_food', 'ferry', 'fire_station', 'fuel', 'garden', 'gift', 'golf', 'grocery', 'hairdresser',
  'harbor', 'heliport', 'hospital', 'ice_cream', 'industry', 'information', 'laundry', 'library',
  'lighthouse', 'lodging', 'monument', 'museum', 'music', 'park', 'parking', 'parking_garage',
  'pharmacy', 'picnic_site', 'pitch', 'place_of_worship', 'playground', 'police', 'post', 'prison',
  'railway', 'ranger_station', 'religious_christian', 'religious_muslim', 'restaurant', 'school',
  'shelter', 'shop', 'soccer', 'stadium', 'swimming', 'telephone', 'theatre', 'toilets', 'town_hall',
  'veterinary', 'warehouse', 'zoo',
];

const ROAD_CLASSES_OSM = ['motorway', 'trunk', 'primary', 'secondary', 'tertiary', 'minor', 'service',
  'raceway', 'busway'];
const byRoad = (motorway, trunk, primary, secondary, tertiary, minor, service) => [
  'match', ['get', 'class'],
  'motorway', motorway, 'trunk', trunk, 'primary', primary, 'secondary', secondary,
  'tertiary', tertiary, ['minor', 'raceway', 'busway'], minor, service,
];
const OSM_ROAD_FILL = byRoad('#e892a2', '#f9b29c', '#fcd6a4', '#f7fabf', '#ffffff', '#ffffff', '#ffffff');
const OSM_ROAD_CASE = byRoad('#dc2a67', '#c84e2f', '#a06b00', '#707d05', '#8f8f8f', '#b5b5b5', '#bcbcbc');
const OSM_ROAD_WIDTH = ['interpolate', ['exponential', 1.5], ['zoom'],
  7, byRoad(1.4, 1.2, 0.8, 0.4, 0, 0, 0),
  10, byRoad(2.6, 2.4, 2, 1.4, 0.8, 0, 0),
  13, byRoad(5, 4.6, 4, 3.4, 2.8, 1.6, 1),
  16, byRoad(12, 11, 10, 9, 8, 5.5, 3.5),
  19, byRoad(30, 28, 26, 24, 20, 14, 9),
];
const OSM_CASE_WIDTH = ['interpolate', ['exponential', 1.5], ['zoom'],
  7, byRoad(2.2, 2, 1.4, 0.8, 0, 0, 0),
  10, byRoad(3.8, 3.6, 3, 2.2, 1.4, 0, 0),
  13, byRoad(7, 6.6, 6, 5.2, 4.4, 2.8, 2),
  16, byRoad(15, 14, 13, 12, 10.5, 7.5, 5),
  19, byRoad(34, 32, 30, 28, 24, 17, 11),
];
const ROAD_RANK = ['match', ['get', 'class'],
  'motorway', 7, 'trunk', 6, 'primary', 5, 'secondary', 4, 'tertiary', 3, 'minor', 2, 1];

/**
 * OSM layers, grouped so a map can slot its own layers between them:
 *   base      — land, land cover/use, parks, water        (under hillshade)
 *   waterways — rivers and streams
 *   roads     — casings, fills, paths/tracks, rail        (first id: OSM_ROADS_FIRST)
 *   buildings — 3D footprints (nominal 6 m when OSM has no height)
 *   labels    — water, highway numbers, road names, POIs, peaks, house
 *               numbers, places                           (first id: OSM_LABELS_FIRST)
 * `minzoom` hides everything below it (no vector tiles are fetched there);
 * `fade` cross-fades the base in over that many zoom levels — GlobeMap uses
 * it to dissolve from satellite imagery to the map.
 */
export const OSM_ROADS_FIRST = 'osm-road-casing';
export const OSM_LABELS_FIRST = 'osm-water-name-line';

export const osmLayers = ({ minzoom = 0, fade = 0 } = {}) => {
  const at = (z) => Math.max(minzoom, z);
  const op = (v) => (fade ? ['interpolate', ['linear'], ['zoom'], minzoom, 0, minzoom + fade, v] : v);
  const src = { source: OSM };

  const base = [
    { id: 'osm-land', type: 'background', minzoom,
      paint: { 'background-color': CARTO.land, 'background-opacity': op(1) } },
    { id: 'osm-landcover', type: 'fill', ...src, 'source-layer': 'landcover', minzoom,
      paint: {
        'fill-color': ['match', ['get', 'class'],
          'wood', '#add19e', 'grass', '#cdebb0', 'farmland', '#eef0d5', 'wetland', '#d4e6d0',
          'sand', '#f5e9c6', 'rock', '#e4dcd5', 'ice', '#ddecec', '#e8e4d8'],
        'fill-opacity': op(1),
      } },
    { id: 'osm-landuse', type: 'fill', ...src, 'source-layer': 'landuse', minzoom,
      filter: ['match', ['get', 'class'],
        ['residential', 'commercial', 'industrial', 'retail', 'cemetery', 'hospital', 'school',
          'college', 'university', 'military', 'railway', 'stadium', 'pitch', 'playground', 'quarry'],
        true, false],
      paint: {
        'fill-color': ['match', ['get', 'class'],
          'residential', '#e0dfdf', 'commercial', '#f2dad9', 'retail', '#ffd6d1',
          'industrial', '#ebdbe8', 'railway', '#ebdbe8', 'cemetery', '#aacbaf',
          ['hospital', 'school', 'college', 'university'], '#ffffe5',
          'military', '#f3dcd8', ['stadium', 'pitch', 'playground'], '#aae0cb', 'quarry', '#c5c3c3',
          '#e0dfdf'],
        'fill-opacity': op(1),
      } },
    { id: 'osm-park', type: 'fill', ...src, 'source-layer': 'park', minzoom,
      paint: { 'fill-color': '#c8facc', 'fill-opacity': op(0.55), 'fill-outline-color': '#8fcf95' } },
    { id: 'osm-water', type: 'fill', ...src, 'source-layer': 'water', minzoom,
      paint: { 'fill-color': CARTO.water, 'fill-opacity': op(1) } },
  ];

  const waterways = [
    { id: 'osm-waterway', type: 'line', ...src, 'source-layer': 'waterway', minzoom,
      filter: ['!=', ['get', 'brunnel'], 'tunnel'],
      layout: { 'line-cap': 'round', 'line-join': 'round' },
      paint: {
        'line-color': CARTO.water,
        'line-opacity': op(1),
        'line-width': ['interpolate', ['exponential', 1.3], ['zoom'],
          8, ['match', ['get', 'class'], 'river', 1, 0.3],
          13, ['match', ['get', 'class'], 'river', 3.5, 'canal', 2, 1],
          18, ['match', ['get', 'class'], 'river', 12, 'canal', 6, 3]],
      } },
  ];

  const tunnelDim = ['case', ['==', ['get', 'brunnel'], 'tunnel'], 0.5, 1];
  const roadBase = { type: 'line', ...src, 'source-layer': 'transportation', minzoom: at(7),
    filter: ['match', ['get', 'class'], ROAD_CLASSES_OSM, true, false] };
  const roadLayout = { 'line-cap': 'round', 'line-join': 'round', 'line-sort-key': ROAD_RANK };
  const roads = [
    { ...roadBase, id: 'osm-road-casing', layout: roadLayout,
      paint: { 'line-color': OSM_ROAD_CASE, 'line-width': OSM_CASE_WIDTH, 'line-opacity': op(tunnelDim) } },
    { id: 'osm-path', type: 'line', ...src, 'source-layer': 'transportation', minzoom: at(13),
      filter: ['match', ['get', 'class'], ['path', 'track'], true, false],
      paint: {
        'line-color': ['match', ['get', 'class'], 'track', '#a87b4f', '#f07e6e'],
        'line-width': ['interpolate', ['linear'], ['zoom'], 13, 0.8, 18, 2.6],
        'line-dasharray': [2, 1.2],
        'line-opacity': op(0.9),
      } },
    { ...roadBase, id: 'osm-road', layout: roadLayout,
      paint: { 'line-color': OSM_ROAD_FILL, 'line-width': OSM_ROAD_WIDTH, 'line-opacity': op(tunnelDim) } },
    { id: 'osm-rail', type: 'line', ...src, 'source-layer': 'transportation', minzoom: at(9),
      filter: ['match', ['get', 'class'], ['rail', 'transit'], true, false],
      paint: { 'line-color': '#707070', 'line-width': ['interpolate', ['linear'], ['zoom'], 9, 1, 16, 3.5],
        'line-opacity': op(1) } },
    { id: 'osm-rail-dash', type: 'line', ...src, 'source-layer': 'transportation', minzoom: at(12),
      filter: ['match', ['get', 'class'], ['rail', 'transit'], true, false],
      paint: { 'line-color': '#ffffff', 'line-width': ['interpolate', ['linear'], ['zoom'], 12, 0.8, 16, 2],
        'line-dasharray': [3, 3] } },
    { id: 'osm-boundary', type: 'line', ...src, 'source-layer': 'boundary', minzoom,
      filter: ['all', ['match', ['get', 'admin_level'], [4, 5], true, false],
        ['!=', ['get', 'maritime'], 1], ['!=', ['get', 'disputed'], 1]],
      layout: { 'line-join': 'round' },
      paint: {
        'line-color': CARTO.boundary,
        'line-opacity': op(0.75),
        'line-dasharray': [4, 2, 1, 2],
        'line-width': ['interpolate', ['linear'], ['zoom'],
          8, ['match', ['get', 'admin_level'], 4, 1.6, 1], 14, ['match', ['get', 'admin_level'], 4, 3.2, 2.2]],
      } },
  ];

  const buildings = [
    { id: 'osm-building-3d', type: 'fill-extrusion', ...src, 'source-layer': 'building', minzoom: at(13),
      filter: ['!=', ['get', 'hide_3d'], true],
      paint: {
        'fill-extrusion-color': ['interpolate', ['linear'], ['coalesce', ['get', 'render_height'], 6],
          0, CARTO.building, 30, '#cbbfb4', 90, '#b9aa9d'],
        'fill-extrusion-height': ['coalesce', ['get', 'render_height'], 6],
        'fill-extrusion-base': ['coalesce', ['get', 'render_min_height'], 0],
        'fill-extrusion-opacity': 0.9,
      } },
  ];

  const halo = { 'text-halo-color': CARTO.halo, 'text-halo-width': 1.5, 'text-halo-blur': 0.3 };
  const named = ['has', 'name'];
  const labels = [
    { id: 'osm-water-name-line', type: 'symbol', ...src, 'source-layer': 'water_name', minzoom: at(9),
      filter: ['match', ['geometry-type'], ['LineString', 'MultiLineString'], true, false],
      layout: { 'symbol-placement': 'line', 'symbol-spacing': 350, 'text-field': NAME,
        'text-font': FONT_ITALIC, 'text-size': 13, 'text-letter-spacing': 0.15 },
      paint: { 'text-color': CARTO.waterText, ...halo } },
    { id: 'osm-water-name-point', type: 'symbol', ...src, 'source-layer': 'water_name', minzoom: at(9),
      filter: ['match', ['geometry-type'], ['Point', 'MultiPoint'], true, false],
      layout: { 'text-field': NAME, 'text-font': FONT_ITALIC, 'text-size': 12, 'text-max-width': 6 },
      paint: { 'text-color': CARTO.waterText, ...halo } },
    { id: 'osm-waterway-name', type: 'symbol', ...src, 'source-layer': 'waterway', minzoom: at(12),
      filter: named,
      layout: { 'symbol-placement': 'line', 'symbol-spacing': 400, 'text-field': NAME,
        'text-font': FONT_ITALIC, 'text-size': 11, 'text-letter-spacing': 0.1 },
      paint: { 'text-color': CARTO.waterText, ...halo } },
    { id: 'osm-road-shield', type: 'symbol', ...src, 'source-layer': 'transportation_name', minzoom: at(9),
      filter: ['all', ['has', 'ref'], ['<=', ['get', 'ref_length'], 6],
        ['match', ['get', 'class'], ['motorway', 'trunk', 'primary', 'secondary'], true, false]],
      layout: {
        'icon-image': ['concat', 'road_', ['to-string', ['get', 'ref_length']]],
        'icon-rotation-alignment': 'viewport',
        'symbol-placement': ['step', ['zoom'], 'point', 11, 'line'],
        'symbol-spacing': 280,
        'text-field': ['get', 'ref'], 'text-font': FONT, 'text-size': 10,
        'text-rotation-alignment': 'viewport',
      },
      paint: { 'text-color': '#222222' } },
    { id: 'osm-road-name-major', type: 'symbol', ...src, 'source-layer': 'transportation_name', minzoom: at(12),
      filter: ['match', ['get', 'class'], ['motorway', 'trunk', 'primary', 'secondary', 'tertiary'], true, false],
      layout: { 'symbol-placement': 'line', 'text-field': NAME, 'text-font': FONT,
        'text-size': ['interpolate', ['linear'], ['zoom'], 12, 10, 16, 13], 'text-max-angle': 30 },
      paint: { 'text-color': '#333333', ...halo } },
    { id: 'osm-road-name-minor', type: 'symbol', ...src, 'source-layer': 'transportation_name', minzoom: at(14),
      filter: ['match', ['get', 'class'], ['minor', 'service', 'track', 'path'], true, false],
      layout: { 'symbol-placement': 'line', 'text-field': NAME, 'text-font': FONT,
        'text-size': ['interpolate', ['linear'], ['zoom'], 14, 10, 18, 12], 'text-max-angle': 30 },
      paint: { 'text-color': '#555555', ...halo } },
    { id: 'osm-poi', type: 'symbol', ...src, 'source-layer': 'poi', minzoom: at(14),
      filter: ['all', named, ['<', ['coalesce', ['get', 'rank'], 99], 20]],
      layout: {
        'icon-image': ['match', ['get', 'class'], POI_ICONS, ['concat', ['get', 'class'], '_11'], 'dot_11'],
        'text-field': NAME, 'text-font': FONT, 'text-size': 11,
        'text-anchor': 'top', 'text-offset': [0, 0.7], 'text-max-width': 9, 'text-optional': true,
        'symbol-sort-key': ['coalesce', ['get', 'rank'], 99],
      },
      paint: { 'text-color': '#6b4a2e', ...halo } },
    { id: 'osm-peak', type: 'symbol', ...src, 'source-layer': 'mountain_peak', minzoom: at(11),
      layout: {
        'icon-image': 'triangle_11',
        'text-field': ['concat', ['coalesce', NAME, ''], '\n', ['to-string', ['get', 'ele']], ' m'],
        'text-font': FONT_ITALIC, 'text-size': 11, 'text-anchor': 'top', 'text-offset': [0, 0.6],
        'text-optional': true, 'symbol-sort-key': ['coalesce', ['get', 'rank'], 99],
      },
      paint: { 'text-color': '#6b4a2e', ...halo } },
    { id: 'osm-housenumber', type: 'symbol', ...src, 'source-layer': 'housenumber', minzoom: at(17),
      layout: { 'text-field': ['get', 'housenumber'], 'text-font': FONT, 'text-size': 10 },
      paint: { 'text-color': '#777777', ...halo } },
    { id: 'osm-place', type: 'symbol', ...src, 'source-layer': 'place', minzoom,
      filter: ['match', ['get', 'class'],
        ['city', 'town', 'village', 'hamlet', 'suburb', 'neighbourhood', 'isolated_dwelling'], true, false],
      layout: {
        'text-field': NAME,
        'text-font': ['match', ['get', 'class'], ['city', 'town'], ['literal', FONT_BOLD], ['literal', FONT]],
        'text-size': ['interpolate', ['linear'], ['zoom'],
          9, ['match', ['get', 'class'], 'city', 15, 'town', 13, 'village', 11, 10],
          15, ['match', ['get', 'class'], 'city', 22, 'town', 18, 'village', 15, 12]],
        'text-max-width': 8, 'text-padding': 3,
        'symbol-sort-key': ['coalesce', ['get', 'rank'], 99],
      },
      paint: { 'text-color': '#1f1f1f', ...halo, 'text-halo-width': 1.8 } },
  ];

  return { base, waterways, roads, buildings, labels };
};

/**
 * flyTo that lands on a known ground elevation (metres, e.g. a site's DEM value).
 *
 * On a terrain map MapLibre 5 flies relative to whatever DEM is already loaded
 * at the target — none yet, for somewhere new — ignores `elevation` in flyTo,
 * and after the flight stops re-clamping as tiles arrive. Flying from a valley
 * HQ to a ridge ~2 km higher therefore parked the camera inside the mountain.
 * jumpTo does honour `elevation`, so snap to the real ground once we arrive.
 */
export const flyToGround = (map, options, groundM) => {
  map.flyTo(options);
  const exag = map.getTerrain?.()?.exaggeration;
  if (!exag || !Number.isFinite(groundM) || !options.center) return;
  const [lon, lat] = Array.isArray(options.center) ? options.center : [options.center.lng, options.center.lat];
  map.once('moveend', () => {
    const c = map.getCenter();
    if (Math.abs(c.lng - lon) > 0.01 || Math.abs(c.lat - lat) > 0.01) return;   // flight was interrupted
    try { map.jumpTo({ elevation: groundM * exag }); } catch (_) { /* map gone */ }
  });
};

/* ------------------------------------------------ live district hotspots
   Every lat/long of every district is scored live (every 2 h); each district
   shows only its riskiest, moderate and safest point. Dots are band-coloured,
   the riskiest drawn largest; a stale score (older than the stale window) is
   faded with a grey ring so it can never pass for a live one. */
export const HOTSPOT_KINDS = ['riskiest', 'moderate', 'safest'];
// Relative to the district, not the absolute band scale — own palette.
export const KIND_STYLE = {
  riskiest: { label: 'Riskiest', hex: '#ef4444', glyph: '▲' },
  moderate: { label: 'Moderate', hex: '#f59e0b', glyph: '●' },
  safest: { label: 'Safest', hex: '#22c55e', glyph: '▼' },
};

/** The three live points of every district in a /districts/live snapshot. */
export const hotspotsOf = (districts = []) =>
  districts.flatMap((d) => HOTSPOT_KINDS
    .map((k) => d.hotspots?.[k])
    .filter(Boolean)
    .map((h) => ({ ...h, id: `${d.key}::${h.kind}`, key: d.key })));

export const hotspotsGeoJSON = (hotspots = []) => ({
  type: 'FeatureCollection',
  features: hotspots
    .filter((h) => Number.isFinite(h.lat) && Number.isFinite(h.lon))
    .map((h) => {
      const band = bandForLevel(h.level, h.score);
      const score = Math.round(h.score * 100);
      return {
        type: 'Feature',
        geometry: { type: 'Point', coordinates: [h.lon, h.lat] },
        properties: {
          id: h.id,
          kind: h.kind,
          district: h.district,
          state: h.state,
          level: band.key,
          color: band.hex,
          rank: h.score,
          stale: !!h.stale,
          label: String(score),
          fullLabel: `${(KIND_STYLE[h.kind]?.label || h.kind).toUpperCase()} ${score}${h.stale ? ' · STALE' : ''}`,
          score: h.score,
          delta: h.delta ?? '',
          moved: h.moved_km ?? '',
          slope: h.slope_deg,
          elev: h.elevation_m,
          rain24: h.rain_24h,
          rain7: h.rain_7d,
          at: h.scored_at || '',
          lat: h.lat,
          lon: h.lon,
        },
      };
    }),
});

export const hotspotLayers = ({ source, minzoom = 0, fullLabelZoom = 9.5, haloColor = '#0b0f19' }) => [
  { id: `${source}-glow`, type: 'circle', source, minzoom,
    filter: ['match', ['get', 'level'], ['SEVERE', 'CRITICAL'], true, false],
    paint: {
      'circle-radius': ['interpolate', ['linear'], ['zoom'], 6, 10, 10, 18, 14, 30],
      'circle-color': ['get', 'color'],
      'circle-opacity': 0.35,
      'circle-blur': 0.8,
    } },
  { id: `${source}-dot`, type: 'circle', source, minzoom,
    layout: { 'circle-sort-key': ['get', 'rank'] },
    paint: {
      'circle-radius': ['interpolate', ['linear'], ['zoom'],
        6, ['match', ['get', 'kind'], 'riskiest', 5, 3.5],
        12, ['match', ['get', 'kind'], 'riskiest', 11, 8]],
      'circle-color': ['get', 'color'],
      'circle-stroke-color': ['case', ['get', 'stale'], '#9ca3af', '#ffffff'],
      'circle-stroke-width': ['interpolate', ['linear'], ['zoom'], 6, 1, 12, 2.2],
      'circle-opacity': ['case', ['get', 'stale'], 0.4, 0.95],
    } },
  { id: `${source}-label`, type: 'symbol', source, minzoom,
    layout: {
      'text-field': ['step', ['zoom'], ['get', 'label'], fullLabelZoom, ['get', 'fullLabel']],
      'text-font': FONT_BOLD, 'text-size': ['interpolate', ['linear'], ['zoom'], 6, 9, 12, 12],
      'text-offset': [0, -1.3], 'text-allow-overlap': false,
      'symbol-sort-key': ['-', 0, ['get', 'rank']],
    },
    paint: { 'text-color': ['get', 'color'], 'text-halo-color': haloColor, 'text-halo-width': 1.8 } },
];

const esc = (v) => String(v ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

const num = (v) => (v === null || v === undefined || v === '' || v === 'null' ? null : Number(v));

/** "+3 since last scan · moved 12.4 km" (or first-scan text). */
export const changeText = (delta, moved) => {
  const d = num(delta);
  const m = num(moved);
  if (d == null) return 'first scan';
  const pts = Math.round(d * 100);
  const move = m == null ? '' : m < 0.05 ? ' · same spot' : ` · moved ${m.toFixed(1)} km`;
  return `${pts > 0 ? '+' : ''}${pts} since last scan${move}`;
};

/** Popup body for a clicked hotspot (feature properties from hotspotsGeoJSON). */
export const hotspotPopupHtml = (p) => {
  const score = num(p.score);
  const band = bandForLevel(p.level, score);
  const stale = p.stale === true || p.stale === 'true';
  const kind = KIND_STYLE[p.kind] || { label: p.kind, hex: '#64748b' };
  const row = (k, v) => `<div style="display:flex;justify-content:space-between;gap:12px"><span style="color:#6b7280">${k}</span><span style="font-family:monospace">${v}</span></div>`;
  return `<div style="min-width:220px;font:12px/1.5 Inter,system-ui,sans-serif;color:#111827">
    <div style="display:flex;justify-content:space-between;align-items:baseline;gap:8px;margin-bottom:2px">
      <b style="color:${kind.hex}">${esc(kind.label)} point</b>
      <span style="color:${band.hex};font-weight:700">${Math.round(score * 100)} · ${band.label}</span>
    </div>
    <div style="color:#4b5563;margin-bottom:4px">${esc(p.district)} district · ${esc(p.state)}</div>
    ${stale ? '<div style="color:#b91c1c;font-weight:700;margin-bottom:4px">STALE — older than the live window</div>' : ''}
    ${row('Change', esc(changeText(p.delta, p.moved)))}
    ${row('Slope (DEM)', `${fmt(num(p.slope), 0)}°`)}
    ${row('Elevation', `${fmt(num(p.elev), 0)} m`)}
    ${row('Rain 24 h / 7 d', `${fmt(num(p.rain24), 1)} / ${fmt(num(p.rain7), 0)} mm`)}
    ${row('Scored', p.at ? esc(timeAgo(p.at)) : '—')}
    ${row('Coordinates', `${fmt(num(p.lat), 4)}, ${fmt(num(p.lon), 4)}`)}
  </div>`;
};
