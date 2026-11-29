import React, { useEffect, useState } from 'react';
import { motion } from 'framer-motion';
import { FaRoute, FaRoad, FaMapMarkerAlt, FaCheckCircle, FaExclamationTriangle } from 'react-icons/fa';
import toast from 'react-hot-toast';
import { checkConnectivity, getBestRoute, getCorridors } from '../services/api';
import { NER_CENTER, fmt } from '../utils/helpers';

// How each corridor status is rendered. Mirrors _STATUS_PENALTY in
// backend/app/services/routing.py.
const STATUS_STYLE = {
  open: 'text-neon-green',
  watch: 'text-neon-amber',
  seasonal: 'text-orange-400',
  restricted: 'text-orange-400',
  high: 'text-neon-red',
  closed: 'text-neon-red',
  blocked: 'text-neon-red',
};

const SAFE_TOWNS = [
  { name: 'Gangtok', lat: 27.33, lon: 88.62 }, { name: 'Shillong', lat: 25.58, lon: 91.88 },
  { name: 'Aizawl', lat: 23.73, lon: 92.72 }, { name: 'Itanagar', lat: 27.10, lon: 93.62 },
  { name: 'Imphal', lat: 24.82, lon: 93.95 }, { name: 'Guwahati', lat: 26.14, lon: 91.74 },
  { name: 'Kohima', lat: 25.67, lon: 94.11 }, { name: 'Agartala', lat: 23.83, lon: 91.29 },
  { name: 'Dimapur', lat: 25.91, lon: 93.73 }, { name: 'Silchar', lat: 24.82, lon: 92.80 },
];
const dist = (a, b) => {
  const R = 6371, r = (d) => (d * Math.PI) / 180;
  const x = Math.sin(r(b.lat - a.lat) / 2) ** 2 +
    Math.cos(r(a.lat)) * Math.cos(r(b.lat)) * Math.sin(r(b.lon - a.lon) / 2) ** 2;
  return 2 * R * Math.asin(Math.sqrt(x));
};

const RoutingPage = () => {
  const [lat, setLat] = useState(NER_CENTER.lat);
  const [lon, setLon] = useState(NER_CENTER.lon);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [route, setRoute] = useState(null);
  const [routing, setRouting] = useState(false);
  const [corridors, setCorridors] = useState([]);

  // Real corridor statuses from the backend. The "Key Corridors Monitored"
  // panel below used to be a static <ul> with invented statuses (NH-6 PARTIAL,
  // NH-37 OPEN, ...) while /routing/corridors sat unused.
  useEffect(() => {
    getCorridors().then(setCorridors).catch(() => setCorridors([]));
  }, []);

  const coords = () => {
    const la = Number(String(lat).trim());
    const lo = Number(String(lon).trim());
    if (!Number.isFinite(la) || !Number.isFinite(lo)
        || la < -90 || la > 90 || lo < -180 || lo > 180) {
      toast.error('Enter valid coordinates');
      return null;
    }
    return { lat: la, lon: lo };
  };

  const runCheck = async () => {
    const p = coords();
    if (!p) return;
    setLoading(true);
    try {
      setResult(await checkConnectivity(p.lat, p.lon));
      toast.success('Connectivity analysis complete');
    } catch (e) {
      toast.error(e.message || 'Routing check failed');
    } finally {
      setLoading(false);
    }
  };

  const runRoute = async () => {
    const start = coords();
    if (!start) return;
    setRouting(true);
    try {
      // Nearest serviced town by great-circle distance. Note this is a
      // PROXIMITY choice, not a safety one — nothing here scores the
      // destination's own landslide risk, and the label below says so.
      const dest = SAFE_TOWNS
        .map((t) => ({ ...t, d: dist(start, t) }))
        .sort((a, b) => a.d - b.d)[0];
      const r = await getBestRoute(start, dest);
      setRoute({ ...r, destination: dest });
      if (r.connected) toast.success(`Route to ${dest.name} computed`);
      else toast(`No corridor found — showing a direct bearing to ${dest.name}`, { icon: '⚠️' });
    } catch (e) {
      toast.error(e.message || 'Route computation failed');
    } finally {
      setRouting(false);
    }
  };

  return (
    <div className="space-y-6 max-w-4xl mx-auto">
      <motion.div initial={{ opacity: 0, y: -8 }} animate={{ opacity: 1, y: 0 }}>
        <div className="flex items-center gap-2 mb-1">
          <FaRoute className="text-neon-cyan" />
          <span className="section-title">Network Resilience</span>
        </div>
        <h1 className="font-display text-2xl font-bold tracking-wide">Road Connectivity</h1>
        {/* Bhuvan is tried first only when BHUVAN_API_TOKEN is set; otherwise
            the corridor heuristic is used. The result panel names the provider
            that actually served the request. */}
        <p className="text-sm text-gray-500 mt-1">
          ISRO Bhuvan routing when configured, corridor heuristic otherwise ·
          Evacuation corridors &amp; emergency response
        </p>
      </motion.div>

      <div className="glass-panel p-6 space-y-5">
        <h3 className="font-display text-xs uppercase tracking-widest text-white flex items-center gap-2">
          <FaMapMarkerAlt className="text-neon-cyan" /> Query Location
        </h3>
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
          <div>
            <label className="text-[10px] uppercase tracking-wider text-gray-500 mb-1 block">Latitude</label>
            <input
              type="number"
              step="0.0001"
              value={lat}
              onChange={(e) => setLat(e.target.value)}
              className="input-field font-mono text-sm"
            />
          </div>
          <div>
            <label className="text-[10px] uppercase tracking-wider text-gray-500 mb-1 block">Longitude</label>
            <input
              type="number"
              step="0.0001"
              value={lon}
              onChange={(e) => setLon(e.target.value)}
              className="input-field font-mono text-sm"
            />
          </div>
          <div className="flex items-end gap-2">
            <button onClick={runCheck} disabled={loading} className="btn-primary flex-1">
              {loading ? 'Analyzing…' : 'Check Connectivity'}
            </button>
            <button onClick={runRoute} disabled={routing}
              className="flex-1 px-3 py-2 rounded-xl bg-white/5 border border-neon-cyan/40 text-neon-cyan text-sm font-semibold hover:bg-neon-cyan/10 transition-all">
              {routing ? 'Routing…' : 'Best Safe Route'}
            </button>
          </div>
        </div>
      </div>

      {route && (
        <motion.div initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} className="glass-panel p-5">
          <div className="flex items-center gap-2 mb-2">
            <FaRoute className="text-neon-cyan" />
            <h3 className="font-display text-xs uppercase tracking-widest text-white">
              Suggested Route → {route.destination?.name}
            </h3>
          </div>
          <p className="text-sm text-gray-300">{route.summary}</p>
          <div className="flex gap-6 mt-3 text-xs font-mono text-gray-500 flex-wrap">
            <span>Distance: <span className="text-neon-cyan">{fmt(route.distance_km, 1)} km</span></span>
            <span>Provider: {route.provider}</span>
            {route.corridor_used && <span>Corridor: {route.corridor_used.name} ({route.corridor_used.status})</span>}
          </div>
          {/* Honest scope note. The button is labelled "Best Safe Route" but the
              destination is simply the nearest serviced town and the corridor
              choice weighs distance against a status penalty — landslide risk
              along the route is not evaluated. */}
          <p className="text-[11px] text-gray-600 mt-3 leading-snug">
            Destination is the nearest serviced town; the corridor is chosen by
            snap distance weighted by its status. Closed corridors are excluded,
            but the route is <strong>not</strong> scored against live landslide risk.
          </p>
        </motion.div>
      )}

      {result && (
        <motion.div
          initial={{ opacity: 0, y: 12 }}
          animate={{ opacity: 1, y: 0 }}
          className="grid grid-cols-1 sm:grid-cols-3 gap-4"
        >
          <div className="glass-card p-5">
            <p className="section-title mb-3">Status</p>
            <div className="flex items-center gap-2">
              {result.connected ? (
                <FaCheckCircle className="text-neon-green text-xl" />
              ) : (
                <FaExclamationTriangle className="text-neon-red text-xl" />
              )}
              <span className={`font-display text-lg font-bold ${result.connected ? 'text-neon-green' : 'text-neon-red'}`}>
                {result.connected ? 'CONNECTED' : 'ISOLATED'}
              </span>
            </div>
          </div>
          <div className="glass-card p-5">
            <p className="section-title mb-3">Nearest Road</p>
            <p className="font-display text-2xl font-bold text-neon-cyan">
              {fmt(result.nearest_road_km, 1)} <span className="text-base text-gray-500">km</span>
            </p>
          </div>
          <div className="glass-card p-5">
            <p className="section-title mb-3">Corridor Status</p>
            <p className="font-display text-lg font-bold uppercase tracking-wider text-gray-200">
              {result.status || 'Unknown'}
            </p>
          </div>
        </motion.div>
      )}

      <div className="glass-panel p-5">
        <div className="flex items-center gap-2 mb-3">
          <FaRoad className="text-neon-cyan/70" />
          <h3 className="font-display text-xs uppercase tracking-widest text-white">Corridors Monitored</h3>
          <span className="ml-auto text-[10px] font-mono text-gray-600">
            {corridors.length} from corridors.geojson
          </span>
        </div>
        {corridors.length === 0 ? (
          <p className="text-xs text-gray-600 py-4 text-center">
            No corridor data loaded — check data/raw/corridors.geojson.
          </p>
        ) : (
          <ul className="space-y-0 text-sm text-gray-400">
            {corridors.map((c) => (
              <li key={c.id || c.name} className="flex justify-between py-2 border-b border-white/5 last:border-0">
                <span>{c.name || c.id}</span>
                <span className={`font-mono text-xs uppercase ${STATUS_STYLE[c.status] || 'text-gray-500'}`}>
                  {c.status || 'unknown'}
                </span>
              </li>
            ))}
          </ul>
        )}
        <p className="text-[11px] text-gray-600 mt-3 leading-snug">
          Statuses come from the corridor layer. `closed` and `blocked` corridors are
          excluded from routing entirely.
        </p>
      </div>
    </div>
  );
};

export default RoutingPage;
