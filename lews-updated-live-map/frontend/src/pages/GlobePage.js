import React, { useState, useEffect, useCallback, useRef, useMemo } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import {
  FaGlobeAsia, FaSpinner, FaArrowUp, FaBell, FaSyncAlt,
  FaCloudRain, FaCalendarAlt, FaSatellite, FaPause, FaPlay, FaShieldAlt,
} from 'react-icons/fa';
import toast from 'react-hot-toast';
import GlobeMap from '../components/GlobeMap';
import DistrictMap from '../components/DistrictMap';
import RegionExplorer from '../components/RegionExplorer';
import RiskGauge from '../components/RiskGauge';
import { useAlerts } from '../App';
import {
  getRegions, predictLocation, getForecast, getSettings,
  getCorridorsGeoJSON, getBestRoute, getCurrentWeather,
  getDistrictLive, refreshDistrictLive,
} from '../services/api';
import {
  RISK_BANDS, bandForScore, bandForLevel, toScore100, fmt, fmtDuration, timeAgo, timeUntil,
} from '../utils/helpers';
import { HOTSPOT_KINDS, KIND_STYLE, hotspotsOf, changeText } from '../utils/mapStyle';

const key = (d) => `${d.state}::${d.name}`;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// Serviced towns used as evacuation targets when routing out of a district.
const SAFE_TOWNS = [
  { name: 'Gangtok', lat: 27.33, lon: 88.62 }, { name: 'Shillong', lat: 25.58, lon: 91.88 },
  { name: 'Aizawl', lat: 23.73, lon: 92.72 }, { name: 'Itanagar', lat: 27.10, lon: 93.62 },
  { name: 'Imphal', lat: 24.82, lon: 93.95 }, { name: 'Guwahati', lat: 26.14, lon: 91.74 },
  { name: 'Kohima', lat: 25.67, lon: 94.11 }, { name: 'Agartala', lat: 23.83, lon: 91.29 },
  { name: 'Dimapur', lat: 25.91, lon: 93.73 }, { name: 'Silchar', lat: 24.82, lon: 92.80 },
  { name: 'Siliguri', lat: 26.73, lon: 88.40 }, { name: 'Dibrugarh', lat: 27.47, lon: 94.91 },
];

const nearestTown = (d) => {
  const R = 6371, r = (x) => (x * Math.PI) / 180;
  return SAFE_TOWNS
    .map((t) => {
      const dLat = r(t.lat - d.lat), dLon = r(t.lon - d.lon);
      const a = Math.sin(dLat / 2) ** 2 +
        Math.cos(r(d.lat)) * Math.cos(r(t.lat)) * Math.sin(dLon / 2) ** 2;
      return { ...t, km: 2 * R * Math.asin(Math.sqrt(a)) };
    })
    .sort((a, b) => a.km - b.km)[0];
};

/** A district's live scan history: riskiest / median / safest per scan. */
const Trend = ({ history = [] }) => {
  if (history.length < 2) {
    return <div className="text-[9px] text-gray-600 font-mono">trend appears after the next scan</div>;
  }
  const W = 150, H = 34;
  const x = (i) => (i / (history.length - 1)) * W;
  const y = (v) => H - v * H;
  const line = (k) => history.map((p, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)},${y(p[k]).toFixed(1)}`).join(' ');
  return (
    <div className="flex items-center gap-2">
      <svg width={W} height={H} className="overflow-visible" role="img"
        aria-label={`last ${history.length} scans`}>
        <path d={line('max')} fill="none" stroke={KIND_STYLE.riskiest.hex} strokeWidth="1.5" />
        <path d={line('median')} fill="none" stroke={KIND_STYLE.moderate.hex} strokeWidth="1.2" />
        <path d={line('min')} fill="none" stroke={KIND_STYLE.safest.hex} strokeWidth="1.2" />
      </svg>
      <span className="text-[9px] text-gray-500 font-mono leading-tight">
        {history.length} scans<br />since {new Date(history[0].at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
      </span>
    </div>
  );
};

/** How a district's live points split across the five bands. */
const BandBar = ({ bands = {}, total }) => (
  <div>
    <div className="flex h-1.5 w-full rounded-full overflow-hidden bg-void-900">
      {RISK_BANDS.map((b) => {
        const n = bands[b.key] || 0;
        return n ? (
          <div key={b.key} style={{ width: `${(n / total) * 100}%`, background: b.hex }}
            title={`${n} site${n === 1 ? '' : 's'} ${b.label}`} />
        ) : null;
      })}
    </div>
    <div className="flex gap-2 mt-1 text-[9px] font-mono text-gray-500">
      {RISK_BANDS.map((b) => (bands[b.key] ? (
        <span key={b.key} style={{ color: b.hex }}>{bands[b.key]} {b.label.toLowerCase()}</span>
      ) : null))}
    </div>
  </div>
);

const GlobePage = () => {
  const [states, setStates] = useState([]);
  const [selectedState, setSelectedState] = useState(null);
  const [selectedDistrict, setSelectedDistrict] = useState(null);
  const [focus, setFocus] = useState(null);
  const [autoRotate, setAutoRotate] = useState(true);

  // live district scan: per-district summary incl. riskiest / moderate / safest
  const [live, setLive] = useState(null);
  const [scanning, setScanning] = useState(null);   // state name, 'all', or null
  const [, setTick] = useState(0);                  // re-render the "ago / in" clocks

  // on-demand full ensemble (incl. Sentinel-1) + forecast at the district's peak site
  const [assessment, setAssessment] = useState(null);
  const [assessing, setAssessing] = useState(false);
  const [forecast, setForecast] = useState(null);
  const [forecasting, setForecasting] = useState(false);
  const [checkPoint, setCheckPoint] = useState(null);

  // detail view
  const [detailOpen, setDetailOpen] = useState(false);
  const [corridors, setCorridors] = useState(null);
  const [routeGeo, setRouteGeo] = useState(null);
  const [districtWeather, setDistrictWeather] = useState(null);

  const reqId = useRef(0);
  const pendingFocus = useRef(null);
  const mountedRef = useRef(true);
  const { lastEvent } = useAlerts();

  useEffect(() => {
    mountedRef.current = true;
    return () => { mountedRef.current = false; };
  }, []);

  useEffect(() => {
    getRegions()
      .then((r) => setStates(r.states))
      .catch(() => toast.error('Could not load region list — is the backend up?'));
    getCorridorsGeoJSON().then(setCorridors).catch(() => {});
  }, []);

  const loadLive = useCallback(async () => {
    try {
      const l = await getDistrictLive();
      if (mountedRef.current) setLive(l);
      return l;
    } catch (e) {
      console.warn('live districts:', e.message);
      return null;
    }
  }, []);

  useEffect(() => { loadLive(); }, [loadLive]);
  useEffect(() => {
    const t = setInterval(() => setTick((n) => n + 1), 30000);
    return () => clearInterval(t);
  }, []);

  // Poll on the operator's refresh interval; the backend also pushes a
  // `district_live` message the moment a rescore lands.
  useEffect(() => {
    let timer = null;
    let cancelled = false;
    getSettings()
      .then((s) => Math.max(15, s.refresh_interval_s ?? 60) * 1000)
      .catch(() => 60000)
      .then((ms) => { if (!cancelled) timer = setInterval(loadLive, ms); });
    return () => { cancelled = true; if (timer) clearInterval(timer); };
  }, [loadLive]);

  useEffect(() => {
    if (lastEvent?.type === 'district_live') loadLive();
  }, [lastEvent, loadLive]);

  const liveByKey = useMemo(
    () => Object.fromEntries((live?.districts || []).map((d) => [d.key, d])),
    [live],
  );
  const liveRef = useRef(liveByKey);
  liveRef.current = liveByKey;
  const hotspots = useMemo(() => hotspotsOf(live?.districts || []), [live]);

  const scores = useMemo(
    () => Object.fromEntries(Object.entries(liveByKey)
      .filter(([, d]) => d.hotspots?.riskiest).map(([k, d]) => [k, d.hotspots.riskiest.score])),
    [liveByKey],
  );
  const alertLevels = useMemo(
    () => Object.fromEntries(Object.entries(liveByKey)
      .filter(([, d]) => d.alert?.active).map(([k, d]) => [k, d.alert.level])),
    [liveByKey],
  );

  // points drawn on the globe: whole-region overview, or the active state
  const visibleDistricts = React.useMemo(() => {
    const src = selectedState
      ? states.find((s) => s.name === selectedState)?.districts || []
      : states.flatMap((s) => s.districts || []);
    // Leave score undefined when a district has no live score yet — GlobeMap
    // renders those as neutral placeholders instead of claiming "low risk".
    return src.map((d) => ({ ...d, score: scores[key(d)], alertLevel: alertLevels[key(d)] || null }));
  }, [states, selectedState, scores, alertLevels]);

  const handleSelectState = useCallback((name) => {
    setSelectedState(name);
    setSelectedDistrict(null);
    setAssessment(null);
    setForecast(null);
    const st = states.find((s) => s.name === name);
    if (st?.center) {
      setAutoRotate(false);
      setFocus({ lat: st.center[0], lon: st.center[1], zoom: 7.2, pitch: 45, duration: 2600 });
    } else {
      setAutoRotate(true);
      setFocus(null);
    }
  }, [states]);

  const runDistrict = useCallback(async (d, { fly = true } = {}) => {
    const mine = ++reqId.current;
    setSelectedDistrict(d);
    setAutoRotate(false);
    // District zoom: the globe hands over to OpenStreetMap 3D here. The HQ's
    // DEM elevation (from the live scan) keeps the camera above the ground.
    const summary = liveRef.current[key(d)];
    const target = {
      lat: d.lat, lon: d.lon, zoom: 13, pitch: 60, bearing: -25, duration: 3600,
      elevation: summary?.hq_elevation_m,
    };
    // Under the detail map the globe waits: flying it there at the same time
    // made two 3D maps load the same OSM/DEM/contour tiles at once, and the
    // detail map took ~90 s to draw its roads. It flies when the map closes.
    if (fly) setFocus(target);
    else pendingFocus.current = target;

    setAssessing(true); setForecasting(true);
    setAssessment(null); setForecast(null);

    // The district's riskiest live point, not its HQ: that is where the full
    // ensemble (with the Sentinel-1 member the bulk scan skips) and the
    // forecast are worth running. HQ only when there is no live score yet.
    const riskiest = summary?.hotspots?.riskiest;
    const check = riskiest
      ? { lat: riskiest.lat, lon: riskiest.lon, isPeak: true }
      : { lat: d.lat, lon: d.lon, isPeak: false };
    setCheckPoint(check);

    try {
      // A cold point fetches weather, DEM and a Sentinel-1 patch: allow longer
      // than the default 45 s before calling it failed.
      const a = await predictLocation(check.lat, check.lon, { fineTerrain: true, timeout: 120000 });
      if (reqId.current !== mine) return;
      setAssessment(a);
    } catch (e) {
      if (reqId.current === mine) {
        toast.error(`${d.name}: full-ensemble check at the ${check.isPeak ? 'riskiest point' : 'HQ'} failed — ${e.message}`);
      }
    } finally {
      if (reqId.current === mine) setAssessing(false);
    }

    try {
      const f = await getForecast(check.lat, check.lon);
      if (reqId.current !== mine) return;
      setForecast(f);
      if (f.rising) toast(`${d.name}: risk projected to rise`, { icon: '📈' });
    } catch {
      /* forecast is optional */
    } finally {
      if (reqId.current === mine) setForecasting(false);
    }

    // Overlays for the detail map — best-effort, never block the view.
    getCurrentWeather(d.lat, d.lon)
      .then((w) => { if (reqId.current === mine) setDistrictWeather(w); })
      .catch(() => {});
    getBestRoute({ lat: d.lat, lon: d.lon }, nearestTown(d))
      .then((r) => { if (reqId.current === mine) setRouteGeo(r.geojson || null); })
      .catch(() => {});
  }, []);

  const openDetail = useCallback((d) => {
    setRouteGeo(null);
    setDistrictWeather(null);
    runDistrict(d, { fly: false });
    setDetailOpen(true);
  }, [runDistrict]);

  const closeDetail = useCallback(() => {
    setDetailOpen(false);
    if (pendingFocus.current) {
      setFocus(pendingFocus.current);
      pendingFocus.current = null;
    }
  }, []);

  const findDistrict = useCallback((k) => {
    for (const s of states) {
      const d = (s.districts || []).find((x) => key(x) === k);
      if (d) return d;
    }
    return null;
  }, [states]);

  const flyToAlert = useCallback((k) => {
    const d = findDistrict(k);
    if (!d) return;
    setSelectedState(d.state);
    setRouteGeo(null);
    setDistrictWeather(null);
    runDistrict(d);
  }, [findDistrict, runDistrict]);

  // Live rescore of every district's lattice (or one state's), alert mode
  // included — runs server-side; we watch it until new scores land.
  const rescore = useCallback(async (stateName = null) => {
    const before = live?.updated_at;
    const label = stateName || 'all districts';
    try {
      const r = await refreshDistrictLive(stateName);
      if (r.started) toast(`Live rescoring ${label}…`, { icon: '🛰️' });
      else toast(r.reason || 'A live refresh is already running', { icon: '⏳' });
    } catch (e) {
      toast.error(e.message || 'Could not start the live rescore');
      return;
    }
    setScanning(stateName || 'all');
    const deadline = Date.now() + 15 * 60 * 1000;
    while (mountedRef.current && Date.now() < deadline) {
      // eslint-disable-next-line no-await-in-loop
      await sleep(4000);
      // eslint-disable-next-line no-await-in-loop
      const l = await loadLive();
      if (!l || l.refresh?.running) continue;
      if (l.updated_at && l.updated_at !== before) {
        const n = (l.alerting || []).length;
        const pts = l.last_refresh?.points;
        toast.success(`${stateName || 'All districts'} rescanned live${pts ? ` (${pts.toLocaleString()} points)` : ''}`
          + ` · ${n} district${n === 1 ? '' : 's'} in alert`);
      } else {
        toast.error('Live rescore finished without new scores — see the backend log');
      }
      break;
    }
    if (mountedRef.current) setScanning(null);
  }, [live?.updated_at, loadLive]);

  const sel = selectedDistrict ? liveByKey[key(selectedDistrict)] : null;
  const selTop = sel?.hotspots?.riskiest;
  const selBand = selTop ? bandForScore(selTop.score) : null;
  const aBand = assessment ? bandForLevel(assessment.risk_level, assessment.ensemble_score) : null;
  const alertingList = (live?.alerting || []).map((k) => liveByKey[k]).filter(Boolean);
  const ad = live?.auto_dispatch;
  const staleCount = live?.stale_districts?.length || 0;

  return (
    <div className="space-y-4 h-full flex flex-col">
      <motion.div initial={{ opacity: 0, y: -8 }} animate={{ opacity: 1, y: 0 }}
        className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <div className="flex items-center gap-2 mb-1">
            <FaGlobeAsia className="text-neon-cyan" />
            <span className="section-title">Orbital View · OpenStreetMap 3D · Live District Lattice</span>
          </div>
          <h1 className="font-display text-2xl font-bold tracking-wide">
            Regional Risk Globe
          </h1>
        </div>
        <div className="flex items-center gap-2 self-start">
          <button
            onClick={() => rescore(null)}
            disabled={!!scanning}
            className="px-3 py-2 rounded-xl bg-neon-cyan/10 border border-neon-cyan/40 text-neon-cyan text-xs
                       font-semibold flex items-center gap-2 hover:bg-neon-cyan/20 disabled:opacity-50 transition-all"
            title="Rescore every district's live sites now (takes a few minutes)"
          >
            {scanning === 'all' ? <FaSpinner className="animate-spin" /> : <FaSyncAlt />}
            Rescore all live
          </button>
          <button
            onClick={() => { setAutoRotate((r) => !r); if (!autoRotate) setFocus(null); }}
            className="px-3 py-2 rounded-xl bg-white/5 border border-white/15 text-gray-200 text-xs
                       font-semibold flex items-center gap-2 hover:bg-white/10 transition-all"
          >
            {autoRotate ? <FaPause /> : <FaPlay />}
            {autoRotate ? 'Pause rotation' : 'Resume rotation'}
          </button>
        </div>
      </motion.div>

      {/* ---------------- alert mode ---------------- */}
      {live && (
        <div className={`glass-panel px-4 py-2.5 flex flex-wrap items-center gap-x-4 gap-y-2 text-xs border ${
          alertingList.length ? 'border-neon-red/50 bg-neon-red/10' : 'border-white/10'}`}>
          <span className={`flex items-center gap-2 font-display font-bold uppercase tracking-widest text-[11px] ${
            alertingList.length ? 'text-neon-red' : 'text-neon-green'}`}>
            {alertingList.length ? <FaBell className="animate-pulse" /> : <FaShieldAlt />}
            {alertingList.length
              ? `Alert mode · ${alertingList.length} district${alertingList.length === 1 ? '' : 's'} at ${(ad?.levels || ['SEVERE', 'CRITICAL']).join('/')}`
              : 'Alert mode armed'}
          </span>
          {alertingList.map((d) => {
            const b = bandForLevel(d.alert.level);
            return (
              <button key={d.key} onClick={() => flyToAlert(d.key)}
                className="px-2 py-0.5 rounded-full border text-[10px] font-semibold hover:brightness-125"
                style={{ color: b.hex, borderColor: b.hex, background: `rgba(${b.rgb},0.12)` }}
                title={`${d.alert.level} since ${timeAgo(d.alert.since)} — click to fly there`}>
                {d.district} · {d.alert.level} {d.hotspots?.riskiest ? Math.round(d.hotspots.riskiest.score * 100) : ''}
              </button>
            );
          })}
          {!alertingList.length && (
            <span className="text-gray-400">
              {live.available
                ? `No district at ${(ad?.levels || ['SEVERE', 'CRITICAL']).join('/')} across ${live.scored_count?.toLocaleString()} live points`
                : live.reason}
            </span>
          )}
          <span className="ml-auto text-[10px] text-gray-500 font-mono">
            {live.updated_at ? `scanned ${timeAgo(live.updated_at)}` : 'not scanned yet'}
            {` · every ${fmtDuration(live.refresh_s ?? 7200)}`}
            {live.refresh?.running
              ? ` · rescanning ${live.refresh.state || 'all'}…`
              : live.next_scan_at && ` · next ${timeUntil(live.next_scan_at)}`}
            {ad && ` · phone dispatch ${ad.enabled
              ? `ON (${ad.channel === 'live' ? 'Twilio live' : 'mock'}${ad.voice ? ', voice' : ''})`
              : 'OFF'}`}
          </span>
        </div>
      )}
      {live?.available && staleCount > 0 && (
        <div className="glass-panel px-4 py-2 border border-neon-amber/50 bg-neon-amber/10 text-xs text-neon-amber">
          ⚠ {staleCount} district{staleCount === 1 ? '' : 's'} hold scores older than
          {' '}{fmtDuration(live.stale_after_s ?? 10800)} — their live read failed or the scan is overdue;
          shown faded until the next scan succeeds.
        </div>
      )}

      <div className="grid grid-cols-1 xl:grid-cols-4 gap-4 flex-1 min-h-0">
        {/* ---------------- globe ---------------- */}
        <div className="xl:col-span-3 glass-panel overflow-hidden flex flex-col min-h-[560px]">
          <div className="px-4 py-2.5 border-b border-white/5 flex items-center justify-between text-xs text-gray-400 bg-black/30">
            <span>
              {selectedDistrict
                ? <>Focused on <strong className="text-neon-cyan">{selectedDistrict.name}</strong> · {selectedDistrict.address}</>
                : selectedState
                  ? <>Showing <strong className="text-neon-cyan">{selectedState}</strong> — pick a district to zoom in</>
                  : <>Pick a state, then a district — the globe flies there and switches to OpenStreetMap 3D</>}
            </span>
            {(assessing || forecasting || scanning) && (
              <span className="flex items-center gap-1 text-neon-cyan font-mono text-[11px] animate-pulse">
                <FaSpinner className="animate-spin" /> {scanning ? 'live rescoring…' : 'scoring…'}
              </span>
            )}
          </div>
          <div className="flex-1 min-h-[520px] p-2">
            <GlobeMap
              points={visibleDistricts}
              hotspots={hotspots}
              focus={focus}
              autoRotate={autoRotate}
              onPointClick={(p) => {
                const d = visibleDistricts.find((x) => x.name === p.name && x.state === p.state);
                if (d) { setSelectedState(d.state); openDetail(d); }
              }}
            />
          </div>
        </div>

        {/* ---------------- side panel ---------------- */}
        <div className="glass-panel overflow-hidden flex flex-col max-h-[760px]">
          <div className="flex-1 min-h-0 flex flex-col">
            <RegionExplorer
              states={states}
              scores={scores}
              alerts={alertLevels}
              live={liveByKey}
              selectedState={selectedState}
              selectedDistrict={selectedDistrict}
              onSelectState={handleSelectState}
              onSelectDistrict={openDetail}
              onScanState={(st) => rescore(st.name)}
              scanning={!!scanning}
            />
          </div>
        </div>
      </div>

      {/* ---------------- assessment + forecast strip ---------------- */}
      <AnimatePresence>
        {selectedDistrict && (
          <motion.div
            initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: 12 }}
            className="grid grid-cols-1 lg:grid-cols-3 gap-4"
          >
            {/* verdict: the district's live scan — riskiest / moderate / safest */}
            <div className="glass-panel p-4 flex items-start gap-4">
              {selTop ? (
                <>
                  <RiskGauge probability={selTop.score} size={110} />
                  <div className="min-w-0 flex-1 space-y-1.5">
                    <div className="section-title">District · live scan</div>
                    <div className="flex items-center gap-2 flex-wrap">
                      <span className="text-xl font-display font-bold" style={{ color: selBand?.hex }}>
                        {sel.level}
                      </span>
                      {sel.alert?.active && (
                        <span className="px-1.5 py-0.5 rounded bg-neon-red/20 border border-neon-red/50 text-neon-red
                                         text-[9px] font-bold uppercase tracking-wider animate-pulse">
                          Alert · {timeAgo(sel.alert.since)}
                        </span>
                      )}
                      {sel.stale && (
                        <span className="px-1.5 py-0.5 rounded bg-neon-amber/20 border border-neon-amber/50 text-neon-amber
                                         text-[9px] font-bold uppercase">Stale</span>
                      )}
                    </div>
                    <div className="text-[10px] text-gray-400 font-mono">
                      {sel.n_scored.toLocaleString()} of {sel.n_points.toLocaleString()} points · scanned {timeAgo(sel.scored_at)}
                      {live?.next_scan_at && ` · next ${timeUntil(live.next_scan_at)}`}
                    </div>
                    {HOTSPOT_KINDS.map((k) => {
                      const h = sel.hotspots[k];
                      if (!h) return null;
                      const b = bandForScore(h.score);
                      return (
                        <div key={k} className={`text-[10px] leading-tight ${h.stale ? 'opacity-50' : ''}`}
                          title={`${fmt(h.lat, 4)}°N ${fmt(h.lon, 4)}°E · slope ${fmt(h.slope_deg, 0)}° · ${fmt(h.elevation_m, 0)} m`}>
                          <div className="flex items-center gap-1.5">
                            <span className="w-14 font-semibold" style={{ color: KIND_STYLE[k].hex }}>
                              {KIND_STYLE[k].glyph} {KIND_STYLE[k].label}
                            </span>
                            <span className="font-mono font-bold" style={{ color: b.hex }}>{Math.round(h.score * 100)}</span>
                            <span className="text-gray-500">{b.label}</span>
                            <span className="text-gray-600 font-mono truncate">· {fmt(h.slope_deg, 0)}° slope</span>
                          </div>
                          <div className="text-[9px] text-gray-500 font-mono pl-[3.9rem]">{changeText(h.delta, h.moved_km)}</div>
                        </div>
                      );
                    })}
                    <BandBar bands={sel.bands} total={sel.n_scored} />
                    <Trend history={sel.history} />
                    <div className="text-[10px] text-gray-400 flex items-center gap-1.5 pt-1 border-t border-white/5">
                      <FaSatellite className={assessment?.satellite?.available ? 'text-neon-green' : 'text-gray-700'} />
                      {assessing ? 'full ensemble at the riskiest point…'
                        : assessment ? (
                          <span>
                            full ensemble at the riskiest point:{' '}
                            <b style={{ color: aBand?.hex }}>{toScore100(assessment.ensemble_score).toFixed(0)} {assessment.risk_level}</b>
                            {assessment.satellite?.available ? ' · Sentinel-1 used' : ' · no SAR patch'}
                          </span>
                        ) : 'full ensemble unavailable'}
                    </div>
                    <button
                      onClick={() => setDetailOpen(true)}
                      className="mt-1 px-2.5 py-1 rounded-lg bg-neon-cyan/10 border border-neon-cyan/40
                                 text-neon-cyan text-[10px] font-semibold hover:bg-neon-cyan/20 transition-all"
                    >
                      Open detailed map →
                    </button>
                  </div>
                </>
              ) : assessing ? (
                <div className="w-full py-6 flex flex-col items-center gap-2 text-gray-500">
                  <div className="w-10 h-10 rounded-full border-2 border-neon-cyan/20 border-t-neon-cyan animate-spin" />
                  <span className="text-[10px] font-mono uppercase tracking-widest">Running ensemble…</span>
                </div>
              ) : assessment ? (
                <>
                  <RiskGauge probability={assessment.ensemble_score} size={110} />
                  <div className="min-w-0">
                    <div className="section-title mb-1">HQ point · not yet in the live scan</div>
                    <div className="text-xl font-display font-bold" style={{ color: aBand?.hex }}>
                      {assessment.risk_level}
                    </div>
                    <div className="text-[10px] text-gray-500 font-mono">
                      score {toScore100(assessment.ensemble_score).toFixed(1)} / 100
                    </div>
                    <button
                      onClick={() => setDetailOpen(true)}
                      className="mt-2 px-2.5 py-1 rounded-lg bg-neon-cyan/10 border border-neon-cyan/40
                                 text-neon-cyan text-[10px] font-semibold hover:bg-neon-cyan/20 transition-all"
                    >
                      Open detailed map →
                    </button>
                  </div>
                </>
              ) : (
                <div className="text-xs text-gray-600 py-6">No assessment yet.</div>
              )}
            </div>

            {/* forecast curve */}
            <div className="glass-panel p-4 lg:col-span-2">
              <div className="flex items-center justify-between mb-3">
                <span className="section-title flex items-center gap-1.5">
                  <FaCalendarAlt className="text-neon-cyan" /> Forward risk forecast
                  {checkPoint && (
                    <span className="normal-case tracking-normal text-gray-500 font-mono text-[10px]">
                      · {checkPoint.isPeak ? 'riskiest point' : 'HQ'} {fmt(checkPoint.lat, 3)}, {fmt(checkPoint.lon, 3)}
                    </span>
                  )}
                </span>
                {forecast?.rising && (
                  <span className="text-[10px] px-2 py-0.5 rounded-full bg-neon-red/15 border border-neon-red/40
                                   text-neon-red font-semibold flex items-center gap-1">
                    <FaArrowUp className="text-[8px]" /> rising
                  </span>
                )}
              </div>

              {forecasting ? (
                <div className="py-8 text-center text-xs text-gray-500 font-mono animate-pulse">
                  projecting horizon…
                </div>
              ) : forecast?.available ? (
                <>
                  <div className="flex items-end gap-2 h-28">
                    {forecast.horizon.map((h) => {
                      const b = bandForScore(h.score);
                      const isPeak = forecast.peak && h.lead_days === forecast.peak.lead_days;
                      return (
                        <div key={h.lead_days} className="flex-1 flex flex-col items-center justify-end h-full">
                          <span className="text-[9px] font-mono mb-1" style={{ color: b.hex }}>
                            {h.score_100.toFixed(0)}
                          </span>
                          <div
                            className="w-full rounded-t transition-all"
                            style={{
                              height: `${Math.max(5, h.score * 100)}%`,
                              backgroundColor: b.hex,
                              opacity: isPeak ? 1 : 0.55,
                              boxShadow: isPeak ? `0 0 14px ${b.hex}` : 'none',
                            }}
                            title={`${h.date} · ${h.risk_level}`}
                          />
                          <span className="text-[9px] text-gray-500 font-mono mt-1">{h.day_label}</span>
                        </div>
                      );
                    })}
                  </div>
                  <p className="text-[11px] text-gray-300 leading-relaxed mt-3 bg-black/30 border border-white/5 rounded-lg p-2">
                    {forecast.narrative}
                  </p>
                  {forecast.weatherOutlook?.length > 0 && (
                    <div className="flex items-center gap-3 mt-2 text-[9px] text-gray-600 font-mono overflow-x-auto">
                      <FaCloudRain className="shrink-0" />
                      {forecast.weatherOutlook.slice(0, 7).map((w) => (
                        <span key={w.date} className="whitespace-nowrap">
                          {(w.date || '').slice(5)} {w.precipitation ?? 0}mm
                        </span>
                      ))}
                    </div>
                  )}
                </>
              ) : (
                <div className="py-6 text-xs text-gray-600">
                  {forecast?.reason || 'Forecast unavailable for this point.'}
                </div>
              )}
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      {detailOpen && selectedDistrict && (
        <DistrictMap
          district={selectedDistrict}
          score={selTop?.score ?? assessment?.ensemble_score ?? null}
          live={sel}
          nextScanAt={live?.next_scan_at}
          corridors={corridors}
          route={routeGeo}
          weather={districtWeather}
          onClose={closeDetail}
        />
      )}
    </div>
  );
};

export default GlobePage;
