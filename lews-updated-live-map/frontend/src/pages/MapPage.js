import React, { useState, useEffect, useCallback, useMemo, useRef } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import {
  FaMapMarkedAlt,
  FaLocationArrow,
  FaCrosshairs,
  FaRoad,
  FaCloudRain,
  FaThermometerHalf,
  FaWind,
  FaExclamationTriangle,
  FaCheckCircle,
  FaCopy,
  FaFilter,
  FaShieldAlt,
  FaSpinner,
  FaBrain,
  FaRoute,
  FaBell,
  FaSatellite,
  FaGlobeAsia,
} from 'react-icons/fa';
import toast from 'react-hot-toast';
import { useSearchParams } from 'react-router-dom';
import RiskMap from '../components/RiskMap';
import CatalogRiskMap from '../components/CatalogRiskMap';
import RegionalForecastPanel, { RegionalModelCard, fmtCount, ratioChip } from '../components/RegionalForecastPanel';
import SdmaAlertPanel from '../components/SdmaAlertPanel';
import RiskBadge from '../components/RiskBadge';
import RiskGauge from '../components/RiskGauge';
import SatelliteSnapshotPanel from '../components/SatelliteSnapshotPanel';
import {
  getHighRiskAreas,
  getLiveContext,
  getCorridorsGeoJSON,
  getSettings,
  predictLocation,
  getBestRoute,
  triggerAlert,
  getSatelliteSnapshot,
  getRegionalLiveMap,
  getRegionalStatus,
  getRecordedLandslides,
  getLiveField,
} from '../services/api';
import { NER_CENTER, bandForLevel, fmt, timeAgo } from '../utils/helpers';

// Major serviced towns treated as evacuation targets for "best safe route".
const SAFE_TOWNS = [
  { name: 'Gangtok', lat: 27.33, lon: 88.62 }, { name: 'Shillong', lat: 25.58, lon: 91.88 },
  { name: 'Aizawl', lat: 23.73, lon: 92.72 }, { name: 'Itanagar', lat: 27.10, lon: 93.62 },
  { name: 'Imphal', lat: 24.82, lon: 93.95 }, { name: 'Guwahati', lat: 26.14, lon: 91.74 },
  { name: 'Kohima', lat: 25.67, lon: 94.11 }, { name: 'Agartala', lat: 23.83, lon: 91.29 },
  { name: 'Dimapur', lat: 25.91, lon: 93.73 }, { name: 'Silchar', lat: 24.82, lon: 92.80 },
];

const haversine = (a, b) => {
  const R = 6371, r = (d) => (d * Math.PI) / 180;
  const dLat = r(b.lat - a.lat), dLon = r(b.lon - a.lon);
  const x = Math.sin(dLat / 2) ** 2 +
    Math.cos(r(a.lat)) * Math.cos(r(b.lat)) * Math.sin(dLon / 2) ** 2;
  return 2 * R * Math.asin(Math.sqrt(x));
};

const riskHexFor = (level, score) =>
  level === 'UNKNOWN' ? '#64748b' : bandForLevel(level, score).hex;

// Real band keys. The old HIGH / MEDIUM pair predated the 5-tier scale:
// MEDIUM matched nothing, and HIGH hid SEVERE and CRITICAL sites.
const SITE_FILTERS = {
  ALL: null,
  'HIGH+': ['HIGH', 'SEVERE', 'CRITICAL'],
  MODERATE: ['MODERATE'],
  LOW: ['LOW'],
};

// Three live points per district (390) — the list renders them all.
const SITE_LIST_MAX = 400;
const KIND_LABEL = { riskiest: 'riskiest', moderate: 'moderate', safest: 'safest' };

/** What the browser can do with GPS right now, as a short chip. */
const gpsChip = ({ supported, secure, permission }, fix) => {
  if (!supported) return { text: 'GPS not supported by this browser', cls: 'text-neon-red border-neon-red/40' };
  if (!secure) return { text: 'GPS needs https or localhost', cls: 'text-neon-red border-neon-red/40' };
  if (permission === 'denied') {
    return { text: 'GPS blocked — allow location for this site', cls: 'text-neon-red border-neon-red/40' };
  }
  if (fix) {
    return { text: `GPS locked ±${Math.round(fix.accuracy)} m · ${timeAgo(fix.at)}`, cls: 'text-neon-green border-neon-green/40' };
  }
  if (permission === 'granted') return { text: 'GPS ready', cls: 'text-neon-green border-neon-green/40' };
  return { text: 'GPS available — press “Use my location”', cls: 'text-neon-amber border-neon-amber/40' };
};

const fmtUtcShort = (iso) => {
  const d = iso ? new Date(iso) : null;
  return d && !Number.isNaN(d.getTime()) ? `${d.toISOString().slice(0, 16).replace('T', ' ')} UTC` : '';
};

// ~5 x 6 km box around a point: what the map zooms to for an alert location.
const boxAround = (p) => [p.lon - 0.03, p.lat - 0.025, p.lon + 0.03, p.lat + 0.025];

// focusPoint = { lat, lon, label } from /map?lat=&lon=&label= — set by the
// dashboard's alert feed and the Alert Hub ("open this spot on the map").
const EnsembleMap = ({ focusPoint = null }) => {
  const [areas, setAreas] = useState([]);
  const [filter, setFilter] = useState('ALL');
  const [selected, setSelected] = useState(null);
  const [corridorsGeoJSON, setCorridorsGeoJSON] = useState(null);

  const [pinCoords, setPinCoords] = useState(() => (focusPoint
    ? { lat: focusPoint.lat, lon: focusPoint.lon }
    : { lat: NER_CENTER.lat, lon: NER_CENTER.lon }));
  const [isLocating, setIsLocating] = useState(false);
  const [liveContext, setLiveContext] = useState(null);
  const [loadingContext, setLoadingContext] = useState(false);
  const [activeTab, setActiveTab] = useState('assessment'); // assessment | inspector | locations | seasonal | alert

  // Red dots: recorded landslides (GSI inventory + NASA catalogue), and the dot
  // whose SDMA contacts the Alert tab shows (null = the map pin).
  const [recordedSlides, setRecordedSlides] = useState(null);
  const [alertTarget, setAlertTarget] = useState(null);
  useEffect(() => {
    getRecordedLandslides().then(setRecordedSlides).catch((e) => console.warn('recorded landslides', e.message));
  }, []);

  // Live risk field (riskiest live point per ~5 km cell), re-read every 5 min so
  // it follows the 2-hourly district scans.
  const [liveField, setLiveField] = useState(null);
  useEffect(() => {
    let cancelled = false;
    const load = () => getLiveField(0.05)
      .then((f) => !cancelled && setLiveField(f))
      .catch((e) => console.warn('live field', e.message));
    load();
    const t = setInterval(load, 5 * 60 * 1000);
    return () => { cancelled = true; clearInterval(t); };
  }, []);
  const requestAlert = useCallback((target) => {
    setAlertTarget(target);
    setActiveTab('alert');
  }, []);

  // NE-India regional seasonal forecast (states): live table + model card
  const [nerLive, setNerLive] = useState(null);
  const [regStatus, setRegStatus] = useState(null);
  useEffect(() => {
    if (activeTab !== 'seasonal') return undefined;
    let cancelled = false;
    let timer = null;
    const load = () => {
      getRegionalLiveMap('ner')
        .then((m) => {
          if (cancelled) return;
          setNerLive(m);
          if (m.status !== 'ready' || m.refreshing) timer = setTimeout(load, 5000);
        })
        .catch(() => { if (!cancelled) timer = setTimeout(load, 15000); });
    };
    load();
    if (!regStatus) getRegionalStatus().then((s) => !cancelled && setRegStatus(s)).catch(() => {});
    return () => { cancelled = true; if (timer) clearTimeout(timer); };
  }, [activeTab, regStatus]);

  // Full ensemble assessment + derived actions
  const [prediction, setPrediction] = useState(null);
  const [predicting, setPredicting] = useState(false);
  const [route, setRoute] = useState(null);
  const [routing, setRouting] = useState(false);
  const [alerting, setAlerting] = useState(false);

  const debounceTimerRef = useRef(null);

  // The pin as an alert target, with the ensemble verdict when one was run there.
  const pinAlertTarget = useMemo(() => ({
    lat: pinCoords.lat, lon: pinCoords.lon, kind: 'pin', name: 'Map pin',
    ...(prediction && prediction.risk_level !== 'UNKNOWN'
      && { risk: prediction.risk_level, probability: prediction.ensemble_score }),
  }), [pinCoords.lat, pinCoords.lon, prediction]);

  // Where the pin came from, and what GPS can do here
  const [pinSource, setPinSource] = useState(focusPoint ? 'alert' : 'initial'); // initial | gps | drag | click | site | alert
  const [gpsFix, setGpsFix] = useState(null);            // { lat, lon, accuracy, at }
  const [gpsStatus, setGpsStatus] = useState({
    supported: typeof navigator !== 'undefined' && 'geolocation' in navigator,
    secure: typeof window !== 'undefined' ? window.isSecureContext !== false : true,
    permission: 'unknown',
  });

  // Sentinel-1 snapshot (the CNN-2D's input) for the pin
  const [snap, setSnap] = useState(null);
  const [snapLoading, setSnapLoading] = useState(false);
  const [snapError, setSnapError] = useState(null);
  const [autoSnap, setAutoSnap] = useState(true);
  const [showSnapOnMap, setShowSnapOnMap] = useState(true);
  const [focus, setFocus] = useState(() => (focusPoint ? { bounds: boxAround(focusPoint), nonce: 1 } : null));
  const snapAbortRef = useRef(null);
  const zoomAfterSnapRef = useRef(false);
  const pinRef = useRef(pinCoords);
  const pinSourceRef = useRef(pinSource);
  const gpsFixRef = useRef(gpsFix);
  pinRef.current = pinCoords;
  pinSourceRef.current = pinSource;
  gpsFixRef.current = gpsFix;

  useEffect(() => {
    let status = null;
    let cancelled = false;
    navigator.permissions?.query({ name: 'geolocation' })
      .then((p) => {
        if (cancelled) return;
        status = p;
        setGpsStatus((s) => ({ ...s, permission: p.state }));
        p.onchange = () => setGpsStatus((s) => ({ ...s, permission: p.state }));
      })
      .catch(() => {});
    return () => {
      cancelled = true;
      if (status) status.onchange = null;
    };
  }, []);

  const captureSnapshot = useCallback(async (lat, lon) => {
    snapAbortRef.current?.abort();
    const ctl = new AbortController();
    snapAbortRef.current = ctl;
    // Where this request's location came from, frozen now — the pin may move
    // again before the image arrives.
    const source = pinSourceRef.current;
    const fix = source === 'gps' ? gpsFixRef.current : null;
    setSnapLoading(true);
    setSnapError(null);
    try {
      const s = await getSatelliteSnapshot(lat, lon, { signal: ctl.signal });
      if (ctl.signal.aborted) return;
      setSnap({ ...s, requested: { lat, lon, source, fix } });
      if (zoomAfterSnapRef.current && s.bbox) setFocus({ bounds: s.bbox, nonce: Date.now() });
      zoomAfterSnapRef.current = false;
    } catch (e) {
      if (ctl.signal.aborted) return;
      setSnapError(e.message || 'Satellite snapshot failed');
    } finally {
      if (snapAbortRef.current === ctl) setSnapLoading(false);
    }
  }, []);

  // Every pin move (GPS fix, drag, click, site) re-captures, after a short pause.
  useEffect(() => {
    if (!autoSnap) return undefined;
    const t = setTimeout(() => captureSnapshot(pinCoords.lat, pinCoords.lon), 700);
    return () => clearTimeout(t);
  }, [autoSnap, pinCoords.lat, pinCoords.lon, captureSnapshot]);

  useEffect(() => () => snapAbortRef.current?.abort(), []);

  // The map draws the snapshot with linear filtering (see RiskMap), which would
  // blur a 64x64 image into mush — hand it an 8x nearest-neighbour copy so
  // each radar pixel stays a crisp ~100 m block.
  const [overlayUrl, setOverlayUrl] = useState(null);
  useEffect(() => {
    const src = snap?.images?.rgb;
    setOverlayUrl(null);
    if (!src) return undefined;
    let cancelled = false;
    const img = new Image();
    img.onload = () => {
      if (cancelled) return;
      const k = 8;
      const c = document.createElement('canvas');
      c.width = img.width * k;
      c.height = img.height * k;
      const ctx = c.getContext('2d');
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(img, 0, 0, c.width, c.height);
      // The 6 km footprint's outline, part of the image so it always draws on top.
      ctx.strokeStyle = '#00f0ff';
      ctx.lineWidth = 6;
      ctx.strokeRect(3, 3, c.width - 6, c.height - 6);
      setOverlayUrl(c.toDataURL('image/png'));
    };
    img.onerror = () => !cancelled && setOverlayUrl(src);
    img.src = src;
    return () => { cancelled = true; };
  }, [snap?.images?.rgb]);

  const loadAreas = useCallback(() => {
    getHighRiskAreas().then(setAreas).catch((e) => console.error('areas', e));
  }, []);

  useEffect(() => {
    loadAreas();
    getCorridorsGeoJSON().then(setCorridorsGeoJSON).catch((e) => console.error('corridors', e));
  }, [loadAreas]);

  // The map pins looked frozen because this fetched `areas` exactly once on
  // mount. The backend value does change (risk_grid / inventory refresh on
  // its own TTL) — poll it the same way Dashboard.js does so the map layer
  // isn't stuck showing the first response forever.
  useEffect(() => {
    let cancelled = false;
    let timer = null;
    getSettings()
      .then((s) => Math.max(15, s.refresh_interval_s ?? 60) * 1000)
      .catch(() => 60000)
      .then((refreshMs) => {
        if (!cancelled) timer = setInterval(loadAreas, refreshMs);
      });
    return () => {
      cancelled = true;
      if (timer) clearInterval(timer);
    };
  }, [loadAreas]);

  const fetchLiveContext = useCallback((lat, lon) => {
    if (debounceTimerRef.current) clearTimeout(debounceTimerRef.current);
    setLoadingContext(true);
    debounceTimerRef.current = setTimeout(async () => {
      try {
        setLiveContext(await getLiveContext(lat, lon, 35));
      } catch (err) {
        console.error('live context', err);
      } finally {
        setLoadingContext(false);
      }
    }, 400);
  }, []);

  useEffect(() => {
    fetchLiveContext(pinCoords.lat, pinCoords.lon);
    return () => debounceTimerRef.current && clearTimeout(debounceTimerRef.current);
  }, [fetchLiveContext, pinCoords.lat, pinCoords.lon]);

  // Moving the pin invalidates the previous assessment/route
  const handlePinMove = useCallback((coords, source = 'click') => {
    if (source === 'gps') {
      setGpsFix({ lat: coords.lat, lon: coords.lon, accuracy: coords.accuracy ?? 0, at: new Date().toISOString() });
      // The map's locate control keeps tracking: ignore jitter of an
      // already-placed GPS pin, or every update would refetch the image.
      if (pinSourceRef.current === 'gps' && haversine(pinRef.current, coords) < 0.15) return;
      zoomAfterSnapRef.current = true;     // show the user their own spot's image
    }
    setPinCoords({ lat: coords.lat, lon: coords.lon });
    setPinSource(source);
    setPrediction(null);
    setRoute(null);
    fetchLiveContext(coords.lat, coords.lon);
  }, [fetchLiveContext]);

  // A new alert location while already on this page (the first one is applied
  // by the initial state above): move the pin there and zoom in.
  const focusKey = focusPoint ? `${focusPoint.lat},${focusPoint.lon}` : null;
  const appliedFocusRef = useRef(focusKey);
  useEffect(() => {
    if (!focusPoint || focusKey === appliedFocusRef.current) return;
    appliedFocusRef.current = focusKey;
    handlePinMove({ lat: focusPoint.lat, lon: focusPoint.lon }, 'alert');
    setFocus({ bounds: boxAround(focusPoint), nonce: Date.now() });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [focusKey]);

  const handleLocateMe = () => {
    if (!navigator.geolocation) {
      toast.error('Geolocation is not supported by this browser');
      return;
    }
    setIsLocating(true);
    const id = toast.loading('Acquiring GPS position…');
    navigator.geolocation.getCurrentPosition(
      (pos) => {
        setIsLocating(false);
        toast.dismiss(id);
        toast.success(`GPS locked · ±${Math.round(pos.coords.accuracy)} m`);
        setGpsStatus((s) => ({ ...s, permission: 'granted' }));
        handlePinMove({ lat: pos.coords.latitude, lon: pos.coords.longitude, accuracy: pos.coords.accuracy }, 'gps');
      },
      (err) => {
        setIsLocating(false);
        toast.dismiss(id);
        if (err.code === 1) setGpsStatus((s) => ({ ...s, permission: 'denied' }));
        const msg = err.code === 1
          ? 'GPS permission denied — drag the crosshair pin or type coordinates instead.'
          : err.code === 2
            ? 'GPS position unavailable — check network/location services.'
            : 'GPS timed out — drag the pin manually.';
        toast.error(msg);
      },
      { enableHighAccuracy: true, timeout: 10000, maximumAge: 0 }
    );
  };

  const runAssessment = async () => {
    setPredicting(true);
    setActiveTab('assessment');
    try {
      // The pin's own DEM slope (~30 m), the same basis the site pins are
      // scored on — the default used the ~18 km grid cell's coarse slope class.
      const res = await predictLocation(pinCoords.lat, pinCoords.lon, { fineTerrain: true });
      setPrediction(res);
      setRoute(null);
      if (res.risk_level === 'UNKNOWN') toast.error(res.recommendation || 'Model not loaded');
      else toast.success(`Ensemble: ${res.risk_level} · ${(res.ensemble_score * 100).toFixed(0)}%`);
    } catch (e) {
      console.error(e);
      // The API client's message says what actually failed (backend detail,
      // timeout, or "Cannot reach the backend"); a fixed text hid real errors.
      toast.error(`Assessment failed — ${e.message || 'is the backend running?'}`);
    } finally {
      setPredicting(false);
    }
  };

  const runBestRoute = async () => {
    setRouting(true);
    try {
      const dest = SAFE_TOWNS
        .map((t) => ({ ...t, d: haversine(pinCoords, t) }))
        .sort((a, b) => a.d - b.d)[0];
      const r = await getBestRoute(pinCoords, dest);
      setRoute({ ...r, destination: dest });
      toast.success(`Route to ${dest.name}: ${r.summary}`);
    } catch (e) {
      console.error(e);
      toast.error('Routing failed');
    } finally {
      setRouting(false);
    }
  };

  const sendAlert = async () => {
    const lvl = prediction?.risk_level || liveContext?.risk?.risk_level || 'HIGH';
    const town = liveContext?.location?.nearest_town || 'NER';
    // Escalate to a voice call on the TOP bands.
    //
    // This was `lvl === 'HIGH'`, so a CRITICAL assessment — the most severe band
    // there is — got SMS only, while HIGH got the phone call. The confirmation
    // dialog carried the same inversion.
    const withCall = lvl === 'SEVERE' || lvl === 'CRITICAL';
    if (!window.confirm(
      `Send a REAL emergency alert (SMS${withCall ? ' + voice call' : ''}) to the configured phone?\n\n`
      + `Risk: ${lvl} · Location: ${pinCoords.lat.toFixed(4)}, ${pinCoords.lon.toFixed(4)} (${town})`
    )) return;
    setAlerting(true);
    try {
      const r = await triggerAlert({
        message: `LEWS ${lvl} landslide risk near ${town}. ${prediction?.recommendation || 'Take precautions and move to a safe corridor.'}`,
        level: lvl,
        latitude: pinCoords.lat,
        longitude: pinCoords.lon,
        location: town,
        include_call: withCall,
        include_sms: true,
      });
      const d = r.dispatch || {};
      const parts = [];
      if (d.voice?.success) parts.push('📞 call placed');
      if (d.sms?.success) parts.push('✉️ SMS sent');
      if (r.sent) {
        toast.success(`Alert dispatched — ${parts.join(' · ') || 'ok'} (${r.mode || 'live'})`);
        if (d.sms?.skipped) toast(d.sms.reason, { icon: 'ℹ️', duration: 6000 });
      } else if (r.mode === 'mock') {
        toast('Logged only — Twilio is not configured (mock mode)', { icon: '📝' });
      } else {
        toast.error(`NOT delivered — ${d.voice?.detail || d.sms?.reason || d.sms?.detail || 'no channel succeeded'}`);
      }
    } catch (e) {
      toast.error(e.message || 'Alert dispatch failed');
    } finally {
      setAlerting(false);
    }
  };

  const handleCopyCoords = async () => {
    const text = `${pinCoords.lat.toFixed(5)}, ${pinCoords.lon.toFixed(5)}`;
    try {
      // `navigator.clipboard` is undefined on insecure origins, and the bare
      // call threw a TypeError that surfaced as an unhandled rejection.
      if (!navigator.clipboard) throw new Error('Clipboard unavailable');
      await navigator.clipboard.writeText(text);
      toast.success('Coordinates copied');
    } catch {
      toast(text, { icon: '📋', duration: 6000 });
    }
  };

  const filteredAreas = areas.filter(
    (a) => !SITE_FILTERS[filter] || SITE_FILTERS[filter].includes((a.risk || '').toUpperCase())
  );

  const risk = liveContext?.risk || {};
  const weather = liveContext?.weather || {};
  const roads = liveContext?.road_connectivity || {};
  const locationInfo = liveContext?.location || {};

  const predMarker = prediction && prediction.risk_level !== 'UNKNOWN'
    ? { lat: pinCoords.lat, lon: pinCoords.lon,
        color: riskHexFor(prediction.risk_level, prediction.ensemble_score),
        level: prediction.risk_level }
    : null;

  return (
    <div className="space-y-4 h-full flex flex-col">
      <motion.div
        initial={{ opacity: 0, y: -8 }}
        animate={{ opacity: 1, y: 0 }}
        className="flex flex-col sm:flex-row sm:items-center justify-between gap-4"
      >
        <div>
          <div className="flex items-center gap-2 mb-1">
            <FaMapMarkedAlt className="text-neon-cyan" />
            <span className="section-title">Live GIS · GPS · Ensemble Risk</span>
          </div>
          <h1 className="font-display text-2xl font-bold tracking-wide">
            NER Landslide Early Warning Map
          </h1>
        </div>

        <div className="flex items-center gap-2 flex-wrap">
          {(() => {
            const chip = gpsChip(gpsStatus, gpsFix);
            return (
              <span className={`px-2.5 py-1.5 rounded-xl border bg-black/30 text-[11px] font-mono flex items-center gap-1.5 ${chip.cls}`}
                title="Browser GPS status. A GPS fix moves the pin; the Sentinel-1 snapshot and the CNN-2D follow it.">
                <FaCrosshairs /> {chip.text}
              </span>
            );
          })()}
          <button
            onClick={handleLocateMe}
            disabled={isLocating}
            className="px-3 py-2 rounded-xl bg-neon-cyan text-black font-semibold text-xs flex items-center gap-2 shadow-[0_0_15px_rgba(0,240,255,0.4)] hover:brightness-110 active:scale-95 transition-all disabled:opacity-60"
          >
            {isLocating ? <FaSpinner className="animate-spin" /> : <FaLocationArrow />}
            <span>Use my location</span>
          </button>
          <button
            onClick={runAssessment}
            disabled={predicting}
            className="px-3 py-2 rounded-xl bg-white/5 border border-neon-cyan/40 text-neon-cyan font-semibold text-xs flex items-center gap-2 hover:bg-neon-cyan/10 active:scale-95 transition-all disabled:opacity-60"
          >
            {predicting ? <FaSpinner className="animate-spin" /> : <FaBrain />}
            <span>Assess risk</span>
          </button>
          <button
            onClick={runBestRoute}
            disabled={routing}
            className="px-3 py-2 rounded-xl bg-white/5 border border-white/15 text-gray-200 font-semibold text-xs flex items-center gap-2 hover:bg-white/10 active:scale-95 transition-all disabled:opacity-60"
          >
            {routing ? <FaSpinner className="animate-spin" /> : <FaRoute />}
            <span>Best safe route</span>
          </button>
          <button
            onClick={sendAlert}
            disabled={alerting}
            className="px-3 py-2 rounded-xl bg-neon-red/15 border border-neon-red/50 text-neon-red font-semibold text-xs flex items-center gap-2 hover:bg-neon-red/25 active:scale-95 transition-all disabled:opacity-60"
          >
            {alerting ? <FaSpinner className="animate-spin" /> : <FaExclamationTriangle />}
            <span>Send alert</span>
          </button>
        </div>
      </motion.div>

      <div className="grid grid-cols-1 xl:grid-cols-4 gap-4 flex-1 min-h-0">
        <div className="xl:col-span-3 glass-panel overflow-hidden flex flex-col min-h-[520px] relative">
          <div className="px-4 py-2.5 border-b border-white/5 flex items-center justify-between text-xs text-gray-400 bg-black/30">
            <div className="flex items-center gap-2 min-w-0">
              <FaCrosshairs className="text-neon-cyan shrink-0" />
              {pinSource === 'alert' && focusPoint ? (
                <span className="text-neon-amber truncate">
                  <strong>From the alert feed:</strong> {focusPoint.label || 'alert location'} ·{' '}
                  <span className="font-mono">{focusPoint.lat.toFixed(4)}, {focusPoint.lon.toFixed(4)}</span>
                  <span className="text-gray-400"> — the pin is on the riskiest live point; “Assess risk” scores it now.</span>
                </span>
              ) : (
                <span>
                  <strong>Use my location</strong>, click the map or drag the crosshair — the Sentinel-1 image
                  below follows the pin. Then “Assess risk”.
                </span>
              )}
            </div>
            {loadingContext && (
              <div className="flex items-center gap-1 text-neon-cyan font-mono text-[11px] animate-pulse">
                <FaSpinner className="animate-spin" /><span>Reading terrain…</span>
              </div>
            )}
          </div>

          <div className="flex-1 min-h-[480px]">
            <RiskMap
              areas={filteredAreas}
              height="100%"
              activePin={pinCoords}
              onPinDrag={handlePinMove}
              showDraggablePin
              corridorsGeoJSON={corridorsGeoJSON}
              routeGeoJSON={route?.geojson}
              predictionMarker={predMarker}
              selectedId={selected?.id}
              onLocationSelect={handlePinMove}
              satelliteOverlay={snap?.images && snap.bbox ? {
                key: `${snap.scene_id || 'scene'}|${snap.bbox.join(',')}`,
                url: overlayUrl,
                bbox: snap.bbox,
                footprint: snap.footprint,
                visible: showSnapOnMap,
                label: `${snap.satellite || 'Sentinel-1'} · image taken ${fmtUtcShort(snap.acquired)} · CNN-2D input`,
              } : null}
              focusBounds={focus}
              recordedSlides={recordedSlides}
              onAlertRequest={requestAlert}
              liveField={liveField}
            />
          </div>
        </div>

        <div className="glass-panel overflow-hidden flex flex-col max-h-[720px]">
          <div className="flex items-center border-b border-white/5 text-xs font-display">
            {[
              ['assessment', 'Assess'],
              ['inspector', 'Inspect'],
              ['locations', `Sites (${filteredAreas.length})`],
              ['seasonal', 'Seasonal'],
              ['alert', 'Alert'],
            ].map(([id, label]) => (
              <button
                key={id}
                onClick={() => setActiveTab(id)}
                className={`flex-1 px-3 py-2.5 transition-all ${
                  activeTab === id ? 'bg-neon-cyan/10 text-white border-b-2 border-neon-cyan' : 'text-gray-500 hover:text-white'
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          {/* ---------------- ASSESSMENT TAB ---------------- */}
          {activeTab === 'assessment' && (
            <div className="flex-1 overflow-y-auto p-4 space-y-4">
              <div className="p-3.5 rounded-xl bg-white/[0.03] border border-white/10 space-y-2">
                <div className="flex items-center justify-between">
                  <span className="text-[10px] uppercase tracking-widest text-gray-400 font-mono">Target coordinate</span>
                  <button onClick={handleCopyCoords} className="text-gray-400 hover:text-neon-cyan text-xs flex items-center gap-1">
                    <FaCopy /> Copy
                  </button>
                </div>
                <div className="font-mono text-sm text-neon-cyan font-semibold">
                  {pinCoords.lat.toFixed(4)}° N, {pinCoords.lon.toFixed(4)}° E
                </div>
                <div className="text-xs text-gray-300">
                  {!liveContext ? (
                    <span className="text-gray-500">Locating…</span>
                  ) : locationInfo.state ? (
                    <>📍 {locationInfo.state}
                      {locationInfo.nearest_town && (
                        <span className="text-gray-500">
                          {' '}· {fmt(locationInfo.distance_to_town_km, 0)} km from {locationInfo.nearest_town}
                        </span>
                      )}
                    </>
                  ) : (
                    <span className="text-neon-amber">
                      Outside the covered region
                      {locationInfo.nearest_town && ` · nearest district HQ ${locationInfo.nearest_town}, `
                        + `${fmt(locationInfo.distance_to_town_km, 0)} km`}
                    </span>
                  )}
                </div>
              </div>

              <AnimatePresence mode="wait">
                {predicting && (
                  <motion.div key="load" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
                    className="py-10 flex flex-col items-center gap-3 text-gray-500">
                    <div className="w-12 h-12 rounded-full border-2 border-neon-cyan/20 border-t-neon-cyan animate-spin" />
                    <span className="text-xs font-mono uppercase tracking-widest">Running ensemble…</span>
                  </motion.div>
                )}

                {!predicting && !prediction && (
                  <motion.div key="empty" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
                    className="py-10 text-center text-sm text-gray-500 px-4">
                    <FaBrain className="mx-auto text-3xl text-neon-cyan/30 mb-3" />
                    Press <span className="text-neon-cyan">Assess risk</span> to run RF + PINN + CNN-1D + LSTM
                    {' '}(+ Sentinel-1 CNN-2D when a patch is available).
                  </motion.div>
                )}

                {!predicting && prediction && (
                  <motion.div key="res" initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}
                    className="space-y-4">
                    <div className="p-4 rounded-xl bg-white/[0.03] border border-white/10 flex flex-col items-center">
                      <div className="w-full flex items-center justify-between mb-2">
                        <span className="section-title">Ensemble verdict</span>
                        <RiskBadge level={prediction.risk_level} size="sm" pulse />
                      </div>
                      <RiskGauge probability={prediction.ensemble_score} size={150} />
                      {prediction.recommendation && (
                        <p className="text-[11px] text-gray-300 leading-relaxed mt-2 bg-black/30 border border-white/5 rounded-lg p-2">
                          {prediction.recommendation}
                        </p>
                      )}
                    </div>

                    {/* per-model breakdown */}
                    <div className="p-3.5 rounded-xl bg-white/[0.03] border border-white/10 space-y-2">
                      <span className="section-title">Model breakdown</span>
                      {Object.entries(prediction.individual_predictions || {}).map(([k, v]) => (
                        <div key={k}>
                          <div className="flex justify-between text-[11px] mb-0.5">
                            <span className="text-gray-400 uppercase font-mono">{k}</span>
                            <span className="font-mono text-gray-300">{(v * 100).toFixed(0)}%</span>
                          </div>
                          <div className="h-1.5 rounded-full bg-void-900 overflow-hidden">
                            <div className="h-full rounded-full bg-neon-cyan/80" style={{ width: `${Math.min(100, v * 100)}%` }} />
                          </div>
                        </div>
                      ))}
                      {!Object.keys(prediction.individual_predictions || {}).length && (
                        <p className="text-[11px] text-gray-500">No sub-model scores (model not loaded).</p>
                      )}
                    </div>

                    {/* satellite + weather */}
                    <div className="grid grid-cols-2 gap-2 text-xs">
                      <div className="p-2.5 rounded-lg bg-black/40 border border-white/5">
                        <span className="text-gray-500 text-[10px] flex items-center gap-1"><FaSatellite /> Sentinel-1</span>
                        <span className={`font-semibold ${prediction.satellite?.available ? 'text-neon-green' : 'text-gray-400'}`}>
                          {prediction.satellite?.available ? 'Patch used' : 'Not available'}
                        </span>
                        {prediction.satellite?.acquired && (
                          <span className="block text-[9px] text-gray-400">taken {fmtUtcShort(prediction.satellite.acquired)}</span>
                        )}
                        {prediction.satellite?.model && (
                          <span className="block text-[9px] text-gray-600">{prediction.satellite.model}</span>
                        )}
                      </div>
                      <div className="p-2.5 rounded-lg bg-black/40 border border-white/5">
                        <span className="text-gray-500 text-[10px] flex items-center gap-1"><FaCloudRain /> Weather</span>
                        <span className="font-semibold text-gray-200">
                          {prediction.weather_snapshot?.condition || '—'}
                        </span>
                        <span className="block text-[9px] text-gray-600">
                          {fmt(prediction.weather_snapshot?.rainfall_24h, 1)} mm / 24h · {fmt(prediction.weather_snapshot?.temp, 0)}°C
                        </span>
                      </div>
                    </div>

                    {/* 7-day precursor / time-series trend */}
                    {prediction.temporal_precursors && (
                      <div className="p-3.5 rounded-xl bg-white/[0.03] border border-neon-amber/20 space-y-2">
                        <span className="section-title flex items-center gap-1.5">
                          <FaBrain className="text-neon-amber" /> {prediction.temporal_precursors.window_days}-Day Precursor Trend
                        </span>
                        {prediction.temporal_precursors.rainfall_series?.length > 0 && (() => {
                          const series = prediction.temporal_precursors.rainfall_series;
                          const attn = prediction.temporal_precursors.attention;
                          const w = attn?.available ? attn.attention_weights : null;
                          const peak = attn?.peak_day_index;
                          const max = Math.max(1, ...series);
                          return (
                            <div>
                              <div className="flex items-end gap-1 h-12">
                                {series.map((v, i) => (
                                  <div key={i} className="flex-1 flex flex-col justify-end h-full">
                                    <div
                                      className={`rounded-t ${i === peak ? 'bg-neon-amber' : 'bg-neon-cyan/60'}`}
                                      style={{ height: `${Math.max(6, (v / max) * 100)}%` }}
                                      title={`${v} mm${w ? ` · attention ${(w[i] * 100).toFixed(0)}%` : ''}`}
                                    />
                                  </div>
                                ))}
                              </div>
                              {w && (
                                <div className="flex gap-1 mt-1">
                                  {w.map((val, i) => (
                                    <div key={i} className="flex-1 text-center">
                                      <div className="h-0.5 rounded bg-neon-amber"
                                        style={{ opacity: 0.25 + val * 1.5 }} />
                                      <span className="text-[8px] text-gray-600 font-mono">
                                        {(val * 100).toFixed(0)}
                                      </span>
                                    </div>
                                  ))}
                                </div>
                              )}
                              <div className="flex justify-between text-[8px] text-gray-600 font-mono">
                                <span>d-{series.length - 1}</span>
                                <span>{w ? 'attention %' : 'mm/day'}</span>
                                <span>today</span>
                              </div>
                            </div>
                          );
                        })()}

                        {prediction.temporal_precursors.attention?.available && (
                          <div className="p-2 rounded-lg bg-neon-amber/10 border border-neon-amber/30 text-[10px] text-gray-200">
                            <span className="font-semibold text-neon-amber">Bahdanau attention:</span>{' '}
                            {(prediction.temporal_precursors.attention.peak_weight * 100).toFixed(0)}% of the
                            temporal signal on <span className="font-mono">{prediction.temporal_precursors.attention.peak_day_offset}</span>
                            {prediction.temporal_precursors.attention.peak_day_date
                              ? ` (${prediction.temporal_precursors.attention.peak_day_date})`
                              : ''}
                            <span className="block text-[8px] text-gray-500 mt-0.5">
                              {prediction.temporal_precursors.attention.architecture}
                            </span>
                          </div>
                        )}
                        <div className="grid grid-cols-2 gap-2 text-[11px]">
                          <div className="p-2 rounded bg-black/40 border border-white/5">
                            <span className="text-gray-500 block text-[9px]">7d Rainfall</span>
                            <span className="font-mono font-bold text-white">
                              {prediction.temporal_precursors.rainfall_7d_sum_mm} mm
                              <span className={prediction.temporal_precursors.rainfall_trend_mm_per_day > 0 ? 'text-neon-red' : 'text-neon-green'}>
                                {' '}({prediction.temporal_precursors.rainfall_trend_mm_per_day > 0 ? '↑' : '↓'}
                                {Math.abs(prediction.temporal_precursors.rainfall_trend_mm_per_day).toFixed(1)}/day)
                              </span>
                            </span>
                          </div>
                          <div className="p-2 rounded bg-black/40 border border-white/5">
                            <span className="text-gray-500 block text-[9px]">Soil Moisture Δ</span>
                            <span className="font-mono font-bold text-white">
                              {prediction.temporal_precursors.soil_moisture_trend > 0 ? '+' : ''}
                              {prediction.temporal_precursors.soil_moisture_trend}
                            </span>
                          </div>
                          <div className="p-2 rounded bg-black/40 border border-white/5">
                            <span className="text-gray-500 block text-[9px]">Thermal Spike</span>
                            <span className="font-mono font-bold text-white">{prediction.temporal_precursors.temp_spike_c}°C</span>
                          </div>
                          <div className="p-2 rounded bg-black/40 border border-white/5">
                            <span className="text-gray-500 block text-[9px]">Seismic (30d)</span>
                            <span className="font-mono font-bold text-white">
                              {prediction.temporal_precursors.earthquake_7d_count} evt · M{prediction.temporal_precursors.earthquake_max_magnitude}
                            </span>
                          </div>
                        </div>
                        <p className="text-[10px] text-gray-400 leading-relaxed">{prediction.temporal_precursors.narrative}</p>
                      </div>
                    )}

                    {route && (
                      <div className="p-3.5 rounded-xl bg-white/[0.03] border border-neon-cyan/20 space-y-1.5">
                        <span className="section-title flex items-center gap-1.5"><FaRoute className="text-neon-cyan" /> Suggested route</span>
                        <p className="text-[11px] text-gray-300">{route.summary}</p>
                        <div className="flex justify-between text-[10px] text-gray-500 font-mono">
                          <span>→ {route.destination?.name}</span>
                          <span>{route.distance_km != null ? `${route.distance_km} km` : ''} · {route.provider}</span>
                        </div>
                      </div>
                    )}

                    {prediction.alert_dispatched && (
                      <div className="p-2.5 rounded-lg bg-neon-red/10 border border-neon-red/30 text-[11px] text-gray-200 flex items-center gap-2">
                        <FaBell className="text-neon-red" />
                        Auto-alert {prediction.alert_dispatched.success ? 'sent' : 'attempted'} ({prediction.alert_dispatched.mode})
                      </div>
                    )}
                  </motion.div>
                )}
              </AnimatePresence>
            </div>
          )}

          {/* ---------------- LIVE INSPECTOR TAB ---------------- */}
          {activeTab === 'inspector' && (
            <div className="flex-1 overflow-y-auto p-4 space-y-4">
              {/* Every value here used to fall back to an invented number when
                  missing (risk 0.15, slope 12°, FS 2.5, 24 °C, 5 km/h, a green
                  LOW badge, "STABLE") — indistinguishable from a real reading. */}
              <div className="p-4 rounded-xl bg-white/[0.03] border border-white/10 flex flex-col items-center">
                <div className="w-full flex items-center justify-between mb-2">
                  <span className="section-title">Spatial prior (risk grid)</span>
                  <RiskBadge level={risk.risk_score != null ? risk.risk_level : null} score={risk.risk_score} size="sm" pulse />
                </div>
                {risk.risk_score != null
                  ? <RiskGauge probability={risk.risk_score} size={140} />
                  : <p className="py-8 text-xs text-gray-500">No grid score for this point.</p>}
                <p className="text-[11px] text-gray-500 font-mono mt-1 text-center">
                  ~18 km cell · {risk.as_of ? `rescored ${timeAgo(risk.as_of)}` : 'original static snapshot'}
                </p>
              </div>

              <div className="p-3.5 rounded-xl bg-white/[0.03] border border-white/10 space-y-2.5">
                <div className="flex items-center justify-between">
                  <span className="section-title flex items-center gap-1.5"><FaShieldAlt className="text-neon-cyan" /> PINN physics</span>
                  {risk.is_unstable == null
                    ? <span className="text-[10px] text-gray-500 font-bold">—</span>
                    : risk.is_unstable
                      ? <span className="text-[10px] text-neon-red flex items-center gap-1 font-bold"><FaExclamationTriangle /> UNSTABLE</span>
                      : <span className="text-[10px] text-neon-green flex items-center gap-1 font-bold"><FaCheckCircle /> STABLE</span>}
                </div>
                <div className="grid grid-cols-2 gap-2 text-xs">
                  <div className="p-2 rounded bg-black/40 border border-white/5">
                    <span className="text-gray-500 block text-[10px]">Slope (cell class)</span>
                    <span className="font-mono text-sm font-bold text-white">{fmt(risk.slope_deg, 0)}°</span>
                  </div>
                  <div className="p-2 rounded bg-black/40 border border-white/5">
                    <span className="text-gray-500 block text-[10px]">Factor of Safety</span>
                    <span className={`font-mono text-sm font-bold ${
                      risk.factor_of_safety == null ? 'text-gray-400'
                        : risk.factor_of_safety < 1 ? 'text-neon-red' : 'text-neon-green'}`}>
                      {fmt(risk.factor_of_safety, 2)}
                    </span>
                  </div>
                </div>
              </div>

              <div className="p-3.5 rounded-xl bg-white/[0.03] border border-white/10 space-y-2">
                <span className="section-title flex items-center gap-1.5"><FaCloudRain className="text-neon-cyan" /> Live meteorology</span>
                <div className="grid grid-cols-3 gap-2 text-center text-xs">
                  <div className="p-2 rounded bg-black/40 border border-white/5">
                    <FaCloudRain className="mx-auto text-neon-cyan mb-1 text-xs" />
                    <span className="text-gray-500 block text-[9px]">Rain</span>
                    <span className="font-mono font-bold text-white">{fmt(weather.precipitation_rate, 1)} mm/h</span>
                  </div>
                  <div className="p-2 rounded bg-black/40 border border-white/5">
                    <FaThermometerHalf className="mx-auto text-neon-amber mb-1 text-xs" />
                    <span className="text-gray-500 block text-[9px]">Temp</span>
                    <span className="font-mono font-bold text-white">{fmt(weather.temperature_c, 0)}°C</span>
                  </div>
                  <div className="p-2 rounded bg-black/40 border border-white/5">
                    <FaWind className="mx-auto text-neon-cyan mb-1 text-xs" />
                    <span className="text-gray-500 block text-[9px]">Wind</span>
                    <span className="font-mono font-bold text-white">{fmt(weather.wind_speed_kmh, 0)} km/h</span>
                  </div>
                </div>
              </div>

              <div className="p-3.5 rounded-xl bg-white/[0.03] border border-white/10 space-y-2">
                <span className="section-title flex items-center gap-1.5"><FaRoad className="text-neon-cyan" /> Road connectivity</span>
                <div className="text-xs space-y-1.5">
                  <div className="flex justify-between"><span className="text-gray-400">Nearest corridor</span>
                    <span className="font-bold text-gray-200">{roads.nearest_corridor_name || 'None in range'}</span></div>
                  {roads.nearest_corridor_distance_km != null && (
                    <div className="flex justify-between"><span className="text-gray-400">Distance</span>
                      <span className="font-mono text-neon-cyan font-bold">{roads.nearest_corridor_distance_km} km</span></div>
                  )}
                  <div className="flex justify-between"><span className="text-gray-400">Status</span>
                    <span className="font-semibold uppercase text-[11px] text-neon-amber">{roads.nearest_corridor_status || 'unknown'}</span></div>
                </div>
              </div>
            </div>
          )}

          {/* ---------------- SITES TAB ---------------- */}
          {activeTab === 'locations' && (
            <div className="flex flex-col h-full">
              <div className="px-4 py-3 border-b border-white/5 flex items-center justify-between gap-2">
                <div className="flex items-center gap-2 min-w-0">
                  <FaFilter className="text-neon-cyan text-xs shrink-0" />
                  <span className="font-display text-xs uppercase tracking-widest text-white truncate">Live district points</span>
                </div>
                <div className="flex gap-1 shrink-0">
                  {Object.keys(SITE_FILTERS).map((f) => (
                    <button key={f} onClick={() => setFilter(f)}
                      className={`px-2 py-0.5 rounded text-[10px] font-mono ${filter === f ? 'bg-neon-cyan/20 text-neon-cyan border border-neon-cyan' : 'text-gray-500'}`}>
                      {f}
                    </button>
                  ))}
                </div>
              </div>
              <p className="px-4 py-2 text-[10px] text-gray-500 border-b border-white/5">
                Every lat/long of every district (~1.1 km grid) is scored live every 2 h; each
                district shows its riskiest, moderate and safest point. Ranked by live risk.
                {filteredAreas.length > SITE_LIST_MAX && ` Top ${SITE_LIST_MAX} listed; all are on the map.`}
              </p>
              <div className="overflow-y-auto flex-1 divide-y divide-white/5">
                {filteredAreas.length === 0 && (
                  <p className="px-4 py-6 text-xs text-gray-600 text-center">No sites in this band right now.</p>
                )}
                {filteredAreas.slice(0, SITE_LIST_MAX).map((a) => (
                  <button key={a.id}
                    onClick={() => { setSelected(a); handlePinMove({ lat: a.lat, lon: a.lon }, 'site'); setActiveTab('assessment'); }}
                    className={`w-full text-left px-4 py-3 hover:bg-white/[0.03] transition-colors ${selected?.id === a.id ? 'bg-neon-cyan/5 border-l-2 border-neon-cyan' : ''}`}>
                    <div className="flex items-center justify-between mb-1">
                      <span className="text-xs font-medium text-gray-200 truncate pr-2">{a.name}</span>
                      <RiskBadge level={a.risk} score={a.probability} size="sm" />
                    </div>
                    <div className="flex justify-between gap-2 text-[10px] text-gray-500 font-mono">
                      <span className="truncate">
                        {[KIND_LABEL[a.kind], a.state, a.slope_deg != null && `${fmt(a.slope_deg, 0)}° slope`]
                          .filter(Boolean).join(' · ')}
                      </span>
                      <span className={`shrink-0 ${a.stale ? 'text-neon-amber' : ''}`}>
                        {a.probability != null ? `${fmt(a.probability * 100, 0)}% ${a.stale ? 'stale' : 'live'}` : 'not scored'}
                      </span>
                    </div>
                  </button>
                ))}
              </div>
            </div>
          )}

          {/* ---------------- SEASONAL TAB (NE-India regional time series) ---------------- */}
          {activeTab === 'seasonal' && (
            <div className="flex-1 overflow-y-auto p-4 space-y-4">
              <div className="p-3.5 rounded-xl bg-white/[0.03] border border-white/10 space-y-2">
                <span className="section-title">Seasonal forecast · the pin's state</span>
                <RegionalForecastPanel lat={pinCoords.lat} lon={pinCoords.lon} dataset="ner" />
              </div>

              <div className="p-3.5 rounded-xl bg-white/[0.03] border border-white/10 space-y-2">
                <span className="section-title">All NE-India states · {nerLive?.month || 'this month'}</span>
                {nerLive?.status === 'ready' ? (
                  <div className="divide-y divide-white/5">
                    {[...nerLive.regions].sort((a, b) => b.expected - a.expected).map((r) => {
                      const chip = ratioChip(r.ratio, r.expected);
                      return (
                        <button key={r.id} onClick={() => handlePinMove({ lat: r.lat, lon: r.lon }, 'site')}
                          className="w-full text-left py-1.5 flex items-center justify-between gap-2 hover:bg-white/[0.03]">
                          <span className="text-[11px] text-gray-200 truncate">{r.name}</span>
                          <span className="flex items-center gap-2 shrink-0">
                            <span className="font-mono text-[10px] text-gray-400"
                              title={`rain ${r.rain_mm_day} vs normal ${r.rain_normal_mm_day} mm/day`}>
                              {fmtCount(r.expected)} exp.
                            </span>
                            <span className={`px-1.5 py-0.5 rounded border text-[9px] ${chip.cls}`}>
                              {chip.short ? `${chip.short} ×${r.ratio.toFixed(1)}` : `×${r.ratio.toFixed(1)}`}
                            </span>
                          </span>
                        </button>
                      );
                    })}
                  </div>
                ) : (
                  <p className="text-[11px] text-neon-cyan font-mono flex items-center gap-2">
                    <FaSpinner className="animate-spin" /> Fetching live weather for the states…
                  </p>
                )}
                <p className="text-[10px] text-gray-500 leading-snug">
                  Expected reported landslides this month, and × vs the same month at normal weather (NASA POWER
                  rain + soil wetness, Open-Meteo forecast). Click a state to move the pin there.
                </p>
              </div>

              {regStatus && (
                <div className="p-3.5 rounded-xl bg-white/[0.03] border border-white/10">
                  <RegionalModelCard status={regStatus} dataset="ner" />
                </div>
              )}
              <p className="text-[10px] text-gray-500 leading-snug">
                The project's only dated NE-India landslides are the NASA catalogue's (ner_landslides.csv is its NE
                subset; the GSI field inventory has no dates), so this is that record at state scale, 2010–2017.
              </p>
            </div>
          )}

          {/* ---------------- ALERT TAB (SDMA directory, rerouted calls) ---------------- */}
          {activeTab === 'alert' && (
            <div className="flex-1 overflow-y-auto p-4 space-y-3">
              <p className="text-[10px] text-gray-500 leading-snug">
                Click any dot on the map — a live district point or a red recorded-landslide dot — and press
                “Alert SDMA for this dot”, or use the pin. Calls ring your phone and say which authority they were meant for.
              </p>
              <SdmaAlertPanel target={alertTarget || pinAlertTarget}
                onUsePin={alertTarget ? () => setAlertTarget(null) : null} />
            </div>
          )}
        </div>
      </div>

      <SatelliteSnapshotPanel
        snap={snap}
        loading={snapLoading}
        error={snapError}
        pin={pinCoords}
        autoCapture={autoSnap}
        onToggleAuto={() => setAutoSnap((v) => !v)}
        showOnMap={showSnapOnMap}
        onToggleMap={() => setShowSnapOnMap((v) => !v)}
        onCapture={() => captureSnapshot(pinCoords.lat, pinCoords.lon)}
        onZoom={() => snap?.bbox && setFocus({ bounds: snap.bbox, nonce: Date.now() })}
      />
    </div>
  );
};

// Two separate risk maps on one page: the live NER ensemble (unchanged), and
// the catalog fatality-risk model (XGBoost on the NASA Global Landslide
// Catalog). The tab lives in the URL (?model=catalog) so it can be linked.
const MAP_TABS = [
  { id: 'ensemble', label: 'Ensemble · live NER risk', icon: FaBrain,
    hint: 'RF + PINN + CNN-1D + LSTM (+ Sentinel-1 CNN-2D), scored on live weather' },
  { id: 'catalog', label: 'Catalog ML · fatality risk', icon: FaGlobeAsia,
    hint: 'XGBoost trained on the NASA Global Landslide Catalog: is a reported landslide fatal?' },
];

const MapPage = () => {
  const [params, setParams] = useSearchParams();
  const tab = params.get('model') === 'catalog' ? 'catalog' : 'ensemble';
  // /map?lat=&lon=&label= — an alert's location to open the live map on.
  const fLat = parseFloat(params.get('lat'));
  const fLon = parseFloat(params.get('lon'));
  const focusPoint = Number.isFinite(fLat) && Number.isFinite(fLon) && Math.abs(fLat) <= 90 && Math.abs(fLon) <= 180
    ? { lat: fLat, lon: fLon, label: params.get('label') || '' }
    : null;
  const selectTab = (id) => {
    if (id === tab) return;
    // Each tab owns its own query parameters; switching starts the other one clean.
    setParams(id === 'catalog' ? { model: 'catalog' } : {}, { replace: false });
  };
  return (
    <div className="space-y-4 h-full flex flex-col">
      <div className="flex gap-2 flex-wrap" role="tablist" aria-label="Risk map model">
        {MAP_TABS.map(({ id, label, icon: Icon, hint }) => (
          <button
            key={id}
            role="tab"
            aria-selected={tab === id}
            onClick={() => selectTab(id)}
            title={hint}
            className={`px-4 py-2 rounded-xl border text-xs font-display tracking-wide flex items-center gap-2 transition-all ${
              tab === id
                ? 'bg-neon-cyan/15 border-neon-cyan text-white shadow-[0_0_12px_rgba(0,240,255,0.25)]'
                : 'bg-black/30 border-white/10 text-gray-400 hover:text-white hover:border-white/30'}`}
          >
            <Icon className={tab === id ? 'text-neon-cyan' : ''} />
            {label}
          </button>
        ))}
      </div>
      {tab === 'catalog' ? <CatalogRiskMap /> : <EnsembleMap focusPoint={focusPoint} />}
    </div>
  );
};

export default MapPage;
