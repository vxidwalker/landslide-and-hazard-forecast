import React, { useState, useEffect, useMemo, useRef } from 'react';
import { useLocation, Link } from 'react-router-dom';
import { motion } from 'framer-motion';
import { HiOutlineSparkles } from 'react-icons/hi';
import {
  FaMapMarkerAlt, FaBrain, FaShieldAlt, FaExclamationCircle, FaHistory, FaChartLine, FaDatabase, FaLink,
} from 'react-icons/fa';
import toast from 'react-hot-toast';
import { FaSatellite, FaCloudRain, FaBrain as FaBrain2 } from 'react-icons/fa';
import RiskGauge from '../components/RiskGauge';
import RiskBadge from '../components/RiskBadge';
import { ForecastChart, PointHistoryChart } from '../components/RiskCharts';
import { predictLocation, getForecast, getReplayEvents, getPointHistory } from '../services/api';
import { NER_CENTER, fmt } from '../utils/helpers';

/* Dates are plain 'YYYY-MM-DD' strings in UTC, matching the backend's `as_of`. */
const utcDay = (offsetDays = 0) => new Date(Date.now() + offsetDays * 86400000).toISOString().slice(0, 10);
const shiftDay = (day, n) => {
  const d = new Date(`${day}T00:00:00Z`);
  d.setUTCDate(d.getUTCDate() + n);
  return d.toISOString().slice(0, 10);
};
const daysBetween = (a, b) => Math.round((new Date(`${b}T00:00:00Z`) - new Date(`${a}T00:00:00Z`)) / 86400000);
const LEADS = [0, 1, 3, 7];
const INPUT_CATEGORIES = [
  ['rainfall', 'Rainfall'], ['soil_moisture', 'Soil moisture'], ['seismic', 'Seismic activity'],
  ['temporal', 'Temporal features'], ['weather', 'Weather'], ['vegetation', 'Vegetation'],
  ['terrain', 'Terrain'], ['satellite', 'Satellite (Sentinel-1)'],
];
const INPUT_STATUS = {
  ok: { text: 'real data', cls: 'border-neon-green/40 text-neon-green' },
  proxy: { text: 'proxy', cls: 'border-neon-amber/40 text-neon-amber' },
  pending: { text: 'filled (pending fetch)', cls: 'border-neon-amber/40 text-neon-amber' },
  unavailable: { text: 'missing → training median', cls: 'border-gray-500/40 text-gray-400' },
};

/**
 * Where to start: router state (links inside the app) or the query string,
 * so a replay can be shared as /predict?lat=24.1077&lon=94.0396&as_of=2015-07-29.
 */
const initialTarget = (location) => {
  const q = new URLSearchParams(location.search);
  const num = (v) => (v != null && v !== '' && Number.isFinite(Number(v)) ? Number(v) : null);
  const lat = location.state?.lat ?? num(q.get('lat'));
  const lon = location.state?.lon ?? num(q.get('lon'));
  const asOf = location.state?.asOf ?? (/^\d{4}-\d{2}-\d{2}$/.test(q.get('as_of') || '') ? q.get('as_of') : null);
  return { lat, lon, asOf, eventId: location.state?.eventId ?? q.get('event') };
};

/** The recorded landslide a replay link refers to: by id, else same point within ±30 days. */
const findLinkedEvent = (list, start) => {
  if (start.eventId) {
    const byId = list.find((e) => e.id === String(start.eventId));
    if (byId) return byId;
  }
  const near = list.filter((e) => Math.abs(e.latitude - start.lat) < 1e-4
    && Math.abs(e.longitude - start.lon) < 1e-4
    && Math.abs(daysBetween(start.asOf, e.date)) <= 30);
  near.sort((a, b) => Math.abs(daysBetween(start.asOf, a.date)) - Math.abs(daysBetween(start.asOf, b.date)));
  return near[0] || null;
};

const PredictPage = () => {
  const location = useLocation();
  const [start] = useState(() => initialTarget(location));
  const [lat, setLat] = useState(start.lat ?? NER_CENTER.lat);
  const [lon, setLon] = useState(start.lon ?? NER_CENTER.lon);
  const [mode, setMode] = useState(start.asOf ? 'replay' : 'live');
  const [asOf, setAsOf] = useState(start.asOf ?? utcDay(-1));
  const [events, setEvents] = useState(null);           // replay presets
  const [unseenOnly, setUnseenOnly] = useState(false);
  const [event, setEvent] = useState(null);             // selected recorded landslide
  const [result, setResult] = useState(null);
  const [resultEvent, setResultEvent] = useState(null); // the event the shown result relates to
  const [forecast, setForecast] = useState(null);
  const [history, setHistory] = useState(null);
  const [loading, setLoading] = useState(false);
  // The selected event as of when a prediction returns (not when it was sent):
  // a replay started from a link learns its event only once the list loads.
  const eventRef = useRef(null);
  eventRef.current = event;

  const maxDay = utcDay(-1);
  const minDay = events?.minDate || '2000-01-01';

  useEffect(() => {
    if (mode !== 'replay' || events) return;
    getReplayEvents({ limit: 600 })
      .then(setEvents)
      .catch((e) => {
        toast.error(`Could not load recorded landslides: ${e.message}`);
        setEvents({ events: [], total: 0, inTraining: 0, minDate: '2000-01-01' });
      });
  }, [mode, events]);

  const eventOptions = useMemo(
    () => (events?.events || []).filter((e) => !unseenOnly || !e.in_training),
    [events, unseenOnly],
  );

  const pickEvent = (id) => {
    const e = (events?.events || []).find((x) => x.id === id) || null;
    setEvent(e);
    if (e) {
      setLat(e.latitude);
      setLon(e.longitude);
      setAsOf(e.date);
    }
  };

  const runPrediction = async () => {
    // `isNaN('')` is false (the empty string coerces to 0), so a blank latitude
    // field used to pass validation and post `latitude: 0` — a point in the Gulf
    // of Guinea — as if it were a real request.
    const la = Number(String(lat).trim());
    const lo = Number(String(lon).trim());
    if (String(lat).trim() === '' || String(lon).trim() === ''
        || !Number.isFinite(la) || !Number.isFinite(lo)) {
      toast.error('Enter valid coordinates');
      return;
    }
    if (la < -90 || la > 90 || lo < -180 || lo > 180) {
      toast.error('Latitude must be -90..90 and longitude -180..180');
      return;
    }
    const replay = mode === 'replay';
    if (replay && (!asOf || asOf < minDay || asOf > maxDay)) {
      toast.error(`Pick a replay date between ${minDay} and ${maxDay}`);
      return;
    }
    const opts = replay ? { asOf } : {};
    setLoading(true);
    setForecast(null);
    setHistory(null);
    try {
      const data = await predictLocation(la, lo, opts);
      setResult(data);
      setResultEvent(replay ? eventRef.current : null);
      if (data.risk_level === 'UNKNOWN') {
        toast.error(data.recommendation || 'Model not loaded');
      } else {
        toast.success(`${replay ? `Replay ${asOf}` : 'Ensemble'}: ${data.risk_level}`);
      }
      // After the nowcast, so the forecast reads the weather it just cached.
      getForecast(la, lo, opts)
        .then(setForecast)
        .catch((e) => setForecast({ available: false, reason: e.message }));
      if (!replay) {
        getPointHistory(la, lo, { days: 30 })
          .then(setHistory)
          .catch((e) => setHistory({ available: false, reason: e.message }));
      }
    } catch (e) {
      toast.error(e.message || 'Prediction failed');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    // `!= null`, not truthiness: lat/lon of 0 are valid coordinates.
    if (start.lat != null && start.lon != null) {
      runPrediction();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // A replay started from a link picks up its recorded landslide once the list loads.
  useEffect(() => {
    if (!events || event || !start.asOf || start.lat == null || start.lon == null) return;
    const match = findLinkedEvent(events.events, start);
    if (match) {
      setEvent(match);
      if (result?.mode === 'replay') setResultEvent(match);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [events]);

  const factors = result?.factors
    ? Object.entries(result.factors).map(([key, val]) => ({
        key,
        label: key.replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase()),
        value: val?.value,
      }))
    : [];

  const isReplay = result?.mode === 'replay';

  const copyReplayLink = async () => {
    const q = new URLSearchParams({
      lat: String(result.lat), lon: String(result.lon), as_of: result.asOf,
      ...(resultEvent && { event: resultEvent.id }),
    });
    const url = `${window.location.origin}/predict?${q.toString()}`;
    try {
      await navigator.clipboard.writeText(url);
      toast.success('Replay link copied');
    } catch {
      toast(url, { duration: 8000 });
    }
  };
  const relation = (() => {
    if (!isReplay || !resultEvent || !result?.asOf) return null;
    const n = daysBetween(result.asOf, resultEvent.date);
    if (n === 0) return 'the day of the recorded landslide';
    return n > 0 ? `${n} day${n > 1 ? 's' : ''} before the recorded landslide`
      : `${-n} day${n < -1 ? 's' : ''} after the recorded landslide`;
  })();

  return (
    <div className="space-y-6 max-w-6xl mx-auto">
      <motion.div initial={{ opacity: 0, y: -8 }} animate={{ opacity: 1, y: 0 }}>
        <div className="flex items-center gap-2 mb-1">
          <HiOutlineSparkles className="text-neon-cyan text-lg" />
          <span className="section-title">AI Inference Engine</span>
        </div>
        <h1 className="font-display text-2xl font-bold tracking-wide">Location Risk Prediction</h1>
        <p className="text-sm text-gray-500 mt-1">
          Ensemble model · CNN + RNN + Random Forest + Physics-Informed Neural Network
        </p>
      </motion.div>

      <div className="grid grid-cols-1 lg:grid-cols-5 gap-6">
        {/* Input panel */}
        <div className="lg:col-span-2 space-y-5">
          <div className="glass-panel p-5 space-y-4">
            <h3 className="font-display text-xs uppercase tracking-widest text-white flex items-center gap-2">
              <FaMapMarkerAlt className="text-neon-cyan" /> Target Coordinates
            </h3>

            {/* Live vs replay */}
            <div className="grid grid-cols-2 gap-1 p-1 rounded-xl bg-void-900/80 border border-white/5">
              {[['live', 'Live now'], ['replay', 'Replay a past date']].map(([key, label]) => (
                <button
                  key={key}
                  type="button"
                  onClick={() => setMode(key)}
                  className={`text-xs py-1.5 rounded-lg transition-colors ${mode === key
                    ? 'bg-neon-cyan/15 text-neon-cyan border border-neon-cyan/30'
                    : 'text-gray-400 hover:text-gray-200 border border-transparent'}`}
                >
                  {label}
                </button>
              ))}
            </div>

            {mode === 'replay' && (
              <div className="space-y-3">
                <div>
                  <label className="text-[10px] uppercase tracking-wider text-gray-500 mb-1 block">
                    Recorded landslide (NASA inventory, deadliest first)
                  </label>
                  <select
                    value={event?.id || ''}
                    onChange={(e) => pickEvent(e.target.value)}
                    className="input-field text-xs"
                    disabled={!events}
                  >
                    <option value="">{events ? '— none: any point and date —' : 'Loading…'}</option>
                    {eventOptions.map((e) => (
                      <option key={e.id} value={e.id}>
                        {e.date} · {e.title.slice(0, 48)} · {e.state}
                        {e.fatalities ? ` · ${e.fatalities} dead` : ''}
                        {e.in_training ? ' · [trained on]' : ' · [unseen]'}
                      </option>
                    ))}
                  </select>
                  <label className="flex items-center gap-2 mt-1.5 text-[11px] text-gray-500">
                    <input type="checkbox" checked={unseenOnly} onChange={(e) => setUnseenOnly(e.target.checked)} />
                    Only events the model never saw in training
                    {events && <span className="text-gray-600">({events.total - events.inTraining} of {events.total})</span>}
                  </label>
                </div>
                <div>
                  <label className="text-[10px] uppercase tracking-wider text-gray-500 mb-1 block">
                    Conditions as of (end of day, UTC)
                  </label>
                  <input
                    type="date"
                    value={asOf}
                    min={minDay}
                    max={maxDay}
                    onChange={(e) => setAsOf(e.target.value)}
                    className="input-field font-mono text-sm"
                  />
                  {event && (
                    <div className="flex flex-wrap gap-1.5 mt-2">
                      {LEADS.map((n) => {
                        const day = shiftDay(event.date, -n);
                        return (
                          <button
                            key={n}
                            type="button"
                            onClick={() => setAsOf(day)}
                            className={`text-[11px] px-2 py-1 rounded-lg border transition-colors ${asOf === day
                              ? 'border-neon-amber/50 text-neon-amber bg-neon-amber/10'
                              : 'border-white/10 text-gray-400 hover:text-gray-200'}`}
                          >
                            {n === 0 ? 'Event day' : `${n} day${n > 1 ? 's' : ''} before`}
                          </button>
                        );
                      })}
                    </div>
                  )}
                </div>
                <p className="text-[11px] text-gray-500 leading-relaxed">
                  Scored exactly like a training row: the 7 days of archived weather ending on that
                  date (Open-Meteo / ERA5), that day's rain total, USGS quakes in the 30 days before, and
                  Sentinel-1 from the 20 days before (VV+VH scenes, from Oct 2014).
                </p>
              </div>
            )}

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="text-[10px] uppercase tracking-wider text-gray-500 mb-1 block">Latitude</label>
                <input
                  type="number"
                  step="0.0001"
                  value={lat}
                  onChange={(e) => { setLat(e.target.value); setEvent(null); }}
                  className="input-field font-mono text-sm"
                  placeholder="26.1445"
                />
              </div>
              <div>
                <label className="text-[10px] uppercase tracking-wider text-gray-500 mb-1 block">Longitude</label>
                <input
                  type="number"
                  step="0.0001"
                  value={lon}
                  onChange={(e) => { setLon(e.target.value); setEvent(null); }}
                  className="input-field font-mono text-sm"
                  placeholder="91.7362"
                />
              </div>
            </div>
            <button
              onClick={runPrediction}
              disabled={loading}
              className="btn-primary w-full flex items-center justify-center gap-2"
            >
              {loading ? (
                <>
                  <span className="w-4 h-4 border-2 border-neon-cyan/30 border-t-neon-cyan rounded-full animate-spin" />
                  {mode === 'replay' ? 'Reading the archive…' : 'Running Ensemble…'}
                </>
              ) : (
                <>
                  {mode === 'replay' ? <FaHistory /> : <FaBrain />}
                  {mode === 'replay' ? `Replay ${asOf || ''}` : 'Run AI Prediction'}
                </>
              )}
            </button>
          </div>

          <div className="glass-panel p-5">
            <h3 className="font-display text-xs uppercase tracking-widest text-white mb-3 flex items-center gap-2">
              <FaShieldAlt className="text-neon-cyan" /> Physics Constraint
            </h3>
            <p className="text-xs text-gray-400 leading-relaxed mb-3">
              The PINN member trains with an infinite-slope factor of safety that
              includes pore-water pressure (m = soil saturation):
            </p>
            <div className="bg-void-900/80 rounded-xl p-3 font-mono text-[11px] text-neon-cyan/90 border border-neon-cyan/10 overflow-x-auto">
              FS = (c′ + (γ − m·γw) z cos²β tanφ′) / (γ z sinβ cosβ)
            </div>
            {/* Matches PhysicsInformedNN.compute_factor_of_safety / physics_penalty:
                c' = 10 kPa, phi' = 30 deg, gamma = 18, gamma_w = 9.81 kN/m3, z = 3 m;
                the penalty is coupled to the prediction p so it shapes training. */}
            <p className="text-[11px] text-gray-500 mt-3">
              c′ = 10 kPa, φ′ = 30°, γ = 18 kN/m³, γw = 9.81 kN/m³, z = 3 m. Where a
              slope is unstable (FS &lt; 1) the loss adds{' '}
              <code className="text-gray-400">0.5·(1−FS)·(1−p)</code>, so the member is
              penalised for calling a wet, steep slope safe. It is a training-time
              constraint, not a per-request output.
            </p>
          </div>
        </div>

        {/* Results */}
        <div className="lg:col-span-3">
          {!result && !loading && (
            <div className="glass-panel h-full min-h-[360px] flex flex-col items-center justify-center text-center p-8">
              <HiOutlineSparkles className="text-4xl text-neon-cyan/30 mb-4" />
              <p className="text-gray-400 text-sm">
                {mode === 'replay'
                  ? 'Pick a recorded landslide (or any point and date) and replay it'
                  : 'Enter coordinates and run the ensemble to see risk assessment'}
              </p>
            </div>
          )}

          {loading && (
            <div className="glass-panel h-full min-h-[360px] flex flex-col items-center justify-center gap-4">
              <div className="w-14 h-14 rounded-full border-2 border-neon-cyan/20 border-t-neon-cyan animate-spin" />
              <p className="text-sm font-mono text-gray-500 tracking-widest uppercase">Inferencing…</p>
            </div>
          )}

          {result && !loading && (
            <motion.div
              initial={{ opacity: 0, scale: 0.98 }}
              animate={{ opacity: 1, scale: 1 }}
              className="space-y-5"
            >
              {isReplay && (
                <div className="glass-panel p-4 border border-neon-amber/30 bg-neon-amber/5">
                  <div className="flex flex-wrap items-center gap-2">
                    <FaHistory className="text-neon-amber" />
                    <span className="font-display text-xs uppercase tracking-widest text-neon-amber">
                      Replay · conditions as of {result.asOf}
                    </span>
                    {resultEvent && (
                      <span
                        className={`text-[10px] px-2 py-0.5 rounded-full border ${resultEvent.in_training
                          ? 'border-gray-500/40 text-gray-400'
                          : 'border-neon-green/40 text-neon-green'}`}
                      >
                        {resultEvent.in_training ? 'In the training set — in-sample' : 'Never seen in training'}
                      </span>
                    )}
                    <button type="button" onClick={copyReplayLink}
                      className="ml-auto inline-flex items-center gap-1 text-[11px] text-gray-400 hover:text-neon-cyan">
                      <FaLink className="text-[10px]" /> Copy link
                    </button>
                  </div>
                  {resultEvent && (
                    <p className="text-xs text-gray-400 mt-2">
                      {relation[0].toUpperCase() + relation.slice(1)} on {resultEvent.date}:{' '}
                      <span className="text-gray-200">{resultEvent.title}</span>, {resultEvent.state}
                      {resultEvent.fatalities ? ` — ${resultEvent.fatalities} deaths` : ''}
                      {resultEvent.trigger ? ` (trigger: ${resultEvent.trigger.replace(/_/g, ' ')})` : ''}.
                    </p>
                  )}
                </div>
              )}

              <div className="glass-panel p-6 flex flex-col sm:flex-row items-center gap-8">
                <RiskGauge probability={result.probability} size={160} />
                <div className="flex-1 space-y-3">
                  <div className="flex items-center gap-3">
                    <RiskBadge level={result.risk_level} size="lg" pulse={!isReplay} />
                    <span className="font-display text-2xl font-bold">
                      {(result.probability * 100).toFixed(1)}%
                    </span>
                  </div>
                  <p className="text-sm text-gray-400">
                    Coordinates: <span className="font-mono text-neon-cyan">{fmt(result.lat, 4)}, {fmt(result.lon, 4)}</span>
                  </p>
                  {/* The "Factor of Safety (physics)" line was removed: the
                      backend never returned `fs_physics` or
                      `contributing_factors.factor_of_safety`, so the guard was
                      always false and this branch was unreachable dead code. */}
                  {result.recommendation && (
                    <div className="flex items-start gap-2 mt-2 p-3 rounded-xl bg-neon-red/5 border border-neon-red/20">
                      <FaExclamationCircle className="text-neon-red mt-0.5 flex-shrink-0" />
                      <p className="text-xs text-gray-300 leading-relaxed">{result.recommendation}</p>
                    </div>
                  )}
                </div>
              </div>

              {/* Every input category the model used, where it came from, and whether it was real */}
              {result.inputs && (
                <div className="glass-panel p-5">
                  <h3 className="font-display text-xs uppercase tracking-widest text-white mb-1 flex items-center gap-2">
                    <FaDatabase className="text-neon-cyan" /> Inputs Used
                  </h3>
                  <p className="text-[11px] text-gray-600 mb-3">
                    Every category is fetched live (or from the archive for a replay) and cleaned before the
                    model sees it. Anything missing is filled from the training medians, and anything outside
                    the range the model was trained on is clamped to it — both are marked here.
                  </p>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                    {INPUT_CATEGORIES.map(([key, label]) => {
                      const c = result.inputs[key] || { status: 'unavailable' };
                      const st = INPUT_STATUS[c.status] || INPUT_STATUS.unavailable;
                      const vals = Object.entries(c.values || {}).filter(([, v]) => v !== null && v !== undefined);
                      return (
                        <div key={key} className="rounded-xl border border-white/5 bg-black/20 p-3">
                          <div className="flex items-center justify-between gap-2">
                            <span className="text-xs font-semibold text-gray-200">{label}</span>
                            <span className={`text-[10px] px-1.5 py-0.5 rounded border ${st.cls}`}>{st.text}</span>
                          </div>
                          <p className="text-[10px] text-gray-500 mt-1 leading-snug">
                            {c.source}{c.detail ? ` · ${c.detail}` : ''}
                          </p>
                          {c.reason && c.status !== 'ok' && (
                            <p className="text-[10px] text-neon-amber/80 mt-0.5 leading-snug">{c.reason}</p>
                          )}
                          {vals.length > 0 && (
                            <p className="text-[10px] font-mono text-gray-400 mt-1">
                              {vals.map(([k, v]) => `${k.replace(/_/g, ' ')} ${typeof v !== 'number' ? v : Number.isInteger(v) ? v : fmt(v, Math.abs(v) < 10 ? 2 : 0)}`).join(' · ')}
                            </p>
                          )}
                          {(c.clamped || []).map((cl) => (
                            <p key={cl.input} className="text-[10px] text-neon-amber/80 mt-0.5 leading-snug">
                              {cl.input.replace(/_/g, ' ')} {fmt(cl.value, 1)} is outside the training range — scored as{' '}
                              {Object.entries(cl.scored_as).map(([g, v]) => `${fmt(v, 1)} (${g})`).join(', ')}
                            </p>
                          ))}
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}

              {/* Forecast curve: from now, or from the replayed date with what actually happened next */}
              <div className="glass-panel p-5">
                <h3 className="font-display text-xs uppercase tracking-widest text-white mb-1 flex items-center gap-2">
                  <FaChartLine className="text-neon-cyan" /> 7-Day Risk Forecast
                  <span className="text-gray-500 normal-case tracking-normal font-sans">
                    {isReplay ? `· as issued on ${result.asOf}` : '· from today'}
                  </span>
                </h3>
                {!forecast && (
                  <p className="text-xs text-gray-500 py-6 text-center">Loading forecast…</p>
                )}
                {forecast && !forecast.available && (
                  <p className="text-xs text-gray-500 py-6 text-center">Forecast unavailable: {forecast.reason}</p>
                )}
                {forecast?.available && (
                  <>
                    <ForecastChart forecast={forecast} eventDate={resultEvent?.date} />
                    <p className="text-[11px] text-gray-400 leading-relaxed bg-black/30 border border-white/5 rounded-lg p-2 mt-3">
                      {forecast.narrative}
                    </p>
                    <p className="text-[10px] text-gray-600 mt-2">
                      {isReplay
                        ? `Bars: the forecast head fed only what was observable on ${result.asOf}. Blue line: rain that actually fell afterwards — shown for comparison, never fed to the model.`
                        : 'Bars: the forecast head fed only today\'s observed window. Dashed line: Open-Meteo rain outlook — context only, not a model input.'}
                    </p>
                  </>
                )}
              </div>

              {/* Per-model ensemble breakdown */}
              {result.individual_predictions && Object.keys(result.individual_predictions).length > 0 && (
                <div className="glass-panel p-5">
                  <h3 className="font-display text-xs uppercase tracking-widest text-white mb-4 flex items-center gap-2">
                    <FaBrain2 className="text-neon-cyan" /> Ensemble Members
                  </h3>
                  <div className="space-y-3">
                    {Object.entries(result.individual_predictions).map(([k, v]) => (
                      <div key={k}>
                        <div className="flex justify-between text-xs mb-1">
                          <span className="text-gray-400 uppercase font-mono">{k}</span>
                          <span className="font-mono text-gray-300">{(v * 100).toFixed(1)}%</span>
                        </div>
                        <div className="h-1.5 rounded-full bg-void-900 overflow-hidden">
                          <div className="h-full rounded-full bg-neon-cyan/80 transition-all duration-700"
                            style={{ width: `${Math.min(100, v * 100)}%` }} />
                        </div>
                      </div>
                    ))}
                  </div>
                  <p className="text-[11px] text-gray-500 mt-3">
                    Equal-weight average → ensemble {(result.ensemble_score * 100).toFixed(1)}%
                    {result.individual_predictions.cnn2d != null && ' · includes Sentinel-1 CNN-2D'}
                  </p>
                </div>
              )}

              {/* Satellite + weather context */}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                <div className="glass-panel p-4">
                  <h3 className="font-display text-[11px] uppercase tracking-widest text-white mb-2 flex items-center gap-2">
                    <FaSatellite className="text-neon-cyan" /> Sentinel-1
                  </h3>
                  <p className={`text-sm font-semibold ${result.satellite?.available ? 'text-neon-green' : 'text-gray-400'}`}>
                    {result.satellite?.available ? 'Patch acquired' : 'Not available'}
                  </p>
                  <p className="text-[11px] text-gray-500 mt-1">
                    {result.satellite?.model ? `model: ${result.satellite.model}` : result.satellite?.reason || '—'}
                    {result.satellite?.cached ? ' · cached' : ''}
                    {result.satellite?.acquired ? ` · scene ${String(result.satellite.acquired).slice(0, 10)}` : ''}
                  </p>
                </div>
                <div className="glass-panel p-4">
                  <h3 className="font-display text-[11px] uppercase tracking-widest text-white mb-2 flex items-center gap-2">
                    <FaCloudRain className="text-neon-cyan" /> {isReplay ? `Weather on ${result.asOf}` : 'Live Weather'}
                  </h3>
                  {result.weather_snapshot ? (
                    <>
                      <p className="text-sm font-semibold text-gray-200">{result.weather_snapshot.condition}</p>
                      <p className="text-[11px] text-gray-500 mt-1">
                        {isReplay ? 'max ' : ''}{result.weather_snapshot.temp ?? '—'}°C ·
                        {result.weather_snapshot.humidity != null && ` ${result.weather_snapshot.humidity}% RH ·`}
                        {' '}{result.weather_snapshot.rainfall_24h ?? 0} mm{isReplay ? ' that day' : '/24h'}
                        <span className="text-gray-600"> ({result.weather_snapshot.source})</span>
                      </p>
                    </>
                  ) : <p className="text-sm text-gray-500">—</p>}
                </div>
              </div>

              {result.temporal_precursors && (
                <div className="glass-panel p-5">
                  <h3 className="font-display text-xs uppercase tracking-widest text-white mb-3 flex items-center gap-2">
                    <FaBrain2 className="text-neon-amber" /> {result.temporal_precursors.window_days}-Day Precursor Trend
                  </h3>
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs mb-3">
                    <div>
                      <span className="text-gray-500 block text-[10px]">7d Rainfall</span>
                      <span className="font-mono font-bold text-white">{result.temporal_precursors.rainfall_7d_sum_mm} mm</span>
                    </div>
                    <div>
                      <span className="text-gray-500 block text-[10px]">Rain Trend</span>
                      <span className={`font-mono font-bold ${result.temporal_precursors.rainfall_trend_mm_per_day > 0 ? 'text-neon-red' : 'text-neon-green'}`}>
                        {result.temporal_precursors.rainfall_trend_mm_per_day > 0 ? '↑' : '↓'} {Math.abs(result.temporal_precursors.rainfall_trend_mm_per_day).toFixed(1)}/day
                      </span>
                    </div>
                    <div>
                      <span className="text-gray-500 block text-[10px]">Soil Moisture Δ</span>
                      <span className="font-mono font-bold text-white">{result.temporal_precursors.soil_moisture_trend}</span>
                    </div>
                    <div>
                      <span className="text-gray-500 block text-[10px]">Seismic (30d)</span>
                      <span className="font-mono font-bold text-white">
                        {result.temporal_precursors.earthquake_7d_count} evt · M{result.temporal_precursors.earthquake_max_magnitude}
                      </span>
                    </div>
                  </div>
                  <p className="text-[11px] text-gray-400 leading-relaxed bg-black/30 border border-white/5 rounded-lg p-2">
                    {result.temporal_precursors.narrative}
                  </p>

                  {result.temporal_precursors.attention?.available && (
                    <div className="mt-4">
                      <div className="flex items-center justify-between mb-2">
                        <span className="text-[10px] uppercase tracking-widest text-neon-amber font-display">
                          Bahdanau Attention · per-day weight
                        </span>
                        <span className="text-[10px] text-gray-500 font-mono">
                          peak {result.temporal_precursors.attention.peak_day_offset}
                          {' '}({(result.temporal_precursors.attention.peak_weight * 100).toFixed(0)}%)
                        </span>
                      </div>
                      <div className="flex items-end gap-1 h-16">
                        {result.temporal_precursors.attention.attention_weights.map((w, i) => {
                          const maxW = Math.max(...result.temporal_precursors.attention.attention_weights);
                          const isPeak = i === result.temporal_precursors.attention.peak_day_index;
                          return (
                            <div key={i} className="flex-1 flex flex-col items-center justify-end h-full">
                              <span className="text-[8px] text-gray-500 font-mono mb-0.5">{(w * 100).toFixed(0)}%</span>
                              <div className={`w-full rounded-t ${isPeak ? 'bg-neon-amber' : 'bg-neon-amber/35'}`}
                                style={{ height: `${Math.max(6, (w / maxW) * 100)}%` }}
                                title={result.temporal_precursors.attention.attention_dates?.[i] || `d-${result.temporal_precursors.attention.window_days - 1 - i}`} />
                              <span className="text-[8px] text-gray-600 font-mono mt-0.5">
                                d-{result.temporal_precursors.attention.window_days - 1 - i}
                              </span>
                            </div>
                          );
                        })}
                      </div>
                      <p className="text-[10px] text-gray-600 mt-2 font-mono">
                        {result.temporal_precursors.attention.architecture}
                      </p>
                    </div>
                  )}
                </div>
              )}

              {/* What the database holds for the nearest monitored point (live only) */}
              {!isReplay && (
                <div className="glass-panel p-5">
                  <div className="flex items-center justify-between mb-1">
                    <h3 className="font-display text-xs uppercase tracking-widest text-white flex items-center gap-2">
                      <FaDatabase className="text-neon-cyan" /> Stored Risk History
                    </h3>
                    <Link to="/risk-db" className="text-[11px] text-neon-cyan/80 hover:text-neon-cyan">
                      Risk database →
                    </Link>
                  </div>
                  {!history && <p className="text-xs text-gray-500 py-4 text-center">Loading…</p>}
                  {history && !history.available && (
                    <p className="text-xs text-gray-500 py-4">{history.reason}</p>
                  )}
                  {history?.available && (
                    <>
                      <p className="text-[11px] text-gray-500 mb-3">
                        Nearest monitored lattice point: {history.point.district}, {history.point.state} ·{' '}
                        <span className="font-mono">{fmt(history.point.lat, 3)}, {fmt(history.point.lon, 3)}</span> ·{' '}
                        {fmt(history.point.distance_km, 2)} km away · slope {fmt(history.point.slope_deg, 0)}°
                      </p>
                      {history.scans.length > 0
                        ? <PointHistoryChart scans={history.scans} />
                        : <p className="text-xs text-gray-500">No scans of this point in the last {history.days} days.</p>}
                      <p className="text-[10px] text-gray-600 mt-2">
                        {history.scans.length} stored scan{history.scans.length === 1 ? '' : 's'} in the last {history.days} days
                        {' '}(one every 2 h while the backend runs) · {history.daily.length} daily record{history.daily.length === 1 ? '' : 's'}.
                        The lattice score uses the point's 30 m slope under its ~25 km weather block, so it can
                        differ slightly from the prediction above.
                      </p>
                    </>
                  )}
                </div>
              )}

              {factors.length > 0 && (
                <div className="glass-panel p-5">
                  <h3 className="font-display text-xs uppercase tracking-widest text-white mb-1">
                    Model Inputs
                  </h3>
                  {/* Renamed from "Feature Contributions", and the bar chart is
                      gone.

                      Every bar was driven by `weight: 0.2` and
                      `contribution: 'medium'`, constants the API client stamped
                      onto every factor — so all nine bars were identical in
                      length and colour no matter what the inputs were. It read
                      as model attribution and carried zero information. Real
                      attribution would need SHAP or RF feature importances from
                      the backend; until that exists, the values are shown
                      plainly. */}
                  <p className="text-[11px] text-gray-600 mb-4">
                    The exact values fed to the ensemble for this point{isReplay ? ` as of ${result.asOf}` : ''}.
                  </p>
                  <dl className="grid grid-cols-1 sm:grid-cols-2 gap-x-6 gap-y-1.5 text-xs">
                    {factors.map((f) => (
                      <div key={f.key} className="flex justify-between border-b border-white/5 py-1">
                        <dt className="text-gray-400">{f.label}</dt>
                        <dd className="font-mono text-gray-200">{fmt(f.value, 2)}</dd>
                      </div>
                    ))}
                  </dl>
                </div>
              )}
            </motion.div>
          )}
        </div>
      </div>
    </div>
  );
};

export default PredictPage;
