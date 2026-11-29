import React, { useState, useEffect, useCallback } from 'react';
import { motion } from 'framer-motion';
import {
  FaExclamationTriangle, FaBell, FaHistory, FaBrain,
  FaCloudRain, FaMapMarkedAlt, FaShieldAlt, FaSatellite, FaSyncAlt, FaTimes, FaUndo, FaMapMarkerAlt
} from 'react-icons/fa';
import toast from 'react-hot-toast';
import { useNavigate } from 'react-router-dom';
import {
  BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid, Cell
} from 'recharts';
import StatCard from '../components/StatCard';
import RiskMap from '../components/RiskMap';
import RiskBadge from '../components/RiskBadge';
import { useAlerts } from '../App';
import {
  getDashboardSummary, getHighRiskAreas, getSettings,
  dismissAlert, restoreAlert, restoreDismissedAlerts,
} from '../services/api';
import { RISK_BANDS, fmt, timeAgo, hasCoords, mapLinkFor } from '../utils/helpers';

const fadeUp = {
  hidden: { opacity: 0, y: 16 },
  show: (i) => ({ opacity: 1, y: 0, transition: { delay: i * 0.06, duration: 0.4 } }),
};

const Dashboard = () => {
  const [summary, setSummary] = useState(null);
  const [areas, setAreas] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [refreshMs, setRefreshMs] = useState(60000);
  const { alerts, refresh: refreshAlerts } = useAlerts();
  const navigate = useNavigate();
  const openOnMap = (a) => {
    if (hasCoords(a)) navigate(mapLinkFor(a.latitude, a.longitude, a.location || a.title));
  };
  // Ids removed in this tab that the server has not yet confirmed — hidden at
  // once so the click feels instant; pruned when the refreshed list says so.
  const [hiding, setHiding] = useState(() => new Set());

  useEffect(() => {
    setHiding((s) => {
      if (!s.size) return s;
      const left = new Set([...s].filter((id) => !alerts.some((a) => a.id === id && a.dismissed)));
      return left.size === s.size ? s : left;
    });
  }, [alerts]);

  const unhide = (id) => setHiding((s) => {
    const n = new Set(s);
    n.delete(id);
    return n;
  });

  // The feed = the log minus what the user removed from it. Removing is a flag
  // on the server, so it holds across refreshes and browsers, and the Alert
  // Hub still lists the alert (the log is the audit trail).
  const feed = alerts.filter((a) => !a.dismissed && !hiding.has(a.id));
  const removedCount = alerts.filter((a) => a.dismissed).length;

  const undoRemove = async (id) => {
    unhide(id);
    try {
      await restoreAlert(id);
      await refreshAlerts();
    } catch (e) {
      toast.error(e.message || 'Could not put the alert back');
    }
  };

  const removeFromFeed = async (a) => {
    setHiding((s) => new Set(s).add(a.id));
    try {
      await dismissAlert(a.id);
      await refreshAlerts();
      toast((t) => (
        <span className="flex items-center gap-3">
          Removed from the feed
          <button type="button" className="text-neon-cyan font-semibold hover:underline"
            onClick={() => { toast.dismiss(t.id); undoRemove(a.id); }}>
            Undo
          </button>
        </span>
      ), { duration: 6000 });
    } catch (e) {
      unhide(a.id);
      toast.error(e.message || 'Could not remove the alert');
    }
  };

  const restoreAll = async () => {
    try {
      const { restored } = await restoreDismissedAlerts();
      setHiding(new Set());
      await refreshAlerts();
      toast.success(`${restored} alert${restored === 1 ? '' : 's'} back in the feed`);
    } catch (e) {
      toast.error(e.message || 'Could not restore the removed alerts');
    }
  };

  const load = useCallback(async () => {
    try {
      const [s, a] = await Promise.all([getDashboardSummary(), getHighRiskAreas()]);
      setSummary(s);
      setAreas(a);
      setError(null);
    } catch (e) {
      // The dashboard used to swallow this into console.error and render zeros,
      // which is indistinguishable from "everything is calm".
      setError(e.message || 'Could not reach the backend');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => { load(); }, [load]);

  useEffect(() => {
    getSettings()
      .then((s) => setRefreshMs(Math.max(15, s.refresh_interval_s ?? 60) * 1000))
      .catch(() => {});
  }, []);

  // Actually poll. This is billed as a real-time command centre but fetched
  // exactly once on mount.
  useEffect(() => {
    const t = setInterval(() => { load(); refreshAlerts(); }, refreshMs);
    return () => clearInterval(t);
  }, [load, refreshAlerts, refreshMs]);

  // Live-risk distribution of the recorded sites across the 5 bands, computed
  // from the points actually returned — replaces a hardcoded "24h risk trend"
  // series that was never fetched from anywhere.
  // Over every scanned point when the backend sends that split; the map's
  // three-per-district points otherwise.
  const bandCounts = RISK_BANDS.map((b) => ({
    name: b.label,
    hex: b.hex,
    count: summary?.point_bands ? (summary.point_bands[b.key] || 0) : areas.filter((a) => {
      const p = a.probability;
      if (p == null) return false;
      const s = p <= 1 ? p * 100 : p;
      const idx = RISK_BANDS.findIndex((x) => s <= x.max);
      return RISK_BANDS[idx === -1 ? RISK_BANDS.length - 1 : idx].key === b.key;
    }).length,
  }));
  const scored = bandCounts.reduce((n, b) => n + b.count, 0);

  if (loading) {
    return (
      <div className="flex items-center justify-center h-[60vh]">
        <div className="flex flex-col items-center gap-4">
          <div className="w-12 h-12 rounded-full border-2 border-neon-cyan/30 border-t-neon-cyan animate-spin" />
          <p className="text-sm text-gray-500 font-mono tracking-widest uppercase">Initializing Command Center</p>
        </div>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {/* Header */}
      <motion.div
        initial={{ opacity: 0, y: -10 }}
        animate={{ opacity: 1, y: 0 }}
        className="flex flex-col md:flex-row md:items-end justify-between gap-4"
      >
        <div>
          <div className="flex items-center gap-2 mb-1">
            <FaShieldAlt className="text-neon-cyan" />
            <span className="section-title">Command Center</span>
          </div>
          <h1 className="font-display text-2xl md:text-3xl font-bold tracking-wide text-white">
            Landslide Early Warning System
          </h1>
          <p className="text-sm text-gray-500 mt-1">
            North Eastern Region · Real-time ensemble inference · CNN · RNN · RF · PINN
          </p>
        </div>
        <div className="flex items-center gap-3 text-xs font-mono text-gray-500">
          <button onClick={() => { load(); refreshAlerts(); }}
            className="flex items-center gap-1.5 hover:text-neon-cyan transition-colors"
            title="Refresh now">
            <FaSyncAlt /> refresh
          </button>
          <span className="flex items-center gap-1.5">
            <FaSatellite className="text-neon-cyan/70" />
            Last sync: {summary?.last_updated ? new Date(summary.last_updated).toLocaleTimeString() : '—'}
          </span>
        </div>
      </motion.div>

      {error && (
        <div className="glass-panel px-4 py-3 border border-neon-red/40 bg-neon-red/5 flex items-center gap-2">
          <FaExclamationTriangle className="text-neon-red shrink-0" />
          <span className="text-sm text-gray-200">{error}</span>
        </div>
      )}

      {/* KPI Row */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        <motion.div custom={0} variants={fadeUp} initial="hidden" animate="show">
          <StatCard
            title="Points Scanned Live"
            value={summary?.monitored_points?.toLocaleString() ?? '—'}
            subtitle={summary?.districts_in_alert
              ? `${summary.districts_in_alert} district${summary.districts_in_alert === 1 ? '' : 's'} in alert mode`
              : 'Every district, every 2 h · none in alert'}
            icon={FaExclamationTriangle}
            accent="red"
          />
        </motion.div>
        <motion.div custom={1} variants={fadeUp} initial="hidden" animate="show">
          <StatCard
            title="Active Alerts"
            value={alerts.filter((a) => a.status === 'active').length}
            subtitle={`${alerts.length} in the log`}
            icon={FaBell}
            accent="amber"
          />
        </motion.div>
        <motion.div custom={2} variants={fadeUp} initial="hidden" animate="show">
          <StatCard
            title="Historical Events"
            value={summary?.total_historical_events ?? '—'}
            subtitle="Field-validated slides in region"
            icon={FaHistory}
            accent="cyan"
          />
        </motion.div>
        <motion.div custom={3} variants={fadeUp} initial="hidden" animate="show">
          {/* Real held-out accuracy from metrics.json, or an honest "unknown".
              This tile used to read 94.2% from a constant in the backend. */}
          <StatCard
            title="Model Accuracy"
            value={summary?.model_accuracy != null
              ? `${fmt(summary.model_accuracy, 1)}%`
              : (summary?.model_loaded ? 'Not measured' : 'Train needed')}
            subtitle={summary?.model_accuracy != null
              ? `held-out test set · AUC ${fmt(summary.model_auc, 3)}`
              : (summary?.model_loaded ? 'Run training to record metrics' : 'No model.pkg yet')}
            icon={FaBrain}
            accent="green"
          />
        </motion.div>
      </div>

      {/* Main grid: Map + Side panels */}
      <div className="grid grid-cols-1 xl:grid-cols-3 gap-6">
        {/* Map */}
        <motion.div
          custom={4}
          variants={fadeUp}
          initial="hidden"
          animate="show"
          className="xl:col-span-2 glass-panel overflow-hidden"
        >
          <div className="px-5 py-4 border-b border-white/5 flex items-center justify-between">
            <div className="flex items-center gap-2">
              <FaMapMarkedAlt className="text-neon-cyan" />
              <h2 className="font-display text-sm uppercase tracking-widest text-white">Live Risk Map</h2>
            </div>
            <span className="text-[10px] font-mono text-gray-500 uppercase">NER Coverage</span>
          </div>
          <div className="h-[420px]">
            <RiskMap areas={areas} height="100%" />
          </div>
        </motion.div>

        {/* Right column */}
        <div className="space-y-6">
          {/* Model status.
              This slot used to hold a RiskGauge hardcoded to probability={0.72}
              labelled "Aggregated ensemble probability across monitored
              corridors" — a number with no source at all. There is no
              region-wide aggregate score to show without scoring every district,
              so the panel reports what the ensemble actually is instead. */}
          <motion.div
            custom={5}
            variants={fadeUp}
            initial="hidden"
            animate="show"
            className="glass-panel p-5"
          >
            <p className="section-title mb-3">Ensemble Status</p>
            <div className="space-y-2 text-xs">
              <div className="flex justify-between">
                <span className="text-gray-500">Model package</span>
                <span className={summary?.model_loaded ? 'text-neon-green' : 'text-neon-red'}>
                  {summary?.model_loaded ? 'loaded' : 'missing'}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-gray-500">Test F1</span>
                <span className="font-mono text-gray-300">{fmt(summary?.model_f1, 3)}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-gray-500">Test AUC</span>
                <span className="font-mono text-gray-300">{fmt(summary?.model_auc, 3)}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-gray-500">Trained</span>
                <span className="font-mono text-gray-300">
                  {summary?.model_trained_at
                    ? new Date(summary.model_trained_at).toLocaleDateString()
                    : '—'}
                </span>
              </div>
            </div>
            <p className="text-[11px] text-gray-600 mt-3 leading-snug">
              Every lat/long of every district is rescored live every 2 h — the Globe shows
              each district&apos;s riskiest, moderate and safest point and alert mode.
              Use Predict for any single point.
            </p>
          </motion.div>

          {/* Live alerts feed */}
          <motion.div
            custom={6}
            variants={fadeUp}
            initial="hidden"
            animate="show"
            className="glass-panel overflow-hidden"
          >
            <div className="px-5 py-3 border-b border-white/5 flex items-center justify-between">
              <h3 className="font-display text-xs uppercase tracking-widest text-white">Live Alert Feed</h3>
              <div className="flex items-center gap-3">
                {removedCount > 0 && (
                  <button type="button" onClick={restoreAll}
                    className="text-[10px] font-mono text-gray-500 hover:text-neon-cyan flex items-center gap-1 transition-colors"
                    title="Put the alerts you removed back in this feed">
                    <FaUndo className="text-[9px]" /> {removedCount} removed · restore
                  </button>
                )}
                <span className="text-[10px] text-neon-red font-mono">{feed.filter(a => a.status === 'active').length} ACTIVE</span>
              </div>
            </div>
            <div className="max-h-[260px] overflow-y-auto divide-y divide-white/5">
              {feed.length === 0 && (
                <p className="px-4 py-6 text-xs text-gray-600 text-center">
                  {alerts.length === 0
                    ? 'No alerts logged.'
                    : 'You removed every alert from the feed. They are still listed in the Alert Hub.'}
                </p>
              )}
              {feed.slice(0, 50).map((a) => {
                const loc = hasCoords(a);
                return (
                <div key={a.id}
                  className={`group px-4 py-3 hover:bg-white/[0.03] transition-colors ${loc ? 'cursor-pointer' : ''}`}
                  onClick={() => openOnMap(a)}
                  onKeyDown={(e) => {
                    if (loc && e.target === e.currentTarget && (e.key === 'Enter' || e.key === ' ')) {
                      e.preventDefault();
                      openOnMap(a);
                    }
                  }}
                  role={loc ? 'link' : undefined}
                  tabIndex={loc ? 0 : undefined}
                  title={loc ? 'Open this spot on the risk map' : undefined}>
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <div className="flex items-center gap-2 mb-0.5">
                        <RiskBadge level={a.level} size="sm" pulse={a.status === 'active'} />
                        {/* Derived from the stored ISO timestamp. The backend
                            used to persist the literal text 'just now'. */}
                        <span className="text-[10px] text-gray-600 font-mono">
                          {timeAgo(a.timestamp) || '—'}
                        </span>
                      </div>
                      <p className="text-sm text-gray-200 font-medium leading-snug">{a.title}</p>
                      <p className="text-xs text-gray-500 mt-0.5">{a.location}</p>
                      {loc && (
                        <p className="text-[10px] font-mono text-neon-cyan/70 group-hover:text-neon-cyan mt-1 flex items-center gap-1">
                          <FaMapMarkerAlt className="shrink-0" />
                          {fmt(a.latitude, 4)}, {fmt(a.longitude, 4)} · view on map
                        </p>
                      )}
                    </div>
                    <button type="button" onClick={(e) => { e.stopPropagation(); removeFromFeed(a); }}
                      title="Remove from this feed (it stays in the Alert Hub log)"
                      aria-label={`Remove "${a.title}" from the feed`}
                      className="shrink-0 -mr-1 p-1.5 rounded-md text-gray-600 hover:text-neon-red hover:bg-white/5
                                 opacity-60 group-hover:opacity-100 focus:opacity-100 transition-all">
                      <FaTimes className="text-xs" />
                    </button>
                  </div>
                </div>
                );
              })}
            </div>
            <p className="px-4 py-2 border-t border-white/5 text-[10px] text-gray-600 leading-snug">
              Every live scan lists a district here as soon as one of its points reaches HIGH (calls and SMS
              only at SEVERE+). Click an alert to open that spot on the map.
            </p>
          </motion.div>
        </div>
      </div>

      {/* Bottom: Trend chart + High risk list */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
        <motion.div
          custom={7}
          variants={fadeUp}
          initial="hidden"
          animate="show"
          className="glass-panel p-5"
        >
          {/* Distribution of the susceptibility scores actually returned by the
              API. The previous chart in this slot was a hardcoded 7-point
              "24h Risk Trend" array that no request ever touched. A genuine
              trend needs a time series the backend does not yet store. */}
          <div className="flex items-center justify-between mb-4">
            <h3 className="font-display text-xs uppercase tracking-widest text-white">
              Live Risk across Every District Point
            </h3>
            <span className="text-[10px] font-mono text-gray-500">{scored.toLocaleString()} points scored</span>
          </div>
          <div className="h-52">
            {scored === 0 ? (
              <div className="h-full flex items-center justify-center text-xs text-gray-600 text-center px-6">
                No live scores yet — sites are rescored against current weather at
                server start and on a timer.
              </div>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={bandCounts}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" />
                  <XAxis dataKey="name" tick={{ fill: '#6b7280', fontSize: 11 }} axisLine={false} tickLine={false} />
                  <YAxis allowDecimals={false} tick={{ fill: '#6b7280', fontSize: 11 }} axisLine={false} tickLine={false} />
                  <Tooltip
                    cursor={{ fill: 'rgba(255,255,255,0.03)' }}
                    contentStyle={{
                      background: 'rgba(15,21,37,0.95)',
                      border: '1px solid rgba(0,240,255,0.2)',
                      borderRadius: 12,
                      fontSize: 12,
                    }}
                  />
                  <Bar dataKey="count" radius={[4, 4, 0, 0]}>
                    {bandCounts.map((b) => <Cell key={b.name} fill={b.hex} />)}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            )}
          </div>
        </motion.div>

        <motion.div
          custom={8}
          variants={fadeUp}
          initial="hidden"
          animate="show"
          className="glass-panel overflow-hidden"
        >
          <div className="px-5 py-3 border-b border-white/5 flex items-center justify-between">
            <h3 className="font-display text-xs uppercase tracking-widest text-white">
              Riskiest Live District Points
            </h3>
            <FaCloudRain className="text-neon-cyan/60 text-sm" />
          </div>
          <div className="divide-y divide-white/5 max-h-[280px] overflow-y-auto">
            {areas.length === 0 && (
              <p className="px-5 py-6 text-xs text-gray-600 text-center">No sites returned.</p>
            )}
            {[...areas]
              .filter((a) => a.kind === 'riskiest' || !a.kind)
              .sort((a, b) => (b.probability ?? -1) - (a.probability ?? -1))
              .slice(0, 6)
              .map((a) => (
                <div key={a.id} className="px-5 py-3 flex items-center justify-between hover:bg-white/[0.02]">
                  <div className="min-w-0">
                    <p className="text-sm font-medium text-gray-200 truncate">{a.name}</p>
                    {/* fmt() instead of a.lat.toFixed(2): the API can return a
                        site without coordinates, and the bare call threw a
                        TypeError that took the whole dashboard down. */}
                    <p className="text-[11px] text-gray-500 font-mono mt-0.5">
                      {a.state || `${fmt(a.lat, 2)}°N · ${fmt(a.lon, 2)}°E`}
                      {a.slope_deg != null && ` · ${fmt(a.slope_deg, 0)}° slope`}
                      {a.rainfall_24h != null && ` · 24h rain ${fmt(a.rainfall_24h, 1)} mm`}
                    </p>
                  </div>
                  <div className="text-right shrink-0 ml-3">
                    {a.risk ? <RiskBadge level={a.risk} size="sm" /> : null}
                    <p className="text-xs font-mono text-neon-cyan mt-1">
                      {a.probability != null ? `${fmt(a.probability * 100, 0)}%` : '—'}
                    </p>
                  </div>
                </div>
              ))}
          </div>
        </motion.div>
      </div>
    </div>
  );
};

export default Dashboard;
