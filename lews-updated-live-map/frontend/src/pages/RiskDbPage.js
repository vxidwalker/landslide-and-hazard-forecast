import React, { useCallback, useEffect, useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import { motion } from 'framer-motion';
import {
  FaDatabase, FaDownload, FaLayerGroup, FaMapMarkerAlt, FaChartLine, FaSyncAlt, FaListUl,
} from 'react-icons/fa';
import toast from 'react-hot-toast';
import StatCard from '../components/StatCard';
import RiskBadge from '../components/RiskBadge';
import { DistrictHistoryChart, PointHistoryChart, shortTime } from '../components/RiskCharts';
import {
  getRiskDbStatus, getRiskDbScans, getPointHistory, getDistrictHistory, getRegions,
  riskDbScanCsvUrl, riskDbDailyCsvUrl,
} from '../services/api';
import { fmt, formatNumber } from '../utils/helpers';

/*
 * The risk index database (backend/data/processed/risk_index.db): every
 * lattice point's score from every scan (kept for the scan-retention window),
 * a per-point daily peak/low/last (kept longer) and per-district stats per
 * scan.
 */

const Panel = ({ title, icon: Icon, right = null, children, className = '' }) => (
  <div className={`glass-panel p-5 ${className}`}>
    <div className="flex items-center justify-between gap-2 mb-4">
      <div className="flex items-center gap-2">
        {Icon && <Icon className="text-neon-cyan/70" />}
        <h3 className="font-display text-xs uppercase tracking-widest text-white">{title}</h3>
      </div>
      {right}
    </div>
    {children}
  </div>
);

const mb = (bytes) => (bytes == null ? '—' : `${(bytes / 1e6).toFixed(1)} MB`);
const DAY_OPTIONS = [7, 30, 90, 365];

const RiskDbPage = () => {
  const [status, setStatus] = useState(null);
  const [scans, setScans] = useState([]);
  const [layer, setLayer] = useState('district');
  const [regions, setRegions] = useState([]);
  const [state, setState] = useState('Sikkim');
  const [district, setDistrict] = useState('Gangtok');
  const [days, setDays] = useState(30);
  const [districtHist, setDistrictHist] = useState(null);
  const [pt, setPt] = useState({ lat: '27.30', lon: '88.72' });
  const [pointHist, setPointHist] = useState(null);
  const [pointLoading, setPointLoading] = useState(false);
  const [exportDay, setExportDay] = useState('');
  const [exportState, setExportState] = useState('');
  const [error, setError] = useState(null);

  const loadOverview = useCallback(async () => {
    try {
      const [s, sc] = await Promise.all([getRiskDbStatus(), getRiskDbScans({ layer, limit: 100 })]);
      setStatus(s);
      setScans(sc);
      setError(s.available ? null : s.reason);
      if (!exportDay && s.daily?.last_day) setExportDay(s.daily.last_day);
    } catch (e) {
      setError(e.message);
    }
  }, [layer, exportDay]);

  useEffect(() => { loadOverview(); }, [loadOverview]);
  useEffect(() => {
    getRegions().then((r) => setRegions(r.states)).catch(() => setRegions([]));
  }, []);
  useEffect(() => {
    if (!state || !district) return;
    setDistrictHist(null);
    getDistrictHistory(state, district, days)
      .then(setDistrictHist)
      .catch((e) => setDistrictHist({ available: false, reason: e.message }));
  }, [state, district, days]);

  const districtsOfState = useMemo(
    () => (regions.find((s) => s.name === state)?.districts || []).map((d) => d.name),
    [regions, state],
  );

  const lookupPoint = async () => {
    const la = Number(pt.lat);
    const lo = Number(pt.lon);
    if (!Number.isFinite(la) || !Number.isFinite(lo) || pt.lat === '' || pt.lon === '') {
      toast.error('Enter valid coordinates');
      return;
    }
    setPointLoading(true);
    try {
      setPointHist(await getPointHistory(la, lo, { days }));
    } catch (e) {
      setPointHist({ available: false, reason: e.message });
    } finally {
      setPointLoading(false);
    }
  };

  const d = status?.layers?.district || {};
  const g = status?.layers?.grid || {};

  return (
    <div className="space-y-6 max-w-7xl mx-auto">
      <motion.div initial={{ opacity: 0, y: -8 }} animate={{ opacity: 1, y: 0 }}
        className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <div className="flex items-center gap-2 mb-1">
            <FaDatabase className="text-neon-cyan text-lg" />
            <span className="section-title">Risk Index Database</span>
          </div>
          <h1 className="font-display text-2xl font-bold tracking-wide">Every Point, Every Scan</h1>
          <p className="text-sm text-gray-500 mt-1">
            Each live scan writes the risk index of every monitored point; predictions (live and
            replayed) are logged too.
          </p>
        </div>
        <button type="button" onClick={loadOverview}
          className="btn-ghost flex items-center gap-2 text-xs border border-white/10">
          <FaSyncAlt /> Refresh
        </button>
      </motion.div>

      {error && (
        <div className="glass-panel p-4 text-sm text-neon-red border border-neon-red/30">
          Risk database unavailable: {error}
        </div>
      )}

      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard title="Monitored points" value={d.points ?? null} icon={FaMapMarkerAlt} accent="cyan"
          subtitle={`+ ${formatNumber(g.points ?? 0)} inspector-grid cells`} />
        <StatCard title="Stored scans" value={(d.scans ?? 0) + (g.scans ?? 0)} icon={FaLayerGroup} accent="blue"
          subtitle={`${d.scans_with_point_scores ?? 0} district scans with per-point rows`} />
        <StatCard title="Point scores on disk" value={(d.score_rows ?? 0) + (g.score_rows ?? 0)} icon={FaListUl}
          accent="purple" subtitle={`daily rows ${status?.daily?.first_day || '—'} → ${status?.daily?.last_day || '—'}`} />
        <StatCard title="Database size" value={mb(status?.size_bytes)} icon={FaDatabase} accent="amber"
          subtitle={status?.retention
            ? `per-scan rows ${status.retention.scan_days} d · daily ${status.retention.daily_days || '∞'} d`
            : ''} />
      </div>

      {/* Scans */}
      <Panel
        title="Scans"
        icon={FaLayerGroup}
        right={(
          <div className="flex gap-1 p-1 rounded-lg bg-void-900/80 border border-white/5">
            {[['district', 'District lattice'], ['grid', 'Inspector grid']].map(([k, label]) => (
              <button key={k} type="button" onClick={() => setLayer(k)}
                className={`text-[11px] px-2.5 py-1 rounded-md ${layer === k
                  ? 'bg-neon-cyan/15 text-neon-cyan' : 'text-gray-400 hover:text-gray-200'}`}>
                {label}
              </button>
            ))}
          </div>
        )}
      >
        {scans.length === 0 ? (
          <p className="text-xs text-gray-500 py-6 text-center">No scans stored yet — the first live scan adds one.</p>
        ) : (
          <div className="overflow-x-auto max-h-80 overflow-y-auto">
            <table className="w-full text-xs">
              <thead className="text-gray-500 text-[10px] uppercase tracking-wider sticky top-0 bg-void-900/95">
                <tr>
                  <th className="text-left py-2 pr-3">#</th>
                  <th className="text-left py-2 pr-3">Scanned</th>
                  <th className="text-left py-2 pr-3">Scope</th>
                  <th className="text-left py-2 pr-3">Source</th>
                  <th className="text-right py-2 pr-3">Points</th>
                  <th className="text-right py-2 pr-3">Blocks</th>
                  <th className="text-right py-2">Export</th>
                </tr>
              </thead>
              <tbody>
                {scans.map((s) => (
                  <tr key={s.scan_id} className="border-t border-white/5">
                    <td className="py-1.5 pr-3 font-mono text-gray-500">{s.scan_id}</td>
                    <td className="py-1.5 pr-3 font-mono text-gray-300">{shortTime(s.scanned_at)}</td>
                    <td className="py-1.5 pr-3 text-gray-300">{s.state || 'All NER'}</td>
                    <td className="py-1.5 pr-3">
                      <span className={s.source === 'live' ? 'text-neon-green' : 'text-gray-500'}>{s.source}</span>
                    </td>
                    <td className="py-1.5 pr-3 text-right font-mono text-gray-300">
                      {s.points ? formatNumber(s.points) : <span className="text-gray-600">summary only</span>}
                    </td>
                    <td className="py-1.5 pr-3 text-right font-mono text-gray-400">
                      {s.blocks != null ? `${s.blocks}${s.blocks_failed ? ` (${s.blocks_failed} failed)` : ''}` : '—'}
                    </td>
                    <td className="py-1.5 text-right">
                      {s.has_point_scores ? (
                        <a href={riskDbScanCsvUrl(s.scan_id)} className="inline-flex items-center gap-1 text-neon-cyan hover:underline">
                          <FaDownload className="text-[10px]" /> CSV
                        </a>
                      ) : (
                        <span className="text-gray-600" title={s.pruned ? 'per-point rows pruned after the retention window' : 'imported summary — no per-point scores'}>
                          {s.pruned ? 'pruned' : '—'}
                        </span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Panel>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* District trend */}
        <Panel
          title="District Trend"
          icon={FaChartLine}
          right={(
            <select value={days} onChange={(e) => setDays(Number(e.target.value))} className="input-field text-xs py-1 w-auto">
              {DAY_OPTIONS.map((n) => <option key={n} value={n}>last {n} d</option>)}
            </select>
          )}
        >
          <div className="grid grid-cols-2 gap-2 mb-3">
            <select value={state} onChange={(e) => {
              const s = e.target.value;
              setState(s);
              setDistrict(regions.find((x) => x.name === s)?.districts?.[0]?.name || '');
            }} className="input-field text-xs">
              {regions.map((s) => <option key={s.name} value={s.name}>{s.name}</option>)}
            </select>
            <select value={district} onChange={(e) => setDistrict(e.target.value)} className="input-field text-xs">
              {districtsOfState.map((n) => <option key={n} value={n}>{n}</option>)}
            </select>
          </div>
          {!districtHist && <p className="text-xs text-gray-500 py-8 text-center">Loading…</p>}
          {districtHist && !districtHist.available && (
            <p className="text-xs text-gray-500 py-8 text-center">{districtHist.reason}</p>
          )}
          {districtHist?.available && (
            <>
              <DistrictHistoryChart history={districtHist.history} />
              <p className="text-[10px] text-gray-600 mt-2">
                {districtHist.history.length} scans · latest{' '}
                <RiskBadge level={districtHist.history[districtHist.history.length - 1].level} size="sm" />{' '}
                riskiest point {fmt(districtHist.history[districtHist.history.length - 1].max * 100, 1)} / 100
              </p>
            </>
          )}
        </Panel>

        {/* Point lookup */}
        <Panel title="Point Lookup" icon={FaMapMarkerAlt}>
          <div className="grid grid-cols-[1fr_1fr_auto] gap-2 mb-3">
            <input className="input-field font-mono text-xs" value={pt.lat} placeholder="lat"
              onChange={(e) => setPt((p) => ({ ...p, lat: e.target.value }))} />
            <input className="input-field font-mono text-xs" value={pt.lon} placeholder="lon"
              onChange={(e) => setPt((p) => ({ ...p, lon: e.target.value }))} />
            <button type="button" onClick={lookupPoint} disabled={pointLoading} className="btn-primary text-xs px-4">
              {pointLoading ? '…' : 'Look up'}
            </button>
          </div>
          {!pointHist && (
            <p className="text-xs text-gray-500 py-8 text-center">
              Stored scores of the monitored point nearest to any coordinate.
            </p>
          )}
          {pointHist && !pointHist.available && (
            <p className="text-xs text-gray-500 py-8 text-center">{pointHist.reason}</p>
          )}
          {pointHist?.available && (
            <>
              <p className="text-[11px] text-gray-500 mb-2">
                Point #{pointHist.point.point_id} · {pointHist.point.district}, {pointHist.point.state} ·{' '}
                <span className="font-mono">{fmt(pointHist.point.lat, 3)}, {fmt(pointHist.point.lon, 3)}</span> ·{' '}
                {fmt(pointHist.point.distance_km, 2)} km away · slope {fmt(pointHist.point.slope_deg, 0)}°
              </p>
              {pointHist.scans.length > 0
                ? <PointHistoryChart scans={pointHist.scans} />
                : <p className="text-xs text-gray-500">No per-scan rows in the last {pointHist.days} days.</p>}
              {pointHist.daily.length > 0 && (
                <div className="flex flex-wrap gap-1.5 mt-3">
                  {pointHist.daily.slice(-14).map((x) => (
                    <span key={x.day} className="text-[10px] font-mono px-1.5 py-0.5 rounded border border-white/10 text-gray-400"
                      title={`peak ${fmt(x.max * 100, 1)} · low ${fmt(x.min * 100, 1)} · ${x.scans} scans`}>
                      {x.day.slice(5)} <span className="text-gray-200">{fmt(x.max * 100, 0)}</span>
                    </span>
                  ))}
                </div>
              )}
              <Link to="/predict" state={{ lat: pointHist.point.lat, lon: pointHist.point.lon }}
                className="inline-block text-[11px] text-neon-cyan/80 hover:text-neon-cyan mt-3">
                Run a full prediction here →
              </Link>
            </>
          )}
        </Panel>
      </div>

      {/* Daily export */}
      <Panel title="Daily Export" icon={FaDownload}>
        <p className="text-[11px] text-gray-500 mb-3">
          Every point's peak, low and last risk index on one UTC day.
        </p>
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
          <input type="date" value={exportDay} onChange={(e) => setExportDay(e.target.value)}
            min={status?.daily?.first_day || undefined} max={status?.daily?.last_day || undefined}
            className="input-field font-mono text-xs" />
          <select value={exportState} onChange={(e) => setExportState(e.target.value)} className="input-field text-xs">
            <option value="">All states</option>
            {regions.map((s) => <option key={s.name} value={s.name}>{s.name}</option>)}
          </select>
          <a
            href={exportDay ? riskDbDailyCsvUrl(exportDay, { state: exportState || null }) : undefined}
            className={`btn-primary flex items-center justify-center gap-2 text-xs ${exportDay ? '' : 'opacity-40 pointer-events-none'}`}
          >
            <FaDownload /> Download CSV
          </a>
        </div>
        {status?.available && (
          <p className="text-[10px] text-gray-600 mt-4 leading-relaxed break-all">
            File: <span className="font-mono">{status.path}</span> · open it with any SQLite tool; the views{' '}
            <span className="font-mono">{(status.views || []).join(', ')}</span> give real-valued scores with risk levels.
          </p>
        )}
      </Panel>
    </div>
  );
};

export default RiskDbPage;
