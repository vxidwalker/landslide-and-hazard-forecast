import React, { useState, useMemo } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import {
  FaChevronDown, FaChevronRight, FaMapMarkerAlt, FaSearch,
  FaCrosshairs, FaSpinner, FaLayerGroup, FaBell,
} from 'react-icons/fa';
import { bandForScore, bandForLevel, toScore100, fmt, timeAgo } from '../utils/helpers';

const AlertChip = ({ level }) => {
  const b = bandForLevel(level);
  return (
    <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-[9px] font-bold uppercase animate-pulse"
      style={{ color: b.hex, backgroundColor: `rgba(${b.rgb},0.18)`, border: `1px solid rgba(${b.rgb},0.5)` }}>
      <FaBell className="text-[7px]" /> {level}
    </span>
  );
};

/**
 * State -> district drill-down. Picking a state reveals its districts; picking a
 * district asks the parent to fly the globe to it. Each district shows its live
 * peak score (the riskiest of its lattice sites) on the shared 5-band scale,
 * and an alert chip while it is in alert mode.
 */
const RegionExplorer = ({
  states = [],
  scores = {},           // { "State::District": live peak score }
  alerts = {},           // { "State::District": alert level } — districts in alert
  live = {},             // { "State::District": live summary }
  selectedState = null,
  selectedDistrict = null,
  onSelectState,
  onSelectDistrict,
  onScanState = null,
  scanning = false,
}) => {
  const [query, setQuery] = useState('');

  const activeState = useMemo(
    () => states.find((s) => s.name === selectedState) || null,
    [states, selectedState]
  );

  const districts = useMemo(() => {
    if (!activeState) return [];
    const q = query.trim().toLowerCase();
    const list = activeState.districts || [];
    return q
      ? list.filter(
          (d) =>
            d.name.toLowerCase().includes(q) ||
            (d.hq || '').toLowerCase().includes(q)
        )
      : list;
  }, [activeState, query]);

  const k = (d) => `${d.state}::${d.name}`;
  const scoreFor = (d) => scores[k(d)];
  const stateStats = (s) => {
    const ds = s.districts || [];
    const peaks = ds.map((d) => scores[k(d)]).filter((v) => v != null);
    return {
      alerting: ds.filter((d) => alerts[k(d)]).length,
      max: peaks.length ? Math.max(...peaks) : null,
    };
  };
  const selLive = selectedDistrict ? live[k(selectedDistrict)] : null;

  return (
    <div className="flex flex-col h-full min-h-0">
      {/* ---- state selector ---- */}
      <div className="px-4 py-3 border-b border-white/5">
        <div className="flex items-center gap-2 mb-2">
          <FaLayerGroup className="text-neon-cyan text-xs" />
          <span className="font-display text-[11px] uppercase tracking-widest text-white">
            Coverage · North Eastern Region
          </span>
        </div>
        <div className="relative">
          <select
            value={selectedState || ''}
            onChange={(e) => onSelectState(e.target.value || null)}
            className="w-full appearance-none bg-void-800/80 border border-white/10 rounded-xl
                       px-3 py-2.5 pr-9 text-sm text-gray-200 focus:outline-none
                       focus:border-neon-cyan/50 focus:ring-1 focus:ring-neon-cyan/25 transition-all"
          >
            <option value="">All states — {states.length} covered</option>
            {states.map((s) => (
              <option key={s.name} value={s.name}>
                {s.name} ({s.district_count})
              </option>
            ))}
          </select>
          <FaChevronDown className="absolute right-3 top-1/2 -translate-y-1/2 text-gray-500 text-xs pointer-events-none" />
        </div>

        {activeState && (
          <div className="flex items-center gap-2 mt-2">
            <div className="relative flex-1">
              <FaSearch className="absolute left-2.5 top-1/2 -translate-y-1/2 text-gray-600 text-[10px]" />
              <input
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Filter districts…"
                className="w-full pl-7 pr-2 py-1.5 bg-black/40 border border-white/5 rounded-lg
                           text-xs text-gray-300 placeholder-gray-600 focus:outline-none
                           focus:border-neon-cyan/30"
              />
            </div>
            {onScanState && (
              <button
                onClick={() => onScanState(activeState)}
                disabled={scanning}
                title="Rescan every point of this state's districts now (alert mode included)"
                className="px-2.5 py-1.5 rounded-lg bg-neon-cyan/10 border border-neon-cyan/40
                           text-neon-cyan text-[10px] font-semibold flex items-center gap-1.5
                           hover:bg-neon-cyan/20 disabled:opacity-50 transition-all whitespace-nowrap"
              >
                {scanning ? <FaSpinner className="animate-spin" /> : <FaCrosshairs />}
                Scan live
              </button>
            )}
          </div>
        )}
      </div>

      {/* ---- list ---- */}
      <div className="flex-1 overflow-y-auto min-h-0">
        <AnimatePresence mode="wait">
          {!activeState ? (
            <motion.div key="states" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
              {states.map((s) => {
                const st = stateStats(s);
                const band = st.max != null ? bandForScore(st.max) : null;
                return (
                  <button
                    key={s.name}
                    onClick={() => onSelectState(s.name)}
                    className="w-full flex items-center justify-between px-4 py-3 border-b border-white/5
                               hover:bg-white/[0.04] transition-colors text-left group"
                  >
                    <div className="min-w-0">
                      <div className="text-sm text-gray-200 group-hover:text-white flex items-center gap-2">
                        {s.name}
                        {st.alerting > 0 && (
                          <span className="px-1.5 rounded bg-neon-red/20 border border-neon-red/50 text-neon-red
                                           text-[9px] font-bold animate-pulse">
                            {st.alerting} in alert
                          </span>
                        )}
                      </div>
                      <div className="text-[10px] text-gray-600 font-mono">
                        {s.district_count} districts
                        {band && <> · peak <span style={{ color: band.hex }}>{toScore100(st.max).toFixed(0)}</span></>}
                      </div>
                    </div>
                    <FaChevronRight className="text-gray-600 group-hover:text-neon-cyan text-xs" />
                  </button>
                );
              })}
            </motion.div>
          ) : (
            <motion.div key="districts" initial={{ opacity: 0, x: 12 }} animate={{ opacity: 1, x: 0 }} exit={{ opacity: 0 }}>
              <button
                onClick={() => { onSelectState(null); setQuery(''); }}
                className="w-full px-4 py-2 text-[10px] uppercase tracking-widest text-gray-500
                           hover:text-neon-cyan flex items-center gap-1.5 border-b border-white/5"
              >
                <FaChevronRight className="rotate-180 text-[8px]" /> All states
              </button>

              <table className="w-full text-left">
                <thead className="sticky top-0 bg-void-900/95 backdrop-blur-sm">
                  <tr className="text-[9px] uppercase tracking-wider text-gray-600">
                    <th className="px-4 py-2 font-medium">District / HQ</th>
                    <th className="px-2 py-2 font-medium">Scanned</th>
                    <th className="px-3 py-2 font-medium text-right">Riskiest</th>
                  </tr>
                </thead>
                <tbody>
                  {districts.map((d) => {
                    const sc = scoreFor(d);
                    const band = sc != null ? bandForScore(sc) : null;
                    const lv = live[k(d)];
                    const alertLevel = alerts[k(d)];
                    const isSel = selectedDistrict?.name === d.name && selectedDistrict?.state === d.state;
                    return (
                      <tr
                        key={`${d.state}-${d.name}`}
                        onClick={() => onSelectDistrict(d)}
                        className={`cursor-pointer border-b border-white/5 transition-colors ${
                          isSel ? 'bg-neon-cyan/10' : alertLevel ? 'bg-neon-red/[0.06] hover:bg-neon-red/10' : 'hover:bg-white/[0.04]'
                        }`}
                      >
                        <td className="px-4 py-2.5">
                          <div className="flex items-center gap-1.5">
                            <FaMapMarkerAlt
                              className="text-[9px] shrink-0"
                              style={{ color: band ? band.hex : '#475569' }}
                            />
                            <div className="min-w-0">
                              <div className="text-xs text-gray-200 truncate">{d.name}</div>
                              <div className="text-[9px] text-gray-600 truncate">
                                {alertLevel ? <AlertChip level={alertLevel} /> : d.hq}
                              </div>
                            </div>
                          </div>
                        </td>
                        <td className="px-2 py-2.5">
                          <div className={`text-[10px] font-mono leading-tight ${lv?.stale ? 'text-neon-amber' : 'text-gray-500'}`}
                            title={lv ? `${lv.n_scored} of ${lv.n_points} points scored live${lv.stale ? ' — STALE' : ''}` : ''}>
                            {lv ? `${lv.n_points.toLocaleString()} pts` : '—'}
                            {lv?.stats && <><br />med {fmt(lv.stats.median * 100, 0)}{lv.stale ? ' · stale' : ''}</>}
                          </div>
                        </td>
                        <td className="px-3 py-2.5 text-right">
                          {sc != null ? (
                            <span
                              className="inline-block px-1.5 py-0.5 rounded text-[10px] font-mono font-bold"
                              style={{
                                color: band.hex,
                                backgroundColor: `rgba(${band.rgb},0.15)`,
                                border: `1px solid rgba(${band.rgb},0.4)`,
                              }}
                            >
                              {toScore100(sc).toFixed(0)}
                            </span>
                          ) : (
                            <span className="text-[10px] text-gray-700">—</span>
                          )}
                        </td>
                      </tr>
                    );
                  })}
                  {districts.length === 0 && (
                    <tr>
                      <td colSpan={3} className="px-4 py-6 text-center text-xs text-gray-600">
                        No districts match “{query}”
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </motion.div>
          )}
        </AnimatePresence>
      </div>

      {/* ---- selected district detail ---- */}
      {selectedDistrict && (
        <div className="border-t border-white/10 px-4 py-3 bg-black/40 shrink-0">
          <div className="text-[9px] uppercase tracking-widest text-gray-600 mb-1">Selected region</div>
          <div className="text-sm text-white font-medium">{selectedDistrict.name}</div>
          <div className="text-[10px] text-gray-400 leading-relaxed mt-0.5">{selectedDistrict.address}</div>
          <div className="flex gap-3 mt-1.5 text-[10px] font-mono text-gray-500">
            <span>HQ {selectedDistrict.lat.toFixed(4)}°N</span>
            <span>{selectedDistrict.lon.toFixed(4)}°E</span>
          </div>
          {selLive && (
            <div className="text-[10px] font-mono text-gray-500 mt-1">
              {selLive.n_points.toLocaleString()} points scanned live · {timeAgo(selLive.scored_at) || '—'}
            </div>
          )}
        </div>
      )}
    </div>
  );
};

export default RegionExplorer;
