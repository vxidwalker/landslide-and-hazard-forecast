import React, { useEffect, useMemo, useState } from 'react';
import {
  ComposedChart, Bar, Line, Area, Cell, ErrorBar, XAxis, YAxis, Tooltip, ResponsiveContainer,
  CartesianGrid, ReferenceLine,
} from 'recharts';
import { FaCloudRain, FaChartLine, FaCalendarAlt, FaSatellite, FaHistory, FaSpinner } from 'react-icons/fa';
import { TOOLTIP_STYLE } from './RiskCharts';
import { getRegionalPoint } from '../services/api';

/*
 * Regional time series + seasonal forecast for the region holding (lat, lon):
 *   dataset 'global' -> the 2-degree catalogue region, 'ner' -> the NE-India state.
 * Live: NASA POWER (to ~3 days ago) -> Open-Meteo -> OpenWeather 5-day -> normals.
 */

const TICK = { fill: '#6b7280', fontSize: 10 };
const SOURCE_COLORS = {
  'NASA POWER': '#38bdf8',
  'Open-Meteo recent': '#818cf8',
  'OpenWeather forecast': '#f97316',
  'Open-Meteo forecast': '#fbbf24',
  normal: '#475569',
};
const MODEL_NAMES = {
  glm_weather: 'Poisson GLM + live weather',
  glm_seasonal: 'Poisson GLM (seasonal)',
  gbm_weather: 'Gradient boosting + weather',
  gbm_seasonal: 'Gradient boosting (seasonal)',
  seasonal_index: 'Seasonal index',
  climatology: 'Monthly climatology',
  flat: 'Flat average',
};

export const fmtCount = (v) => {
  if (v == null || !Number.isFinite(v)) return '—';
  if (v >= 10) return v.toFixed(0);
  if (v >= 1) return v.toFixed(1);
  return v.toFixed(2);
};

// Below this many expected reports a month, a weather multiplier is real but
// immaterial (e.g. late rain in NE India's dry season): say "quiet season".
const QUIET_EXPECTED = 0.05;

export const ratioChip = (r, expected = null) => {
  if (r == null) return { text: '—', cls: 'text-gray-400 border-white/10' };
  if (expected != null && expected < QUIET_EXPECTED) {
    return { text: `quiet season · ×${r.toFixed(1)}`, short: 'quiet', cls: 'text-gray-400 border-white/15 bg-white/5' };
  }
  if (r >= 1.5) return { text: `×${r.toFixed(1)} vs normal weather`, cls: 'text-neon-red border-neon-red/50 bg-neon-red/10' };
  if (r <= 0.67) return { text: `×${r.toFixed(2)} vs normal weather`, cls: 'text-sky-300 border-sky-400/50 bg-sky-400/10' };
  return { text: `×${r.toFixed(2)} · near normal`, cls: 'text-gray-300 border-white/20 bg-white/5' };
};

const Stat = ({ label, value, normal, unit }) => (
  <div className="p-2 rounded bg-black/40 border border-white/5">
    <span className="block text-[9px] text-gray-500 uppercase">{label}</span>
    <span className="font-mono font-bold text-white text-xs">{value}{unit}</span>
    {normal != null && <span className="block text-[9px] text-gray-500 font-mono">normal {normal}{unit}</span>}
  </div>
);

const RegionalForecastPanel = ({ lat, lon, dataset = 'global' }) => {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    if (!Number.isFinite(lat) || !Number.isFinite(lon)) return undefined;
    const ctl = new AbortController();
    const t = setTimeout(() => {
      setLoading(true);
      setError(null);
      getRegionalPoint(lat, lon, dataset, { signal: ctl.signal })
        .then((d) => !ctl.signal.aborted && setData(d))
        .catch((e) => !ctl.signal.aborted && setError(e.message))
        .finally(() => !ctl.signal.aborted && setLoading(false));
    }, 400);
    return () => { clearTimeout(t); ctl.abort(); };
  }, [lat, lon, dataset, attempt]);

  const daily = useMemo(() => (data?.live?.daily || []).map((d) => ({ ...d, day: d.date.slice(5) })), [data]);
  const today = data?.live?.as_of?.slice(5);
  const outlook = useMemo(() => (data?.outlook?.months || []).map((m) => ({
    ...m, short: m.label.slice(0, 3), err: [Math.max(0, m.expected - m.lo80), Math.max(0, m.hi80 - m.expected)],
  })), [data]);
  const history = useMemo(() => {
    if (!data?.history) return [];
    const bt = data.backtest;
    const idx = Object.fromEntries((bt?.months || []).map((m, i) => [m, i]));
    return data.history.months.map((m, i) => {
      const j = idx[m];
      return {
        month: m,
        reported: data.history.events[i],
        rain: data.history.precip[i],
        predicted: j != null ? bt.expected[j] : null,
        band: j != null ? [bt.lo80[j], bt.hi80[j]] : null,
      };
    });
  }, [data]);

  if (loading && !data) {
    return (
      <div className="py-6 flex items-center justify-center gap-2 text-xs text-gray-500 font-mono">
        <FaSpinner className="animate-spin text-neon-cyan" /> Reading NASA POWER · Open-Meteo · OpenWeather…
      </div>
    );
  }
  if (error) {
    // A cold region fetches NASA POWER tiles, Open-Meteo and OpenWeather; a slow
    // upstream can time out once and then answer from cache.
    return (
      <div className="flex items-center justify-between gap-2 text-xs">
        <span className="text-neon-red">Regional forecast: {error}</span>
        <button onClick={() => setAttempt((n) => n + 1)}
          className="shrink-0 px-2 py-0.5 rounded border border-neon-cyan/50 text-neon-cyan text-[10px] hover:bg-neon-cyan/10">
          Retry
        </button>
      </div>
    );
  }
  if (!data) return null;
  if (!data.available) {
    return <p className="text-[11px] text-gray-500">No regional series here: {data.reason}.</p>;
  }

  const { region, live, outlook: ol, backtest, model } = data;
  const chip = ratioChip(ol.now.ratio_vs_normal, ol.now.expected);
  const btPred = backtest.expected.reduce((a, b) => a + b, 0);
  const btObs = history.filter((h) => h.predicted != null).reduce((a, h) => a + h.reported, 0);
  const srcCounts = live.sources_by_month?.this_month || {};
  const ow = live.openweather_current;

  return (
    <div className={`space-y-3 ${loading ? 'opacity-60' : ''}`}>
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <div className="text-xs text-white font-semibold truncate">
            {dataset === 'ner' ? region.name : `Region ${region.name.replace(/ deg/g, '°')}`}
          </div>
          <div className="text-[10px] text-gray-500">
            {region.events_2010_2017} reported landslides 2010–17 ({region.fatal_events} fatal)
            {region.country ? ` · mostly ${region.country}` : ''} · weather from {region.power_cells} NASA POWER cells
          </div>
        </div>
        <span className="shrink-0 px-1.5 py-0.5 rounded border border-white/10 text-[9px] text-gray-400 font-mono">
          {MODEL_NAMES[model.name] || model.name}
        </span>
      </div>

      {/* this month, live */}
      <div className="p-3 rounded-xl bg-white/[0.03] border border-white/10 space-y-2">
        <div className="flex items-center justify-between gap-2">
          <span className="section-title flex items-center gap-1.5"><FaSatellite className="text-neon-cyan" /> {ol.now.label} · live</span>
          <span className={`px-2 py-0.5 rounded-md border text-[10px] font-semibold ${chip.cls}`}>{chip.text}</span>
        </div>
        <div className="flex items-end gap-2">
          <span className="font-display text-3xl font-bold text-white">{fmtCount(ol.now.expected)}</span>
          <span className="text-[11px] text-gray-400 pb-1">
            expected reports this month (80%: {ol.now.lo80}–{ol.now.hi80}) · {fmtCount(ol.now.expected_normal_weather)} at normal weather
          </span>
        </div>
        <div className="grid grid-cols-3 gap-2 text-center">
          <Stat label="Rain this month" value={live.rain_this_month_mm_day} normal={live.rain_normal_this_month_mm_day} unit=" mm/d" />
          <Stat label="Rain last month" value={live.rain_last_month_mm_day} normal={live.rain_normal_last_month_mm_day} unit=" mm/d" />
          <Stat label="Root-zone soil" value={live.soil_wetness ?? '—'} normal={live.soil_wetness_normal} unit="" />
        </div>
        <div className="flex flex-wrap gap-1">
          {Object.entries(srcCounts).map(([s, n]) => (
            <span key={s} className="px-1.5 py-0.5 rounded text-[9px] font-mono border border-white/10 text-gray-300">
              <span className="inline-block w-1.5 h-1.5 rounded-full mr-1 align-middle" style={{ background: SOURCE_COLORS[s] }} />
              {s} {n} d
            </span>
          ))}
        </div>
        <p className="text-[10px] text-gray-500 leading-snug">
          NASA POWER observed through {live.power_latest_day || '—'}
          {ow && <> · OpenWeather now: {ow.condition || '—'}, {ow.temperature_c != null ? `${Math.round(ow.temperature_c)}°C` : ''}
            {ow.rain_1h_mm ? `, ${ow.rain_1h_mm} mm/h` : ''}</>}
          {live.fetch_failures?.length > 0 && <span className="text-neon-amber"> · some inputs failed: {live.fetch_failures.join('; ')}</span>}
        </p>
        {live.clamped?.length > 0 && (
          <p className="text-[10px] text-neon-amber leading-snug">
            Beyond the 2010–17 training range, so capped: {live.clamped.map((c) => c.label).join(', ')}. The model
            does not extrapolate past weather it has seen; the true effect may be larger.
          </p>
        )}
      </div>

      {/* daily rain: observed -> forecast */}
      <div className="space-y-1">
        <span className="text-[10px] text-gray-400 flex items-center gap-1"><FaCloudRain /> Daily rain, mm (observed → forecast) vs normal</span>
        <div style={{ height: 110 }}>
          <ResponsiveContainer width="100%" height="100%">
            <ComposedChart data={daily} margin={{ top: 4, right: 4, left: -26, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" />
              <XAxis dataKey="day" tick={TICK} axisLine={false} interval={9} />
              <YAxis tick={TICK} axisLine={false} />
              <Tooltip contentStyle={TOOLTIP_STYLE} formatter={(v, n, p) => [`${v} mm`, n === 'precip' ? p.payload.source : 'normal']} />
              <Bar dataKey="precip" name="precip">
                {daily.map((d) => <Cell key={d.date} fill={SOURCE_COLORS[d.source] || '#64748b'} />)}
              </Bar>
              <Line dataKey="normal" stroke="#94a3b8" strokeDasharray="4 3" dot={false} strokeWidth={1} />
              {today && <ReferenceLine x={today} stroke="#00f0ff" strokeDasharray="2 2" />}
            </ComposedChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* seasonal forecast */}
      <div className="space-y-1">
        <span className="text-[10px] text-gray-400 flex items-center gap-1">
          <FaCalendarAlt /> Seasonal forecast: expected reports per month (80% band) · dashed = normal weather
        </span>
        <div style={{ height: 140 }}>
          <ResponsiveContainer width="100%" height="100%">
            <ComposedChart data={outlook} margin={{ top: 6, right: 4, left: -26, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" />
              <XAxis dataKey="short" tick={TICK} axisLine={false} interval={0} />
              <YAxis tick={TICK} axisLine={false} />
              <Tooltip contentStyle={TOOLTIP_STYLE}
                formatter={(v, n, p) => (n === 'expected'
                  ? [`${fmtCount(v)} (80%: ${p.payload.lo80}–${p.payload.hi80}) · ${p.payload.weather} weather`, p.payload.label]
                  : [fmtCount(v), 'at normal weather'])} />
              <Bar dataKey="expected" name="expected">
                {outlook.map((m) => (
                  <Cell key={m.month} fill={m.weather === 'live' ? '#00f0ff' : m.hazard_window ? '#f59e0b' : 'rgba(56,189,248,0.5)'} />
                ))}
                <ErrorBar dataKey="err" width={3} stroke="#cbd5e1" strokeWidth={1} direction="y" />
              </Bar>
              <Line dataKey="expected_normal_weather" stroke="#e2e8f0" strokeDasharray="4 3" dot={false} strokeWidth={1} />
            </ComposedChart>
          </ResponsiveContainer>
        </div>
        <p className="text-[10px] text-gray-400">
          <span className="text-neon-amber font-semibold">Hazard window:</span>{' '}
          {ol.hazard_window.length ? `${ol.hazard_window.join(', ')} — ${Math.round(ol.hazard_window_share * 100)}% of a normal year's reports` : 'no month stands out'}
          . Cyan = this month (live weather); next month blends the forecast; later months assume normal weather.
        </p>
      </div>

      {/* history + backtest */}
      <div className="space-y-1">
        <span className="text-[10px] text-gray-400 flex items-center gap-1">
          <FaHistory /> 2010–2017: reported per month · rain (mm/day) · 2016–17 backtest
        </span>
        <div style={{ height: 140 }}>
          <ResponsiveContainer width="100%" height="100%">
            <ComposedChart data={history} margin={{ top: 6, right: -10, left: -26, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" />
              <XAxis dataKey="month" tick={TICK} axisLine={false} interval={11} tickFormatter={(m) => m.slice(0, 4)} />
              <YAxis yAxisId="n" tick={TICK} axisLine={false} allowDecimals={false} />
              <YAxis yAxisId="r" orientation="right" tick={TICK} axisLine={false} />
              <Tooltip contentStyle={TOOLTIP_STYLE} />
              <Area yAxisId="n" dataKey="band" name="backtest 80% band" stroke="none" fill="#f59e0b" fillOpacity={0.18}
                connectNulls={false} isAnimationActive={false} />
              <Bar yAxisId="n" dataKey="reported" name="reported" fill="#38bdf8" />
              <Line yAxisId="r" dataKey="rain" name="rain mm/day" stroke="#64748b" dot={false} strokeWidth={1} />
              <Line yAxisId="n" dataKey="predicted" name="backtest forecast" stroke="#f59e0b" strokeWidth={1.5}
                dot={false} connectNulls={false} />
            </ComposedChart>
          </ResponsiveContainer>
        </div>
        <p className="text-[10px] text-gray-500 leading-snug">
          <FaChartLine className="inline mr-1" />
          Backtest (fit on 2010–15, forecast with that month's actual weather): {fmtCount(btPred)} predicted vs {btObs} reported
          in 2016-01…2017-09. Model test deviance skill vs climatology across all regions:{' '}
          {model.test?.deviance_skill_vs_climatology != null ? `${model.test.deviance_skill_vs_climatology >= 0 ? '+' : ''}${model.test.deviance_skill_vs_climatology.toFixed(2)}` : '—'}.
          Counts are reported landslides in the catalogue's 2010–17 reporting units.
        </p>
      </div>
    </div>
  );
};

const CARD_ROWS = ['climatology', 'seasonal_index', 'glm_seasonal', 'glm_weather', 'gbm_weather'];
const FEATURE_TEXT = {
  log_level: 'region reporting level', log_season: 'seasonal index', p_anom: 'rain vs normal (this month)',
  p_anom_prev: 'rain vs normal (last month)', w_anom: 'soil wetness vs normal', log_pn: 'normal rain',
  month_sin: 'month', month_cos: 'month', lat: 'latitude', lon: 'longitude',
};

/** Test results of the regional forecaster for one dataset (from /regional/status). */
export const RegionalModelCard = ({ status, dataset }) => {
  const d = status?.datasets?.[dataset];
  if (!d) return null;
  const imp = (d.importance || []).filter((r) => r.deviance_increase > 0).slice(0, 4);
  const maxImp = Math.max(...imp.map((r) => r.deviance_increase), 1e-9);
  return (
    <div className="space-y-2">
      <span className="section-title">
        Regional seasonal forecast · {dataset === 'ner' ? `${d.regions} NE-India states` : `${d.regions} 2° regions`}
      </span>
      <p className="text-[10px] text-gray-400">
        Reported landslides per region-month, {d.events.toLocaleString()} events. Chosen on rolling validation
        ({d.validation_years.join(', ')}): <b className="text-white">{MODEL_NAMES[d.chosen] || d.chosen}</b>. Test
        {' '}{d.test_period.join(' … ')}, scored once:
      </p>
      <table className="w-full text-[10px] font-mono">
        <thead>
          <tr className="text-gray-500 text-[9px] uppercase">
            <th className="text-left font-normal py-1">Model</th>
            <th className="text-right font-normal">Deviance</th>
            <th className="text-right font-normal">Skill</th>
            <th className="text-right font-normal">Timing r</th>
          </tr>
        </thead>
        <tbody>
          {CARD_ROWS.filter((k) => d.test[k]).map((k) => (
            <tr key={k} className={`border-t border-white/5 ${k === d.chosen ? 'text-white' : 'text-gray-400'}`}>
              <td className="py-1 font-sans">{MODEL_NAMES[k] || k}</td>
              <td className="text-right">{d.test[k].mean_poisson_deviance.toFixed(3)}</td>
              <td className="text-right">{d.test[k].deviance_skill_vs_climatology >= 0 ? '+' : ''}{d.test[k].deviance_skill_vs_climatology.toFixed(2)}</td>
              <td className="text-right">{d.test[k].within_region_corr ?? '—'}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="text-[10px] text-gray-500 leading-snug">
        Skill = 1 − deviance / monthly-climatology deviance. Timing r = within-region correlation of forecast and
        reported counts (regions with ≥ 12 test reports). 80% bands covered {Math.round((d.interval_coverage_active ?? d.interval_coverage) * 100)}% of
        active-region months (conservative).
      </p>
      {imp.length > 0 && (
        <div className="space-y-1">
          {imp.map((r) => (
            <div key={r.feature} className="flex items-center gap-2">
              <span className="w-32 text-gray-400 text-[10px] truncate">{FEATURE_TEXT[r.feature] || r.feature}</span>
              <div className="flex-1 h-1.5 rounded-full bg-void-900">
                <div className="h-full rounded-full bg-neon-amber/70" style={{ width: `${(r.deviance_increase / maxImp) * 100}%` }} />
              </div>
            </div>
          ))}
          <p className="text-[9px] text-gray-600">Permutation importance on the test months (deviance increase).</p>
        </div>
      )}
    </div>
  );
};

export default RegionalForecastPanel;
