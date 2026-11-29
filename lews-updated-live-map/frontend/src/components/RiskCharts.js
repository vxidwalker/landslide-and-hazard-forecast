import React from 'react';
import {
  ComposedChart, LineChart, Bar, Line, Cell, XAxis, YAxis, Tooltip, ResponsiveContainer,
  CartesianGrid, ReferenceLine, Legend,
} from 'recharts';
import { bandForScore } from '../utils/helpers';

export const TOOLTIP_STYLE = {
  background: 'rgba(15,21,37,0.95)',
  border: '1px solid rgba(0,240,255,0.2)',
  borderRadius: 12,
  fontSize: 12,
};
const TICK = { fill: '#6b7280', fontSize: 11 };
const RAIN = '#38bdf8';

/** "11-09 13:42" in local time, for chart axes. */
export const shortTime = (iso) => {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso || '';
  const p = (n) => String(n).padStart(2, '0');
  return `${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}`;
};

/**
 * One row per day: the forecast head's risk (0-100) for its trained leads,
 * and rain — the rain that actually fell after a replayed date, or the
 * Open-Meteo outlook when live. Rain is context only; the model never sees it.
 */
const forecastRows = (fc) => {
  const rows = new Map();
  (fc?.horizon || []).forEach((h) => rows.set(h.date, {
    date: h.date, label: h.day_label, risk: h.score_100, level: h.risk_level,
  }));
  const rain = fc?.mode === 'replay' ? fc.observedAfter : fc?.weatherOutlook;
  (rain || []).forEach((r) => {
    if (!r?.date) return;
    const row = rows.get(r.date) || { date: r.date };
    row.rain = r.precipitation ?? null;
    rows.set(r.date, row);
  });
  return [...rows.values()].sort((a, b) => a.date.localeCompare(b.date));
};

export const ForecastChart = ({ forecast, eventDate = null, height = 220 }) => {
  const rows = forecastRows(forecast);
  if (!rows.length) return null;
  const replay = forecast.mode === 'replay';
  const showEvent = eventDate && rows.some((r) => r.date === eventDate);
  return (
    <div style={{ height }}>
      <ResponsiveContainer width="100%" height="100%">
        <ComposedChart data={rows} margin={{ top: 8, right: 4, left: -18, bottom: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" />
          <XAxis dataKey="date" tick={TICK} axisLine={false} tickFormatter={(d) => d.slice(5)} />
          <YAxis yAxisId="risk" domain={[0, 100]} tick={TICK} axisLine={false} />
          <YAxis yAxisId="rain" orientation="right" tick={TICK} axisLine={false}
            width={34} tickFormatter={(v) => `${v}`} />
          <Tooltip
            contentStyle={TOOLTIP_STYLE}
            labelFormatter={(d) => d}
            formatter={(v, name) => (v == null ? ['—', name]
              : name.startsWith('Risk') ? [`${Number(v).toFixed(1)} / 100`, name]
                : [`${Number(v).toFixed(1)} mm`, name])}
          />
          <Legend wrapperStyle={{ fontSize: 11 }} />
          {/* `fill` only colours the legend swatch; each bar takes its band's colour. */}
          <Bar yAxisId="risk" dataKey="risk" name="Risk (forecast head, band colour)" fill="#94a3b8"
            radius={[4, 4, 0, 0]} maxBarSize={28}>
            {rows.map((r) => (
              <Cell key={r.date} fill={r.risk == null ? 'transparent' : bandForScore(r.risk).hex} fillOpacity={0.85} />
            ))}
          </Bar>
          <Line yAxisId="rain" type="monotone" dataKey="rain" connectNulls
            name={replay ? 'Rain that actually fell (mm)' : 'Forecast rain (mm)'}
            stroke={RAIN} strokeWidth={2} strokeDasharray={replay ? undefined : '4 3'} dot={{ r: 2.5 }} />
          {showEvent && (
            <ReferenceLine yAxisId="risk" x={eventDate} stroke="#ef4444" strokeDasharray="4 2"
              label={{ value: 'recorded landslide', fill: '#ef4444', fontSize: 10, position: 'insideTopRight' }} />
          )}
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  );
};

/** Stored risk index of one point, scan by scan (0-100). */
export const PointHistoryChart = ({ scans = [], height = 180 }) => {
  if (!scans.length) return null;
  const rows = scans.map((s) => ({ t: s.scanned_at, risk: s.score * 100, rain: s.rain_24h }));
  return (
    <div style={{ height }}>
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={rows} margin={{ top: 8, right: 8, left: -18, bottom: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" />
          <XAxis dataKey="t" tick={TICK} axisLine={false} tickFormatter={shortTime} minTickGap={24} />
          <YAxis domain={[0, 100]} tick={TICK} axisLine={false} />
          <Tooltip contentStyle={TOOLTIP_STYLE} labelFormatter={shortTime}
            formatter={(v, name) => (name === 'Risk'
              ? [`${Number(v).toFixed(1)} / 100 (${bandForScore(v).key})`, name]
              : [v == null ? '—' : `${v} mm`, name])} />
          <ReferenceLine y={40} stroke="rgba(59,130,246,0.35)" strokeDasharray="3 3" />
          <ReferenceLine y={60} stroke="rgba(234,179,8,0.35)" strokeDasharray="3 3" />
          <Line type="monotone" dataKey="risk" name="Risk" stroke="#00f0ff" strokeWidth={2}
            dot={{ r: rows.length > 40 ? 0 : 3 }} />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
};

/** One district's per-scan max / median / min (0-100). */
export const DistrictHistoryChart = ({ history = [], height = 240 }) => {
  if (!history.length) return null;
  const rows = history.map((h) => ({
    t: h.scanned_at,
    max: h.max != null ? h.max * 100 : null,
    median: h.median != null ? h.median * 100 : null,
    min: h.min != null ? h.min * 100 : null,
  }));
  return (
    <div style={{ height }}>
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={rows} margin={{ top: 8, right: 8, left: -18, bottom: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" />
          <XAxis dataKey="t" tick={TICK} axisLine={false} tickFormatter={shortTime} minTickGap={24} />
          <YAxis domain={[0, 100]} tick={TICK} axisLine={false} />
          <Tooltip contentStyle={TOOLTIP_STYLE} labelFormatter={shortTime}
            formatter={(v, name) => [v == null ? '—' : `${Number(v).toFixed(1)} / 100`, name]} />
          <Legend wrapperStyle={{ fontSize: 11 }} />
          <ReferenceLine y={40} stroke="rgba(59,130,246,0.35)" strokeDasharray="3 3" />
          <ReferenceLine y={60} stroke="rgba(234,179,8,0.35)" strokeDasharray="3 3" />
          <Line type="monotone" dataKey="max" name="Riskiest point" stroke="#f97316" strokeWidth={2} dot={false} />
          <Line type="monotone" dataKey="median" name="Median" stroke="#00f0ff" strokeWidth={2} dot={false} />
          <Line type="monotone" dataKey="min" name="Safest point" stroke="#22c55e" strokeWidth={1.5} dot={false} />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
};
