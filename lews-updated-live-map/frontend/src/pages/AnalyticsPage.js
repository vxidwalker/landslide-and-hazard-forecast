import React, { useEffect, useState } from 'react';
import { motion } from 'framer-motion';
import { FaChartLine, FaBrain, FaDatabase, FaExclamationTriangle } from 'react-icons/fa';
import {
  BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid,
  RadarChart, PolarGrid, PolarAngleAxis, PolarRadiusAxis, Radar, Legend, Cell,
} from 'recharts';
import { getModelMetrics } from '../services/api';
import { fmt } from '../utils/helpers';

/*
 * Everything on this page comes from data/models/metrics.json, written by
 * backend/scripts/03_train_model.py and served at /api/v1/models/metrics.
 *
 * It used to be three hardcoded arrays — `monthlyEvents`, `modelPerf` (with
 * invented per-model precision/recall/F1/AUC, "Ensemble AUC 0.96") and
 * `featureImportance` — none of which was ever fetched from anywhere. The real
 * numbers were computed during training and only printed to the console.
 */

const METRIC_KEYS = [
  { key: 'precision', label: 'Precision' },
  { key: 'recall', label: 'Recall' },
  { key: 'f1', label: 'F1' },
  { key: 'auc', label: 'AUC' },
];

const MEMBER_COLORS = {
  pinn: '#22c55e',
  cnn: '#3b82f6',
  rnn: '#a855f7',
  rf: '#f59e0b',
  cnn2d: '#ec4899',
};

const Panel = ({ title, icon: Icon, children, className = '' }) => (
  <div className={`glass-panel p-5 ${className}`}>
    <div className="flex items-center gap-2 mb-4">
      {Icon && <Icon className="text-neon-cyan/70" />}
      <h3 className="font-display text-xs uppercase tracking-widest text-white">{title}</h3>
    </div>
    {children}
  </div>
);

const AnalyticsPage = () => {
  const [metrics, setMetrics] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    getModelMetrics()
      .then(setMetrics)
      .catch((e) => setError(e.message || 'Could not load metrics'))
      .finally(() => setLoading(false));
  }, []);

  if (loading) {
    return (
      <div className="flex items-center justify-center h-[50vh]">
        <div className="w-10 h-10 border-2 border-neon-cyan/30 border-t-neon-cyan rounded-full animate-spin" />
      </div>
    );
  }

  const unavailable = error || !metrics?.available;
  const members = metrics?.member_metrics || {};
  const memberNames = Object.keys(members).filter((k) => members[k]);

  // Radar: one axis per metric, one series per ensemble member.
  const radarData = METRIC_KEYS.map(({ key, label }) => {
    const row = { metric: label };
    memberNames.forEach((m) => {
      const v = members[m]?.[key];
      if (typeof v === 'number') row[m] = Number(v.toFixed(4));
    });
    return row;
  });

  const perLead = Object.entries(metrics?.forecast_metrics?.per_lead || {})
    .filter(([, m]) => m)
    .map(([lead, m]) => ({ lead: `+${lead}d`, auc: m.auc, f1: m.f1, n: m.n }))
    .sort((a, b) => parseInt(a.lead, 10) - parseInt(b.lead, 10));

  const attention = metrics?.temporal_attention_metrics?.mean_attention_by_day || [];
  const attentionData = attention.map((w, i) => ({
    day: `d-${attention.length - 1 - i}`,
    weight: Number((w * 100).toFixed(1)),
  }));

  const balance = metrics?.class_balance || {};

  return (
    <div className="space-y-6">
      <motion.div initial={{ opacity: 0, y: -8 }} animate={{ opacity: 1, y: 0 }}>
        <div className="flex items-center gap-2 mb-1">
          <FaChartLine className="text-neon-cyan" />
          <span className="section-title">Model &amp; Data Intelligence</span>
        </div>
        <h1 className="font-display text-2xl font-bold tracking-wide">Analytics</h1>
        <p className="text-sm text-gray-500 mt-1">
          Held-out test metrics from the last training run
          {metrics?.training_date && ` · trained ${new Date(metrics.training_date).toLocaleString()}`}
        </p>
      </motion.div>

      {unavailable && (
        <div className="glass-panel p-6 flex items-start gap-3">
          <FaExclamationTriangle className="text-neon-amber text-xl mt-0.5 shrink-0" />
          <div>
            <p className="text-sm text-gray-200 font-medium">No metrics available</p>
            <p className="text-xs text-gray-500 mt-1">
              {error || metrics?.reason
                || 'Run backend/scripts/03_train_model.py to produce data/models/metrics.json.'}
            </p>
            <p className="text-xs text-gray-600 mt-2">
              This page reports measured values only — it will stay empty rather than
              show placeholder numbers.
            </p>
          </div>
        </div>
      )}

      {!unavailable && (
        <>
          {/* Dataset summary */}
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
            {[
              ['Training rows', metrics.train_samples],
              ['Test rows', metrics.test_samples],
              ['Test positives', balance.test_positive],
              ['Test negatives', balance.test_negative],
            ].map(([label, value]) => (
              <div key={label} className="glass-card p-4">
                <p className="text-[10px] uppercase tracking-wider text-gray-500">{label}</p>
                <p className="font-display text-2xl font-bold mt-1">{value ?? '—'}</p>
              </div>
            ))}
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            {/* Per-member table */}
            <Panel title="Ensemble Members (held-out test set)" icon={FaBrain}>
              <div className="overflow-x-auto">
                <table className="w-full text-xs">
                  <thead>
                    <tr className="text-gray-500 uppercase tracking-wider text-[10px]">
                      <th className="text-left py-2">Model</th>
                      <th className="text-right py-2">Acc</th>
                      <th className="text-right py-2">Prec</th>
                      <th className="text-right py-2">Rec</th>
                      <th className="text-right py-2">F1</th>
                      <th className="text-right py-2">AUC</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-white/5">
                    {memberNames.map((m) => (
                      <tr key={m}>
                        <td className="py-2 font-mono uppercase" style={{ color: MEMBER_COLORS[m] || '#9ca3af' }}>
                          {m}
                        </td>
                        <td className="text-right font-mono text-gray-300">{fmt(members[m].accuracy, 4)}</td>
                        <td className="text-right font-mono text-gray-300">{fmt(members[m].precision, 4)}</td>
                        <td className="text-right font-mono text-gray-300">{fmt(members[m].recall, 4)}</td>
                        <td className="text-right font-mono text-gray-300">{fmt(members[m].f1, 4)}</td>
                        <td className="text-right font-mono text-gray-300">{fmt(members[m].auc, 4)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="text-[11px] text-gray-600 mt-3">
                Tabular members score the {metrics.features?.length ?? 5} snapshot inputs; the
                attention members read all {metrics.static_features?.length ?? 17} static inputs plus
                the 7-day daily window. Early stopping uses a validation split; the test
                split is scored once.
              </p>
            </Panel>

            {/* Radar comparison */}
            <Panel title="Model Performance Comparison" icon={FaChartLine}>
              <div className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <RadarChart data={radarData}>
                    <PolarGrid stroke="rgba(255,255,255,0.08)" />
                    <PolarAngleAxis dataKey="metric" tick={{ fill: '#9ca3af', fontSize: 12 }} />
                    <PolarRadiusAxis angle={30} domain={[0, 1]} tick={{ fill: '#6b7280', fontSize: 10 }} />
                    {memberNames.map((m) => (
                      <Radar
                        key={m} name={m.toUpperCase()} dataKey={m}
                        stroke={MEMBER_COLORS[m] || '#00f0ff'}
                        fill={MEMBER_COLORS[m] || '#00f0ff'}
                        fillOpacity={0.12}
                      />
                    ))}
                    <Legend wrapperStyle={{ fontSize: 12 }} />
                    <Tooltip contentStyle={{
                      background: 'rgba(15,21,37,0.95)',
                      border: '1px solid rgba(0,240,255,0.2)',
                      borderRadius: 12, fontSize: 12,
                    }} />
                  </RadarChart>
                </ResponsiveContainer>
              </div>
            </Panel>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            {/* Forecast skill by lead */}
            <Panel title="Forecast Skill by Lead Time" icon={FaChartLine}>
              {perLead.length === 0 ? (
                <p className="text-xs text-gray-600 py-8 text-center">
                  Forecast model not trained — run scripts/06_build_forecast_dataset.py.
                </p>
              ) : (
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={perLead}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" />
                      <XAxis dataKey="lead" tick={{ fill: '#6b7280', fontSize: 11 }} axisLine={false} />
                      <YAxis domain={[0, 1]} tick={{ fill: '#6b7280', fontSize: 11 }} axisLine={false} />
                      <Tooltip contentStyle={{
                        background: 'rgba(15,21,37,0.95)',
                        border: '1px solid rgba(0,240,255,0.2)',
                        borderRadius: 12, fontSize: 12,
                      }} />
                      <Legend wrapperStyle={{ fontSize: 11 }} />
                      <Bar dataKey="auc" name="AUC" fill="#00f0ff" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="f1" name="F1" fill="#a855f7" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              )}
            </Panel>

            {/* Attention by day */}
            <Panel title="Mean Attention by Precursor Day" icon={FaDatabase}>
              {attentionData.length === 0 ? (
                <p className="text-xs text-gray-600 py-8 text-center">
                  Attention model not trained — run scripts/05_build_temporal_dataset.py.
                </p>
              ) : (
                <>
                  <div className="h-64">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={attentionData}>
                        <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" />
                        <XAxis dataKey="day" tick={{ fill: '#6b7280', fontSize: 11 }} axisLine={false} />
                        <YAxis unit="%" tick={{ fill: '#6b7280', fontSize: 11 }} axisLine={false} />
                        <Tooltip
                          formatter={(v) => [`${v}%`, 'mean weight']}
                          contentStyle={{
                            background: 'rgba(15,21,37,0.95)',
                            border: '1px solid rgba(0,240,255,0.2)',
                            borderRadius: 12, fontSize: 12,
                          }}
                        />
                        <Bar dataKey="weight" radius={[4, 4, 0, 0]}>
                          {attentionData.map((d, i) => (
                            <Cell key={d.day}
                              fill={i === attentionData.indexOf(
                                attentionData.reduce((a, b) => (a.weight > b.weight ? a : b))
                              ) ? '#f59e0b' : 'rgba(245,158,11,0.4)'} />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                  <p className="text-[11px] text-gray-600 mt-2">
                    How much of the temporal signal the Bahdanau attention layer placed
                    on each day of the window, averaged over the test split.
                  </p>
                </>
              )}
            </Panel>
          </div>

          <Panel title="Training Provenance" icon={FaDatabase}>
            <dl className="grid grid-cols-1 sm:grid-cols-2 gap-x-8 gap-y-2 text-xs">
              <div className="flex justify-between border-b border-white/5 py-1.5">
                <dt className="text-gray-500">Sources</dt>
                <dd className="font-mono text-gray-300">{(metrics.sources || []).join(', ') || '—'}</dd>
              </div>
              <div className="flex justify-between border-b border-white/5 py-1.5">
                <dt className="text-gray-500">Total samples</dt>
                <dd className="font-mono text-gray-300">{metrics.total_samples ?? '—'}</dd>
              </div>
              <div className="flex justify-between border-b border-white/5 py-1.5">
                <dt className="text-gray-500">Snapshot features</dt>
                <dd className="font-mono text-gray-300">{(metrics.features || []).length}</dd>
              </div>
              <div className="flex justify-between border-b border-white/5 py-1.5">
                <dt className="text-gray-500">Static features</dt>
                <dd className="font-mono text-gray-300">{(metrics.static_features || []).length}</dd>
              </div>
            </dl>
            {metrics.note && (
              <p className="text-[11px] text-gray-500 mt-3 leading-relaxed bg-black/30 border border-white/5 rounded-lg p-2">
                {metrics.note}
              </p>
            )}
          </Panel>
        </>
      )}
    </div>
  );
};

export default AnalyticsPage;
