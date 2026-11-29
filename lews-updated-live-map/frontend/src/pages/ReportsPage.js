import React, { useEffect, useState } from 'react';
import { motion } from 'framer-motion';
import { FaCamera, FaMapMarkerAlt, FaCheck, FaLocationArrow } from 'react-icons/fa';
import toast from 'react-hot-toast';
import { getFieldReports, submitFieldReport } from '../services/api';
import { timeAgo } from '../utils/helpers';

const EMPTY = { location: '', lat: '', lon: '', description: '', severity: 'MODERATE' };

const ReportsPage = () => {
  const [form, setForm] = useState(EMPTY);
  const [submitted, setSubmitted] = useState(false);
  const [sending, setSending] = useState(false);
  const [reports, setReports] = useState([]);

  const loadReports = () =>
    getFieldReports().then(setReports).catch(() => setReports([]));

  useEffect(() => { loadReports(); }, []);

  const useMyLocation = () => {
    if (!navigator.geolocation) {
      toast.error('Geolocation is not supported by this browser');
      return;
    }
    navigator.geolocation.getCurrentPosition(
      (pos) => {
        setForm((f) => ({
          ...f,
          lat: pos.coords.latitude.toFixed(5),
          lon: pos.coords.longitude.toFixed(5),
        }));
        toast.success(`Position captured (±${Math.round(pos.coords.accuracy)} m)`);
      },
      () => toast.error('Could not get a GPS fix'),
      { enableHighAccuracy: true, timeout: 10000 },
    );
  };

  /**
   * Submit the report to the backend.
   *
   * This handler used to make no network call at all: it set a "Report
   * Received" panel and toasted "Field report submitted (demo)" while the page
   * claimed the observation "Feeds into model re-training pipeline". Every
   * field report a surveyor typed was silently discarded.
   */
  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!form.location.trim() || !form.description.trim()) {
      toast.error('Location and description are required');
      return;
    }
    const lat = form.lat === '' ? null : Number(form.lat);
    const lon = form.lon === '' ? null : Number(form.lon);
    if ((lat !== null && !Number.isFinite(lat)) || (lon !== null && !Number.isFinite(lon))) {
      toast.error('Coordinates must be numbers');
      return;
    }
    setSending(true);
    try {
      await submitFieldReport({ ...form, lat, lon });
      setSubmitted(true);
      toast.success('Field report saved');
      setForm(EMPTY);
      await loadReports();
      setTimeout(() => setSubmitted(false), 2500);
    } catch (err) {
      toast.error(err.message || 'Could not submit the report');
    } finally {
      setSending(false);
    }
  };

  return (
    <div className="space-y-6 max-w-2xl mx-auto">
      <motion.div initial={{ opacity: 0, y: -8 }} animate={{ opacity: 1, y: 0 }}>
        <div className="flex items-center gap-2 mb-1">
          <FaCamera className="text-neon-cyan" />
          <span className="section-title">Ground Truth</span>
        </div>
        <h1 className="font-display text-2xl font-bold tracking-wide">Field Reports</h1>
        {/* Honest description: reports are stored and listed. They are NOT wired
            into re-training — that would need the observation validated against
            a date and location first. */}
        <p className="text-sm text-gray-500 mt-1">
          Mobile-friendly reporting for survey teams · Stored for operator review
        </p>
      </motion.div>

      <div className="glass-panel p-6">
        {submitted ? (
          <div className="py-12 flex flex-col items-center gap-3 text-center">
            <div className="w-14 h-14 rounded-full bg-neon-green/15 border border-neon-green/40 flex items-center justify-center">
              <FaCheck className="text-neon-green text-2xl" />
            </div>
            <p className="font-display text-lg text-white">Report Received</p>
            <p className="text-sm text-gray-500">Thank you. The observation has been queued for review.</p>
          </div>
        ) : (
          <form onSubmit={handleSubmit} className="space-y-4">
            <div>
              <label className="text-[10px] uppercase tracking-wider text-gray-500 mb-1 block">Location Name</label>
              <input
                value={form.location}
                onChange={(e) => setForm({ ...form, location: e.target.value })}
                className="input-field text-sm"
                placeholder="Village / Landmark / NH chainage"
              />
            </div>
            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="text-[10px] uppercase tracking-wider text-gray-500 mb-1 block">Latitude</label>
                <input
                  type="number" step="0.00001" min="-90" max="90"
                  value={form.lat}
                  onChange={(e) => setForm({ ...form, lat: e.target.value })}
                  className="input-field font-mono text-sm"
                  placeholder="Optional"
                />
              </div>
              <div>
                <label className="text-[10px] uppercase tracking-wider text-gray-500 mb-1 block">Longitude</label>
                <input
                  type="number" step="0.00001" min="-180" max="180"
                  value={form.lon}
                  onChange={(e) => setForm({ ...form, lon: e.target.value })}
                  className="input-field font-mono text-sm"
                  placeholder="Optional"
                />
              </div>
            </div>
            <button type="button" onClick={useMyLocation}
              className="w-full px-3 py-2 rounded-xl bg-white/5 border border-neon-cyan/30
                         text-neon-cyan text-xs font-semibold flex items-center justify-center
                         gap-2 hover:bg-neon-cyan/10 transition-all">
              <FaLocationArrow /> Use my GPS position
            </button>
            <div>
              <label className="text-[10px] uppercase tracking-wider text-gray-500 mb-1 block">Observed Severity</label>
              {/* Matches the system-wide 5-tier scale. */}
              <select
                value={form.severity}
                onChange={(e) => setForm({ ...form, severity: e.target.value })}
                className="input-field text-sm"
              >
                <option value="LOW">Low – Minor signs</option>
                <option value="MODERATE">Moderate – Clear indicators</option>
                <option value="HIGH">High – Active movement</option>
                <option value="SEVERE">Severe – Structures threatened</option>
                <option value="CRITICAL">Critical – Immediate threat</option>
              </select>
            </div>
            <div>
              <label className="text-[10px] uppercase tracking-wider text-gray-500 mb-1 block">Description</label>
              <textarea
                value={form.description}
                onChange={(e) => setForm({ ...form, description: e.target.value })}
                className="input-field text-sm min-h-[120px] resize-none"
                placeholder="Describe cracks, debris, drainage issues, recent rainfall impact…"
              />
            </div>
            {/* The photo/video drop zone was removed: it was a static div with
                no input, no handler and no storage behind it, labelled
                "demo – UI only" in an operational tool. */}
            <button type="submit" disabled={sending}
              className="btn-primary w-full flex items-center justify-center gap-2 disabled:opacity-60">
              <FaMapMarkerAlt /> {sending ? 'Submitting…' : 'Submit Field Report'}
            </button>
          </form>
        )}
      </div>

      {/* Submitted reports, read back from the server — proof the submission
          actually persisted. */}
      <div className="glass-panel overflow-hidden">
        <div className="px-5 py-3 border-b border-white/5 flex items-center justify-between">
          <h3 className="font-display text-xs uppercase tracking-widest text-white">
            Submitted Reports
          </h3>
          <span className="text-[10px] font-mono text-gray-500">{reports.length}</span>
        </div>
        <div className="divide-y divide-white/5 max-h-[320px] overflow-y-auto">
          {reports.length === 0 && (
            <p className="px-5 py-8 text-xs text-gray-600 text-center">No reports submitted yet.</p>
          )}
          {reports.map((r) => (
            <div key={r.id} className="px-5 py-3">
              <div className="flex items-center gap-2 mb-1">
                <span className="text-[10px] font-mono uppercase tracking-wider text-neon-amber">
                  {r.severity}
                </span>
                <span className="text-[10px] text-gray-600 font-mono">
                  {timeAgo(r.submitted_at)}
                </span>
                <span className="text-[10px] text-gray-600">· {r.status}</span>
              </div>
              <p className="text-sm text-gray-200">{r.location}</p>
              <p className="text-xs text-gray-500 mt-0.5 line-clamp-2">{r.description}</p>
              {r.latitude != null && r.longitude != null && (
                <p className="text-[10px] font-mono text-gray-600 mt-1">
                  {Number(r.latitude).toFixed(4)}, {Number(r.longitude).toFixed(4)}
                </p>
              )}
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};

export default ReportsPage;
