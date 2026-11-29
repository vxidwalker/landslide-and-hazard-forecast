import React, { useState, useEffect } from 'react';
import { motion } from 'framer-motion';
import { FaBell, FaSms, FaPhoneAlt, FaCheckCircle, FaPaperPlane, FaExclamationTriangle, FaMapMarkerAlt } from 'react-icons/fa';
import toast from 'react-hot-toast';
import { useNavigate } from 'react-router-dom';
import RiskBadge from '../components/RiskBadge';
import { useAlerts } from '../App';
import { acknowledgeAlert, getAlertStatus, restoreAlert, triggerAlert } from '../services/api';
import { timeAgo, hasCoords, mapLinkFor } from '../utils/helpers';
import { SdmaDirectory } from '../components/SdmaAlertPanel';

const EMPTY_FORM = {
  level: 'HIGH',
  title: '',
  location: '',
  message: '',
  channels: { sms: true, voice: false },
};

const AlertsPage = () => {
  // Shared with the navbar badge and the dashboard feed, and refreshed by the
  // WebSocket. The page used to keep a private copy that immediately drifted
  // from the server.
  const { alerts, refresh } = useAlerts();
  const navigate = useNavigate();
  const [loading, setLoading] = useState(true);
  const [sending, setSending] = useState(false);
  const [channelStatus, setChannelStatus] = useState(null);
  const [form, setForm] = useState(EMPTY_FORM);

  useEffect(() => {
    Promise.all([
      refresh(),
      getAlertStatus().then(setChannelStatus).catch(() => setChannelStatus(null)),
    ]).finally(() => setLoading(false));
  }, [refresh]);

  const handleTrigger = async (e) => {
    e.preventDefault();
    if (!form.title.trim() || !form.location.trim()) {
      toast.error('Title and location required');
      return;
    }
    if (!form.channels.sms && !form.channels.voice) {
      toast.error('Pick at least one channel');
      return;
    }
    setSending(true);
    try {
      const res = await triggerAlert({
        message: form.message.trim() || form.title.trim(),
        level: form.level,
        location: form.location.trim(),
        // Both flags are forwarded now; unchecking SMS used to have no effect
        // because the field was never sent.
        include_call: form.channels.voice,
        include_sms: form.channels.sms,
      });

      // Report what ACTUALLY happened. This used to call toast.success()
      // unconditionally — a failed Twilio dispatch still told the operator the
      // alert had gone out, and the alert was appended to the list regardless.
      if (res.sent) {
        const legs = [];
        if (res.dispatch?.voice?.success) legs.push('call placed');
        if (res.dispatch?.sms?.success) legs.push('SMS sent');
        toast.success(`Alert dispatched — ${legs.join(' · ') || 'ok'} (${res.mode})`);
      } else if (res.mode === 'mock') {
        toast('Logged only — Twilio is not configured (mock mode)', { icon: 'ℹ️' });
      } else {
        const why = res.dispatch?.voice?.detail || res.dispatch?.sms?.reason
          || res.dispatch?.sms?.detail || 'no channel succeeded';
        toast.error(`Alert NOT delivered: ${why}`);
      }
      setForm(EMPTY_FORM);
      await refresh();
    } catch (err) {
      // There was no try/catch at all: a rejected request produced an unhandled
      // promise rejection and the operator saw nothing.
      toast.error(err.message || 'Alert dispatch failed');
    } finally {
      setSending(false);
    }
  };

  const handleAck = async (id) => {
    try {
      await acknowledgeAlert(id);
      await refresh();
    } catch (err) {
      toast.error(err.message || 'Could not acknowledge');
    }
  };

  const handleRestore = async (id) => {
    try {
      await restoreAlert(id);
      await refresh();
    } catch (err) {
      toast.error(err.message || 'Could not put the alert back in the feed');
    }
  };

  return (
    <div className="space-y-6">
      <motion.div initial={{ opacity: 0, y: -8 }} animate={{ opacity: 1, y: 0 }}>
        <div className="flex items-center gap-2 mb-1">
          <FaBell className="text-neon-cyan" />
          <span className="section-title">Alert Operations</span>
        </div>
        <h1 className="font-display text-2xl font-bold tracking-wide">Alert Hub</h1>
        <p className="text-sm text-gray-500 mt-1">Twilio SMS + Voice · Automated &amp; manual dispatch</p>
      </motion.div>

      {/* Whether alerts actually leave the building. In mock mode nothing is
          sent anywhere, and the UI must say so up front. */}
      {channelStatus && (
        <div className={`glass-panel px-4 py-3 flex items-center gap-3 border ${
          channelStatus.mode === 'live' ? 'border-neon-green/30' : 'border-neon-amber/40 bg-neon-amber/5'
        }`}>
          {channelStatus.mode === 'live'
            ? <FaCheckCircle className="text-neon-green shrink-0" />
            : <FaExclamationTriangle className="text-neon-amber shrink-0" />}
          <div className="text-xs">
            <span className="text-gray-200 font-medium">
              {channelStatus.mode === 'live'
                ? `Live — dispatching to ${channelStatus.to}`
                : 'Mock mode — alerts are logged but NOT delivered'}
            </span>
            <span className="text-gray-500 ml-2">
              {channelStatus.sent_count ?? 0} sent · auto-alert on{' '}
              {(channelStatus.auto_alert_levels || []).join('/') || '—'} · cooldown{' '}
              {Math.round((channelStatus.cooldown_s ?? 0) / 60)} min
            </span>
            {channelStatus.last_error && (
              <p className="text-neon-red mt-1">Last error: {channelStatus.last_error}</p>
            )}
          </div>
        </div>
      )}

      <div className="grid grid-cols-1 xl:grid-cols-3 gap-6">
        {/* Trigger form */}
        <div className="glass-panel p-5 xl:col-span-1">
          <h3 className="font-display text-xs uppercase tracking-widest text-white mb-4 flex items-center gap-2">
            <FaPaperPlane className="text-neon-cyan" /> Dispatch Alert
          </h3>
          <form onSubmit={handleTrigger} className="space-y-4">
            <div>
              <label className="text-[10px] uppercase tracking-wider text-gray-500 mb-1 block">Severity</label>
              {/* The 5-tier scale the rest of the system uses. This dropdown
                  offered a 4-tier LOW/MEDIUM/HIGH/CRITICAL set with no SEVERE
                  and a MEDIUM that does not exist in RISK_BANDS. */}
              <select
                value={form.level}
                onChange={(e) => setForm({ ...form, level: e.target.value })}
                className="input-field text-sm"
              >
                <option value="CRITICAL">CRITICAL</option>
                <option value="SEVERE">SEVERE</option>
                <option value="HIGH">HIGH</option>
                <option value="MODERATE">MODERATE</option>
                <option value="LOW">LOW</option>
              </select>
            </div>
            <div>
              <label className="text-[10px] uppercase tracking-wider text-gray-500 mb-1 block">Title</label>
              <input
                value={form.title}
                onChange={(e) => setForm({ ...form, title: e.target.value })}
                className="input-field text-sm"
                placeholder="Imminent slope failure…"
              />
            </div>
            <div>
              <label className="text-[10px] uppercase tracking-wider text-gray-500 mb-1 block">Location</label>
              <input
                value={form.location}
                onChange={(e) => setForm({ ...form, location: e.target.value })}
                className="input-field text-sm"
                placeholder="District / NH corridor"
              />
            </div>
            <div>
              <label className="text-[10px] uppercase tracking-wider text-gray-500 mb-1 block">Message (optional)</label>
              <textarea
                value={form.message}
                onChange={(e) => setForm({ ...form, message: e.target.value })}
                className="input-field text-sm min-h-[80px] resize-none"
                placeholder="Additional guidance for field teams…"
              />
            </div>
            <div className="flex gap-4">
              <label className="flex items-center gap-2 text-sm text-gray-400 cursor-pointer">
                <input
                  type="checkbox"
                  checked={form.channels.sms}
                  onChange={(e) => setForm({ ...form, channels: { ...form.channels, sms: e.target.checked } })}
                  className="accent-neon-cyan"
                />
                <FaSms /> SMS
              </label>
              <label className="flex items-center gap-2 text-sm text-gray-400 cursor-pointer">
                <input
                  type="checkbox"
                  checked={form.channels.voice}
                  onChange={(e) => setForm({ ...form, channels: { ...form.channels, voice: e.target.checked } })}
                  className="accent-neon-cyan"
                />
                <FaPhoneAlt /> Voice
              </label>
            </div>
            <button type="submit" disabled={sending}
              className="btn-danger w-full flex items-center justify-center gap-2 disabled:opacity-60">
              <FaBell /> {sending ? 'Dispatching…' : 'Trigger Alert'}
            </button>
          </form>
        </div>

        {/* Alert list */}
        <div className="glass-panel overflow-hidden xl:col-span-2">
          <div className="px-5 py-3 border-b border-white/5 flex items-center justify-between">
            <h3 className="font-display text-xs uppercase tracking-widest text-white">Alert Log</h3>
            <span className="text-[10px] font-mono text-gray-500">{alerts.length} records</span>
          </div>
          {loading ? (
            <div className="p-10 flex justify-center">
              <div className="w-8 h-8 border-2 border-neon-cyan/30 border-t-neon-cyan rounded-full animate-spin" />
            </div>
          ) : (
            <div className="divide-y divide-white/5 max-h-[560px] overflow-y-auto">
              {alerts.length === 0 && (
                <p className="px-5 py-10 text-xs text-gray-600 text-center">
                  No alerts logged yet.
                </p>
              )}
              {alerts.map((a) => (
                <div key={a.id} className="px-5 py-4 hover:bg-white/[0.02] flex items-start justify-between gap-4">
                  <div className="min-w-0">
                    <div className="flex items-center gap-2 mb-1 flex-wrap">
                      <RiskBadge level={a.level} size="sm" pulse={a.status === 'active'} />
                      {/* Real age from the stored timestamp. */}
                      <span className="text-[10px] text-gray-600 font-mono"
                        title={a.timestamp || ''}>
                        {timeAgo(a.timestamp) || '—'}
                      </span>
                      {a.dispatch && (
                        <span className={`text-[10px] font-mono ${
                          a.dispatch.success ? 'text-neon-green' : 'text-neon-amber'}`}>
                          {a.dispatch.success ? 'delivered' : `not delivered (${a.dispatch.mode})`}
                        </span>
                      )}
                      {a.status === 'acknowledged' && (
                        <span className="text-[10px] text-neon-green flex items-center gap-1">
                          <FaCheckCircle /> ACK
                        </span>
                      )}
                      {a.dismissed && (
                        <span className="text-[10px] font-mono text-gray-500" title={a.dismissed_at || ''}>
                          removed from feed
                        </span>
                      )}
                    </div>
                    <p className="text-sm font-medium text-gray-200 break-words">{a.title}</p>
                    <p className="text-xs text-gray-500 mt-0.5">{a.location}</p>
                  </div>
                  <div className="shrink-0 flex flex-col items-end gap-1.5">
                    {hasCoords(a) && (
                      <button onClick={() => navigate(mapLinkFor(a.latitude, a.longitude, a.location || a.title))}
                        title="Open this spot on the risk map"
                        className="px-2.5 py-1 rounded-lg bg-white/5 border border-white/15 flex items-center gap-1
                                   text-[10px] text-gray-300 hover:text-neon-cyan hover:border-neon-cyan/40
                                   transition-all">
                        <FaMapMarkerAlt /> Show on map
                      </button>
                    )}
                    {a.status === 'active' && (
                      <button onClick={() => handleAck(a.id)}
                        className="px-2.5 py-1 rounded-lg bg-white/5 border border-white/15
                                   text-[10px] text-gray-300 hover:text-neon-green hover:border-neon-green/40
                                   transition-all">
                        Acknowledge
                      </button>
                    )}
                    {a.dismissed && (
                      <button onClick={() => handleRestore(a.id)}
                        title="Show this alert in the dashboard's Live Alert Feed again"
                        className="px-2.5 py-1 rounded-lg bg-white/5 border border-white/15
                                   text-[10px] text-gray-300 hover:text-neon-cyan hover:border-neon-cyan/40
                                   transition-all">
                        Back to feed
                      </button>
                    )}
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* SDMA directory: every NE state's disaster-management numbers; calls reroute to the alert phone */}
      <div className="glass-panel p-5 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="section-title flex items-center gap-2"><FaPhoneAlt className="text-neon-red" /> SDMA directory · NE India</span>
          <span className="text-[10px] text-gray-500 font-mono">
            calls ring {channelStatus?.to ? `your phone ${channelStatus.to}` : 'the configured phone'} — never the authority
          </span>
        </div>
        {channelStatus?.last_error && /expired|upgrade/i.test(channelStatus.last_error) && (
          <p className="text-[11px] text-neon-red flex items-center gap-1.5">
            <FaExclamationTriangle /> Twilio: {channelStatus.last_error} Calls will fail until the account is upgraded or replaced in backend/.env.
          </p>
        )}
        <SdmaDirectory twilio={channelStatus} />
      </div>
    </div>
  );
};

export default AlertsPage;
