import React, { useEffect, useState } from 'react';
import { motion } from 'framer-motion';
import { FaCog, FaBell, FaDatabase, FaShieldAlt } from 'react-icons/fa';
import toast from 'react-hot-toast';
import { getSettings, saveSettings } from '../services/api';

/*
 * These settings are persisted server-side (PATCH /api/v1/settings) and are read
 * by the auto-alert path and the dashboard refresh timer.
 *
 * The page used to hold them in local component state and `save()` was a single
 * `toast.success('Settings saved (local demo)')` — so the auto-alert toggle, the
 * voice-escalation toggle and the risk threshold on a landslide warning system
 * did precisely nothing, while telling the operator they had been saved.
 */
const DEFAULTS = {
  auto_alerts: true,
  voice_alerts: false,
  high_risk_threshold: 0.9,
  refresh_interval_s: 60,
  dark_map: true,
};

const SettingsPage = () => {
  const [settings, setSettings] = useState(DEFAULTS);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [dirty, setDirty] = useState(false);

  useEffect(() => {
    getSettings()
      .then((s) => setSettings({ ...DEFAULTS, ...s }))
      .catch((e) => toast.error(e.message || 'Could not load settings'))
      .finally(() => setLoading(false));
  }, []);

  const update = (key, value) => {
    setSettings((s) => ({ ...s, [key]: value }));
    setDirty(true);
  };

  const save = async () => {
    setSaving(true);
    try {
      const saved = await saveSettings(settings);
      setSettings({ ...DEFAULTS, ...saved });
      setDirty(false);
      toast.success('Settings saved');
    } catch (e) {
      toast.error(e.message || 'Could not save settings');
    } finally {
      setSaving(false);
    }
  };

  if (loading) {
    return (
      <div className="flex items-center justify-center h-[50vh]">
        <div className="w-10 h-10 border-2 border-neon-cyan/30 border-t-neon-cyan rounded-full animate-spin" />
      </div>
    );
  }

  return (
    <div className="space-y-6 max-w-2xl mx-auto">
      <motion.div initial={{ opacity: 0, y: -8 }} animate={{ opacity: 1, y: 0 }}>
        <div className="flex items-center gap-2 mb-1">
          <FaCog className="text-neon-cyan" />
          <span className="section-title">System Configuration</span>
        </div>
        <h1 className="font-display text-2xl font-bold tracking-wide">Settings</h1>
      </motion.div>

      <div className="glass-panel divide-y divide-white/5">
        {/* Alerts */}
        <div className="p-5">
          <div className="flex items-center gap-2 mb-4">
            <FaBell className="text-neon-cyan/70" />
            <h3 className="font-display text-xs uppercase tracking-widest text-white">Alert Preferences</h3>
          </div>
          <div className="space-y-4">
            <label className="flex items-center justify-between cursor-pointer">
              <span className="text-sm text-gray-300">
                Automatic alerts on SEVERE / CRITICAL
                <span className="block text-[11px] text-gray-600">
                  Fires from /predict/user-location, rate limited per ~5 km cell
                </span>
              </span>
              <input
                type="checkbox"
                checked={settings.auto_alerts}
                onChange={(e) => update('auto_alerts', e.target.checked)}
                className="accent-neon-cyan w-4 h-4 shrink-0"
              />
            </label>
            <label className="flex items-center justify-between cursor-pointer">
              <span className="text-sm text-gray-300">
                Voice call escalation
                <span className="block text-[11px] text-gray-600">
                  CRITICAL always places a call regardless of this setting
                </span>
              </span>
              <input
                type="checkbox"
                checked={settings.voice_alerts}
                onChange={(e) => update('voice_alerts', e.target.checked)}
                className="accent-neon-cyan w-4 h-4 shrink-0"
              />
            </label>
            <div>
              <div className="flex justify-between text-sm text-gray-300 mb-2">
                <span>High-risk probability threshold</span>
                <span className="font-mono text-neon-cyan">
                  {(settings.high_risk_threshold * 100).toFixed(0)}%
                </span>
              </div>
              <input
                type="range"
                min="0.4" max="0.99" step="0.01"
                value={settings.high_risk_threshold}
                onChange={(e) => update('high_risk_threshold', Number(e.target.value))}
                className="w-full accent-neon-cyan"
              />
            </div>
          </div>
        </div>

        {/* Data */}
        <div className="p-5">
          <div className="flex items-center gap-2 mb-4">
            <FaDatabase className="text-neon-cyan/70" />
            <h3 className="font-display text-xs uppercase tracking-widest text-white">Data & Refresh</h3>
          </div>
          <div className="space-y-4">
            <div>
              <div className="flex justify-between text-sm text-gray-300 mb-2">
                <span>Dashboard refresh interval</span>
                <span className="font-mono text-neon-cyan">{settings.refresh_interval_s}s</span>
              </div>
              <input
                type="range"
                min="15" max="300" step="15"
                value={settings.refresh_interval_s}
                onChange={(e) => update('refresh_interval_s', Number(e.target.value))}
                className="w-full accent-neon-cyan"
              />
            </div>
            {/* The "Prefer offline / cached data" toggle was removed: no code
                path ever read it, so it could not do anything. Caching is
                handled server-side by the weather/seismic services. */}
          </div>
        </div>

        {/* Display */}
        <div className="p-5">
          <div className="flex items-center gap-2 mb-4">
            <FaShieldAlt className="text-neon-cyan/70" />
            <h3 className="font-display text-xs uppercase tracking-widest text-white">Display</h3>
          </div>
          <label className="flex items-center justify-between cursor-pointer">
            <span className="text-sm text-gray-300">Dark basemap (recommended)</span>
            <input
              type="checkbox"
              checked={settings.dark_map}
              onChange={(e) => update('dark_map', e.target.checked)}
              className="accent-neon-cyan w-4 h-4"
            />
          </label>
        </div>
      </div>

      <button onClick={save} disabled={saving || !dirty}
        className="btn-primary w-full disabled:opacity-50">
        {saving ? 'Saving…' : dirty ? 'Save Settings' : 'Saved'}
      </button>

      <p className="text-center text-[11px] text-gray-600 font-mono">
        LEWS v1.0 · Ensemble CNN · RNN · RF · PINN · NER India
      </p>
    </div>
  );
};

export default SettingsPage;
