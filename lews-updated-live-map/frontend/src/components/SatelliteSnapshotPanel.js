import React, { useCallback, useState } from 'react';
import {
  FaSatellite, FaSpinner, FaShieldAlt, FaSearchPlus, FaCamera, FaMapMarkerAlt,
} from 'react-icons/fa';
import { fmt, timeAgo } from '../utils/helpers';
import SceneRecordModal from './SceneRecordModal';

const utc = (iso) => {
  if (!iso) return '—';
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? '—' : `${d.toISOString().replace('T', ' ').slice(0, 19)} UTC`;
};
const ist = (iso) => {
  if (!iso) return '';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return '';
  return `${d.toLocaleString('en-IN', {
    timeZone: 'Asia/Kolkata', day: '2-digit', month: 'short', year: 'numeric',
    hour: '2-digit', minute: '2-digit', hour12: false,
  })} IST`;
};

const SOURCE_LABEL = {
  gps: 'GPS fix',
  drag: 'dragged pin',
  click: 'map click',
  site: 'site list',
  alert: 'alert feed',
  initial: 'default view centre',
};

const Row = ({ label, children }) => (
  <div className="flex justify-between gap-3 py-1 border-b border-white/5 last:border-0">
    <span className="text-gray-500 shrink-0">{label}</span>
    <span className="text-gray-200 text-right min-w-0">{children}</span>
  </div>
);

/**
 * The Sentinel-1 image the CNN-2D scored for the pin — exactly its 64x64 input
 * — with the acquisition record that proves when the satellite took it.
 */
const SatelliteSnapshotPanel = ({
  snap, loading, error, pin,
  autoCapture, onToggleAuto, showOnMap, onToggleMap, onCapture, onZoom,
}) => {
  const [showRecord, setShowRecord] = useState(false);
  const closeRecord = useCallback(() => setShowRecord(false), []);
  const ok = snap && snap.images;
  const score = snap?.cnn2d?.score;
  // The source recorded with THIS snapshot's request, not the pin's current one.
  const req = snap?.requested || {};
  const sourceText = req.source === 'gps' && req.fix
    ? `GPS fix (±${Math.round(req.fix.accuracy)} m, ${timeAgo(req.fix.at)})`
    : SOURCE_LABEL[req.source] || 'map';
  const stale = ok && snap.requested
    && (Math.abs(snap.requested.lat - pin.lat) > 1e-6 || Math.abs(snap.requested.lon - pin.lon) > 1e-6);

  return (
    <div className="glass-panel p-4">
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-3 mb-3">
        <div>
          <div className="flex items-center gap-2">
            <FaSatellite className="text-neon-amber" />
            <span className="font-display text-xs uppercase tracking-widest text-white">
              Sentinel-1 snapshot · CNN-2D input
            </span>
            {loading && <FaSpinner className="animate-spin text-neon-cyan text-xs" />}
          </div>
          <p className="text-[11px] text-gray-500 mt-0.5">
            The radar image the CNN-2D scores at the pin — follows your GPS fix, a dragged pin or a map click.
          </p>
        </div>
        <div className="flex items-center gap-2 flex-wrap text-[11px]">
          <label className="flex items-center gap-1.5 text-gray-400 cursor-pointer select-none">
            <input type="checkbox" checked={autoCapture} onChange={onToggleAuto} className="accent-cyan-400" />
            Auto-capture when the pin moves
          </label>
          <label className="flex items-center gap-1.5 text-gray-400 cursor-pointer select-none">
            <input type="checkbox" checked={showOnMap} onChange={onToggleMap} className="accent-cyan-400" />
            Show on map
          </label>
          <button onClick={onCapture} disabled={loading}
            className="px-2.5 py-1 rounded-lg bg-white/5 border border-neon-cyan/40 text-neon-cyan flex items-center gap-1.5 hover:bg-neon-cyan/10 disabled:opacity-50">
            <FaCamera /> Capture now
          </button>
          <button onClick={onZoom} disabled={!ok}
            className="px-2.5 py-1 rounded-lg bg-white/5 border border-white/15 text-gray-200 flex items-center gap-1.5 hover:bg-white/10 disabled:opacity-40">
            <FaSearchPlus /> Zoom to image
          </button>
        </div>
      </div>

      {loading && !ok && (
        <div className="py-12 flex flex-col items-center gap-3 text-gray-500">
          <FaSatellite className="text-3xl text-neon-amber animate-pulse" />
          <span className="text-xs font-mono">
            Requesting the latest Sentinel-1 pass over {fmt(pin.lat, 4)}, {fmt(pin.lon, 4)}…
          </span>
        </div>
      )}

      {!loading && error && !ok && (
        <p className="py-8 text-center text-xs text-neon-red">{error}</p>
      )}

      {!ok && !loading && !error && snap && (
        <div className="py-8 text-center text-xs text-gray-400">
          <p>No Sentinel-1 image for this point.</p>
          <p className="text-gray-600 mt-1">{snap.reason || 'No dual-pol pass in the last 20 days.'}</p>
        </div>
      )}

      {ok && (
        <div className={`grid grid-cols-1 lg:grid-cols-[auto_1fr_1fr] gap-5 ${stale ? 'opacity-60' : ''}`}>
          {/* the image, exactly as the CNN receives it */}
          <div className="flex flex-col items-center gap-2">
            <div className="relative w-64 h-64 rounded-lg overflow-hidden border border-white/10 bg-black">
              <img src={snap.images.rgb} alt="Sentinel-1 false-colour patch (CNN-2D input)"
                className="w-full h-full" style={{ imageRendering: 'pixelated' }} />
              {/* the pin sits at the patch centre */}
              <div className="absolute inset-0 flex items-center justify-center pointer-events-none">
                <div className="w-6 h-6 rounded-full border-2 border-neon-cyan shadow-[0_0_10px_#00f0ff]" />
              </div>
              <span className="absolute bottom-1 left-1 px-1.5 py-0.5 rounded bg-black/70 text-[9px] font-mono text-gray-200">
                {fmt(snap.area_km?.[0], 1)} × {fmt(snap.area_km?.[1], 1)} km · ~{snap.m_per_px} m/px
              </span>
              {loading && (
                <div className="absolute inset-0 bg-black/50 flex items-center justify-center">
                  <FaSpinner className="animate-spin text-neon-cyan text-2xl" />
                </div>
              )}
            </div>
            <div className="flex gap-2">
              {[['vv', 'ch 1 · VV'], ['vh', 'ch 2 · VH']].map(([k, label]) => (
                <div key={k} className="flex flex-col items-center">
                  <img src={snap.images[k]} alt={label} className="w-[7.5rem] h-[7.5rem] rounded border border-white/10"
                    style={{ imageRendering: 'pixelated' }} />
                  <span className="text-[9px] font-mono text-gray-500 mt-0.5">{label}</span>
                </div>
              ))}
            </div>
            <p className="text-[9px] text-gray-600 w-64 leading-snug">
              {snap.size_px?.[0]}×{snap.size_px?.[1]} pixels — exactly what the CNN-2D receives, nothing enhanced.
              Colour: green = vegetation, pink/red = bare rock, soil or buildings, dark = water or radar
              shadow, yellow = slopes facing the satellite.
            </p>
          </div>

          {/* acquisition record — the proof */}
          <div className="text-[11px]">
            <span className="section-title">Acquisition record</span>
            <div className="mt-2">
              <Row label="Satellite">{snap.satellite}{snap.polarisation ? ' · C-band radar' : ''}</Row>
              <Row label="Image taken">
                <span className="font-mono">{utc(snap.acquired)}</span>
                <span className="block text-[10px] text-gray-500">
                  {ist(snap.acquired)}{snap.acquired ? ` · ${timeAgo(snap.acquired)}` : ''}
                </span>
              </Row>
              <Row label="Scene ID">
                <span className="font-mono text-[10px] break-all">{snap.scene_id || 'not recorded'}</span>
              </Row>
              <Row label="Fetched by LEWS">
                <span className="font-mono">{utc(snap.fetched_at)}</span>
                <span className="block text-[10px] text-gray-500">
                  {snap.from_cache ? 'from the local cache' : 'fresh from Copernicus'}
                  {snap.fetched_at ? ` · ${timeAgo(snap.fetched_at)}` : ''}
                </span>
              </Row>
              <Row label="Searched">
                latest dual-pol pass in the {snap.search_window_days} days to {snap.as_of}
              </Row>
              <Row label="Location">
                <span className="font-mono">{fmt(snap.latitude, 4)}, {fmt(snap.longitude, 4)}</span>
                <span className="text-[10px] text-gray-500 flex items-center justify-end gap-1">
                  <FaMapMarkerAlt /> from {sourceText}
                </span>
              </Row>
            </div>
            {snap.scene_id && (
              <button type="button" onClick={() => setShowRecord(true)}
                className="mt-3 inline-flex items-center gap-1.5 text-neon-cyan hover:underline text-left">
                <FaShieldAlt className="text-[10px]" /> Verify this scene in ESA's Copernicus catalogue
              </button>
            )}
            {showRecord && <SceneRecordModal snap={snap} onClose={closeRecord} />}
            <p className="text-[10px] text-gray-600 mt-2 leading-snug">
              On the map: the cyan square is this image's area; the dashed amber outline is the whole
              strip the satellite imaged on that pass.
            </p>
          </div>

          {/* what the CNN-2D made of it */}
          <div className="text-[11px] space-y-3">
            <div>
              <span className="section-title">CNN-2D result</span>
              {score != null ? (
                <div className="mt-2">
                  <div className="flex justify-between mb-1">
                    <span className="text-gray-400">P(landslide) from this image</span>
                    <span className="font-mono font-bold text-white">{fmt(score * 100, 1)}%</span>
                  </div>
                  <div className="h-2 rounded-full bg-void-900 overflow-hidden">
                    <div className="h-full rounded-full bg-neon-amber" style={{ width: `${Math.min(100, score * 100)}%` }} />
                  </div>
                  <p className="text-[10px] text-gray-500 mt-1.5 leading-snug">
                    One of the six equal votes in “Assess risk”. Trained on a small set of labelled
                    radar images, so treat it as indicative.
                  </p>
                </div>
              ) : (
                <p className="mt-2 text-gray-400">
                  Not scored — {snap.cnn2d?.reason || snap.reason || 'image unusable'}
                </p>
              )}
            </div>
            <div>
              <span className="section-title">Backscatter (cleaned, median)</span>
              <div className="grid grid-cols-3 gap-2 mt-2 text-center">
                <div className="p-2 rounded bg-black/40 border border-white/5">
                  <span className="text-gray-500 block text-[9px]">VV</span>
                  <span className="font-mono font-bold text-white">{fmt(snap.backscatter?.vv_db, 1)} dB</span>
                </div>
                <div className="p-2 rounded bg-black/40 border border-white/5">
                  <span className="text-gray-500 block text-[9px]">VH</span>
                  <span className="font-mono font-bold text-white">{fmt(snap.backscatter?.vh_db, 1)} dB</span>
                </div>
                <div className="p-2 rounded bg-black/40 border border-white/5">
                  <span className="text-gray-500 block text-[9px]">Valid pixels</span>
                  <span className="font-mono font-bold text-white">
                    {snap.backscatter?.valid_fraction != null ? `${fmt(snap.backscatter.valid_fraction * 100, 0)}%` : '—'}
                  </span>
                </div>
              </div>
              <p className="text-[10px] text-gray-600 mt-1.5 leading-snug">
                Radar sees through cloud and works at night — this is backscatter, not a photograph.
                These two numbers also feed the attention model.
              </p>
            </div>
            {stale && <p className="text-[10px] text-neon-amber">Pin moved — showing the previous location until the new image arrives.</p>}
            {!snap.available && snap.reason && (
              <p className="text-[10px] text-neon-amber">{snap.reason}</p>
            )}
          </div>
        </div>
      )}
    </div>
  );
};

export default SatelliteSnapshotPanel;
