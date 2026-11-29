export const formatNumber = (n) => {
  if (n == null) return '—';
  if (n >= 1000000) return (n / 1000000).toFixed(1) + 'M';
  if (n >= 1000) return (n / 1000).toFixed(1) + 'K';
  return n.toLocaleString();
};

/* ==========================================================================
   RISK BANDS — single source of truth for the 5-tier scale (score 0-100).
     0-40   LOW       green
    41-60   MODERATE  blue
    61-89   HIGH      yellow
    90-95   SEVERE    orange
      95+   CRITICAL  red
   Colours are hex (not Tailwind class names) so they survive JIT purging when
   selected dynamically, and can be handed straight to MapLibre paint props.
   ========================================================================== */
export const RISK_BANDS = [
  { key: 'LOW',      label: 'Low',      max: 40,       hex: '#22c55e', rgb: '34,197,94',   range: '0–40' },
  { key: 'MODERATE', label: 'Moderate', max: 60,       hex: '#3b82f6', rgb: '59,130,246',  range: '41–60' },
  { key: 'HIGH',     label: 'High',     max: 89,       hex: '#eab308', rgb: '234,179,8',   range: '61–89' },
  { key: 'SEVERE',   label: 'Severe',   max: 95,       hex: '#f97316', rgb: '249,115,22',  range: '90–95' },
  { key: 'CRITICAL', label: 'Critical', max: Infinity, hex: '#ef4444', rgb: '239,68,68',   range: '95+' },
];

/**
 * Convert a 0-1 probability to the 0-100 scale.
 *
 * The backend always sends probabilities. Values above 1 are assumed to already
 * be on the 0-100 scale, which is only a heuristic — so prefer `toScore100`
 * for known probabilities and pass through already-scaled values untouched.
 * (Note the unavoidable ambiguity at exactly 1: it is read as 100%, not 1%.)
 */
export const toScore100 = (v) => {
  if (v === null || v === undefined || v === '') return 0;
  const n = Number(v);
  if (!Number.isFinite(n)) return 0;
  return n <= 1 ? n * 100 : n;
};

/** For values already known to be on the 0-100 scale. */
export const asScore100 = (v) => {
  const n = Number(v);
  return Number.isFinite(n) ? n : 0;
};

export const bandForScore = (v) => {
  const s = toScore100(v);
  return RISK_BANDS.find((b) => s <= b.max) || RISK_BANDS[RISK_BANDS.length - 1];
};

/** "No score" — deliberately not LOW, which is a real reading. */
export const NO_SCORE_BAND = {
  key: 'NO_SCORE', label: 'No score', max: null, hex: '#64748b', rgb: '100,116,139', range: '—',
};

/** Map a backend level string onto a band (falls back to score if unknown). */
export const bandForLevel = (level, score) => {
  const l = (level || '').toUpperCase();
  const direct = RISK_BANDS.find((b) => b.key === l);
  if (direct) return direct;
  // legacy level names
  if (l === 'MEDIUM') return RISK_BANDS[1];
  if (l === 'SAFE') return RISK_BANDS[0];
  if (score != null) return bandForScore(score);
  // Was RISK_BANDS[0]: every unscored map pin rendered green and badged "LOW".
  return NO_SCORE_BAND;
};

/**
 * Inline style for a tinted panel/badge in the band's colour.
 * Note: build these as style objects, never as Tailwind class strings — a class
 * assembled at runtime (`bg-[rgba(${rgb},…)]`) is invisible to the JIT scanner
 * and gets purged out of the stylesheet.
 */
export const riskStyle = (level, score, { bg = 0.15, border = 0.4 } = {}) => {
  const b = bandForLevel(level, score);
  return {
    color: b.hex,
    backgroundColor: `rgba(${b.rgb},${bg})`,
    borderColor: `rgba(${b.rgb},${border})`,
  };
};

export const timeAgo = (dateStr) => {
  if (!dateStr) return '';
  const d = new Date(dateStr);
  if (Number.isNaN(d.getTime())) return '';
  const sec = Math.floor((Date.now() - d.getTime()) / 1000);
  if (sec < 0) return 'just now';
  if (sec < 60) return `${sec}s ago`;
  if (sec < 3600) return `${Math.floor(sec / 60)}m ago`;
  if (sec < 86400) return `${Math.floor(sec / 3600)}h ago`;
  return `${Math.floor(sec / 86400)}d ago`;
};

/** 7200 -> "2 h", 5400 -> "1.5 h", 300 -> "5 min". */
export const fmtDuration = (seconds) => {
  const s = Number(seconds);
  if (!Number.isFinite(s)) return '—';
  return s < 3600 ? `${Math.round(s / 60)} min` : `${+(s / 3600).toFixed(1)} h`;
};

/** "in 1h 12m" / "in 4m" / "due now" for a future ISO timestamp. */
export const timeUntil = (dateStr) => {
  if (!dateStr) return '';
  const d = new Date(dateStr);
  if (Number.isNaN(d.getTime())) return '';
  const sec = Math.floor((d.getTime() - Date.now()) / 1000);
  if (sec <= 0) return 'due now';
  const h = Math.floor(sec / 3600);
  const m = Math.floor((sec % 3600) / 60);
  return h ? `in ${h}h ${m}m` : `in ${Math.max(1, m)}m`;
};

/**
 * Safe `n.toFixed(d)` for values that may be null/undefined/NaN.
 *
 * Note `Number(null)` and `Number('')` are both 0, so a plain
 * `Number.isFinite(Number(v))` guard renders a MISSING reading as a real 0.0 —
 * which on a rainfall or slope field is a meaningful (and wrong) measurement.
 * null, undefined and '' are treated as absent.
 */
export const fmt = (v, digits = 1, fallback = '—') => {
  if (v === null || v === undefined || v === '') return fallback;
  const n = Number(v);
  return Number.isFinite(n) ? n.toFixed(digits) : fallback;
};

/** True when an alert/site carries a usable latitude and longitude. */
export const hasCoords = (a) => a != null && a.latitude != null && a.longitude != null
  && a.latitude !== '' && a.longitude !== ''
  && Number.isFinite(Number(a.latitude)) && Number.isFinite(Number(a.longitude));

/** Risk-map link that drops the pin on a point and zooms there (alert feeds use it). */
export const mapLinkFor = (lat, lon, label) => {
  const p = new URLSearchParams({ lat: Number(lat).toFixed(5), lon: Number(lon).toFixed(5) });
  if (label) p.set('label', label);
  return `/map?${p.toString()}`;
};

export const NER_CENTER = { lat: 26.0, lon: 93.0 };
export const NER_BOUNDS = {
  minLat: 22.5,
  maxLat: 29.0,
  minLon: 89.0,
  maxLon: 97.5,
};
