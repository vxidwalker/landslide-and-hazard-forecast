import React from 'react';
import { NO_SCORE_BAND, bandForLevel } from '../utils/helpers';

const SIZES = {
  sm: 'px-2 py-0.5 text-[10px]',
  md: 'px-2.5 py-1 text-xs',
  lg: 'px-3 py-1.5 text-sm',
};

// Bands that get the attention-grabbing pulse dot.
const URGENT = new Set(['HIGH', 'SEVERE', 'CRITICAL']);

const RiskBadge = ({ level, score, size = 'md', pulse = false, showScore = false }) => {
  const band = bandForLevel(level, score);
  const text = level || (band === NO_SCORE_BAND ? band.label : band.key);

  return (
    <span
      className={`inline-flex items-center gap-1.5 font-display font-semibold uppercase
                  tracking-wider rounded-full border ${SIZES[size] || SIZES.md}`}
      style={{
        color: band.hex,
        backgroundColor: `rgba(${band.rgb},0.15)`,
        borderColor: `rgba(${band.rgb},0.4)`,
      }}
    >
      {pulse && URGENT.has(String(text).toUpperCase()) && (
        <span className="relative flex h-1.5 w-1.5">
          <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-current opacity-75" />
          <span className="relative inline-flex rounded-full h-1.5 w-1.5 bg-current" />
        </span>
      )}
      {text || 'UNKNOWN'}
      {showScore && score != null && (
        <span className="font-mono opacity-70">
          {(score <= 1 ? score * 100 : score).toFixed(0)}
        </span>
      )}
    </span>
  );
};

export default RiskBadge;
