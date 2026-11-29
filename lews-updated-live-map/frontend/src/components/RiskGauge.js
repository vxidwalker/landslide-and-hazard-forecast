import React from 'react';
import { bandForScore, toScore100 } from '../utils/helpers';

const RiskGauge = ({ probability = 0, size = 120 }) => {
  const pct = Math.min(Math.max(toScore100(probability), 0), 100);
  const radius = (size - 16) / 2;
  const circumference = 2 * Math.PI * radius;
  const offset = circumference - (pct / 100) * circumference;

  // 5-band scale — see RISK_BANDS in utils/helpers.js
  const band = bandForScore(pct);
  const color = band.hex;
  const label = band.label.toUpperCase();

  return (
    <div className="relative flex items-center justify-center" style={{ width: size, height: size }}>
      <svg width={size} height={size} className="-rotate-90">
        <circle
          cx={size / 2}
          cy={size / 2}
          r={radius}
          fill="none"
          stroke="rgba(255,255,255,0.06)"
          strokeWidth="8"
        />
        <circle
          cx={size / 2}
          cy={size / 2}
          r={radius}
          fill="none"
          stroke={color}
          strokeWidth="8"
          strokeLinecap="round"
          strokeDasharray={circumference}
          strokeDashoffset={offset}
          style={{
            transition: 'stroke-dashoffset 1s ease-out',
            filter: `drop-shadow(0 0 6px ${color})`,
          }}
        />
      </svg>
      <div className="absolute inset-0 flex flex-col items-center justify-center">
        <span className="font-display text-2xl font-bold" style={{ color }}>
          {pct.toFixed(0)}%
        </span>
        <span className="text-[10px] uppercase tracking-widest text-gray-500 mt-0.5">
          {label}
        </span>
      </div>
    </div>
  );
};

export default RiskGauge;
