import React from 'react';
import { formatNumber } from '../utils/helpers';

const StatCard = ({ title, value, subtitle, icon: Icon, accent = 'cyan', trend }) => {
  const accentMap = {
    cyan: 'from-neon-cyan/20 to-transparent border-neon-cyan/20 text-neon-cyan',
    red: 'from-neon-red/20 to-transparent border-neon-red/20 text-neon-red',
    amber: 'from-neon-amber/20 to-transparent border-neon-amber/20 text-neon-amber',
    green: 'from-neon-green/20 to-transparent border-neon-green/20 text-neon-green',
    purple: 'from-neon-purple/20 to-transparent border-neon-purple/20 text-neon-purple',
    blue: 'from-neon-blue/20 to-transparent border-neon-blue/20 text-neon-blue',
  };

  const glowMap = {
    cyan: 'hover:shadow-neon-cyan',
    red: 'hover:shadow-neon-red',
    amber: 'hover:shadow-neon-amber',
    green: 'hover:shadow-neon-green',
    purple: 'hover:shadow-neon-cyan',
    blue: 'hover:shadow-neon-cyan',
  };

  return (
    <div className={`glass-card p-5 relative overflow-hidden group ${glowMap[accent]}`}>
      <div className={`absolute inset-0 bg-gradient-to-br ${accentMap[accent]} opacity-40 pointer-events-none`} />
      
      <div className="relative flex items-start justify-between">
        <div>
          <p className="section-title mb-2">{title}</p>
          <p className={`stat-value text-3xl ${accentMap[accent].split(' ').pop()}`}>
            {typeof value === 'number' ? formatNumber(value) : value}
          </p>
          {subtitle && (
            <p className="text-xs text-gray-500 mt-1.5">{subtitle}</p>
          )}
          {trend && (
            <p className={`text-xs mt-1 ${trend > 0 ? 'text-neon-red' : 'text-neon-green'}`}>
              {trend > 0 ? '↑' : '↓'} {Math.abs(trend)}% vs yesterday
            </p>
          )}
        </div>
        {Icon && (
          <div className={`w-11 h-11 rounded-xl bg-gradient-to-br ${accentMap[accent]}
                          flex items-center justify-center border`}>
            <Icon className="text-xl opacity-90" />
          </div>
        )}
      </div>
    </div>
  );
};

export default StatCard;
