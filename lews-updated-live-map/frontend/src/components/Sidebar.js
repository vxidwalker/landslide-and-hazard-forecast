import React from 'react';
import { NavLink } from 'react-router-dom';
import {
  FaTachometerAlt, FaMapMarkedAlt, FaBell, FaCloudSunRain,
  FaRoute, FaChartLine, FaCamera, FaCog, FaSatellite, FaShieldAlt, FaGlobeAsia, FaDatabase
} from 'react-icons/fa';
import { HiOutlineSparkles } from 'react-icons/hi';

const navItems = [
  { to: '/', icon: FaTachometerAlt, label: 'Command Center', exact: true },
  { to: '/map', icon: FaMapMarkedAlt, label: 'Risk Map' },
  { to: '/globe', icon: FaGlobeAsia, label: 'Risk Globe' },
  { to: '/predict', icon: HiOutlineSparkles, label: 'AI Prediction' },
  { to: '/weather', icon: FaCloudSunRain, label: 'Weather Intel' },
  { to: '/alerts', icon: FaBell, label: 'Alert Hub' },
  { to: '/routing', icon: FaRoute, label: 'Connectivity' },
  { to: '/analytics', icon: FaChartLine, label: 'Analytics' },
  { to: '/risk-db', icon: FaDatabase, label: 'Risk Database' },
  { to: '/reports', icon: FaCamera, label: 'Field Reports' },
];

const Sidebar = ({ collapsed, onToggle }) => {
  return (
    <aside
      className={`fixed left-0 top-0 h-full z-40 flex flex-col transition-all duration-300
        bg-void-900/95 backdrop-blur-xl border-r border-white/5
        ${collapsed ? 'w-[72px]' : 'w-64'}`}
    >
      {/* Logo */}
      <div className="h-16 flex items-center gap-3 px-4 border-b border-white/5">
        <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-neon-cyan/30 to-neon-blue/20
                        border border-neon-cyan/40 flex items-center justify-center flex-shrink-0 shadow-neon-cyan">
          <FaShieldAlt className="text-neon-cyan text-lg" />
        </div>
        {!collapsed && (
          <div className="overflow-hidden">
            <div className="font-display font-bold text-sm tracking-wider text-white leading-tight">
              LEWS
            </div>
            <div className="text-[10px] text-neon-cyan/70 tracking-widest uppercase">
              NER Command
            </div>
          </div>
        )}
      </div>

      {/* Nav */}
      <nav className="flex-1 py-4 overflow-y-auto">
        <ul className="space-y-1 px-2">
          {navItems.map(({ to, icon: Icon, label, exact }) => (
            <li key={to}>
              <NavLink
                to={to}
                end={exact}
                className={({ isActive }) =>
                  `flex items-center gap-3 px-3 py-2.5 rounded-xl transition-all duration-200 group
                   ${isActive
                     ? 'bg-neon-cyan/10 text-neon-cyan border border-neon-cyan/30 shadow-neon-cyan'
                     : 'text-gray-400 hover:text-gray-100 hover:bg-white/5 border border-transparent'}`
                }
              >
                <Icon className="text-lg flex-shrink-0 opacity-80 group-hover:opacity-100" />
                {!collapsed && (
                  <span className="text-sm font-medium truncate">{label}</span>
                )}
              </NavLink>
            </li>
          ))}
        </ul>
      </nav>

      {/* Footer */}
      <div className="p-3 border-t border-white/5">
        <NavLink
          to="/settings"
          className={({ isActive }) =>
            `flex items-center gap-3 px-3 py-2.5 rounded-xl transition-all
             ${isActive ? 'bg-white/10 text-white' : 'text-gray-500 hover:text-gray-300 hover:bg-white/5'}`
          }
        >
          <FaCog className="text-lg flex-shrink-0" />
          {!collapsed && <span className="text-sm">Settings</span>}
        </NavLink>

        {!collapsed && (
          <div className="mt-3 px-2 py-2 rounded-lg bg-void-800/60 border border-white/5">
            <div className="flex items-center gap-2 text-[10px] text-gray-500 uppercase tracking-wider">
              <FaSatellite className="text-neon-cyan/60" />
              <span>Model v1.0 · Ensemble</span>
            </div>
            <div className="mt-1 text-[10px] text-gray-600">
              CNN · RNN · RF · PINN
            </div>
          </div>
        )}
      </div>
    </aside>
  );
};

export default Sidebar;
