import React, { useState, useEffect, useMemo } from 'react';
import { FaBars, FaBell, FaSatelliteDish } from 'react-icons/fa';

const IST = 'Asia/Kolkata';

const Navbar = ({ onToggleSidebar, wsStatus, alertCount = 0 }) => {
  const [now, setNow] = useState(new Date());

  useEffect(() => {
    const t = setInterval(() => setNow(new Date()), 1000);
    return () => clearInterval(t);
  }, []);

  const [timeFmt, dateFmt] = useMemo(() => [
    new Intl.DateTimeFormat('en-GB', {
      timeZone: IST, hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false,
    }),
    new Intl.DateTimeFormat('en-GB', {
      timeZone: IST, day: '2-digit', month: 'short', year: 'numeric',
    }),
  ], []);

  const istTime = timeFmt.format(now);
  const istDate = dateFmt.format(now);

  const statusLabel = {
    online: 'LIVE',
    offline: 'OFFLINE',
    connecting: 'SYNCING',
  };

  return (
    <header className="h-16 flex items-center justify-between px-4 md:px-6
                       bg-void-900/80 backdrop-blur-xl border-b border-white/5 sticky top-0 z-30">
      <div className="flex items-center gap-4">
        <button
          onClick={onToggleSidebar}
          className="p-2 rounded-lg text-gray-400 hover:text-neon-cyan hover:bg-white/5 transition-colors"
        >
          <FaBars size={18} />
        </button>

        <div className="hidden md:flex items-center gap-2 text-xs text-gray-500 font-mono">
          <FaSatelliteDish className="text-neon-cyan/60" />
          <span>NORTH EASTERN REGION · INDIA</span>
        </div>
      </div>

      {/* The centre search box was removed. It had no state, no handler and no
          results list — typing into it did nothing, which is worse than not
          offering it. District search already exists on the Globe page. */}

      <div className="flex items-center gap-3 md:gap-5">
        {/* Live clock, in Asia/Kolkata.
            This used to call date-fns `format()`, which renders in the BROWSER's
            timezone, and then label the result "IST" unconditionally — so an
            operator anywhere outside India saw their own local time presented as
            Indian Standard Time on a system that coordinates Indian field
            response. Intl does the conversion properly. */}
        <div className="hidden sm:block text-right">
          <div className="text-xs font-mono text-gray-300">{istTime}</div>
          <div className="text-[10px] text-gray-600 uppercase tracking-wider">
            {istDate} · IST
          </div>
        </div>

        {/* Connection status */}
        <div className="flex items-center gap-2 px-3 py-1.5 rounded-full bg-void-800/80 border border-white/5">
          <span className={`status-dot ${wsStatus}`} />
          <span className="text-[10px] font-mono uppercase tracking-wider text-gray-400">
            {statusLabel[wsStatus] || '—'}
          </span>
        </div>

        {/* Alerts */}
        <button className="relative p-2 rounded-lg text-gray-400 hover:text-neon-amber hover:bg-white/5 transition-colors">
          <FaBell size={16} />
          {alertCount > 0 && (
            <span className="absolute -top-0.5 -right-0.5 w-4 h-4 rounded-full bg-neon-red text-[10px]
                             font-bold flex items-center justify-center text-white shadow-neon-red">
              {alertCount > 9 ? '9+' : alertCount}
            </span>
          )}
        </button>
      </div>
    </header>
  );
};

export default Navbar;
