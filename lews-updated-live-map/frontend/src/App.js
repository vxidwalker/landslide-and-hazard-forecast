import React, { createContext, useCallback, useContext, useEffect, useMemo, useState } from 'react';
import { BrowserRouter as Router, Routes, Route } from 'react-router-dom';
import { Toaster } from 'react-hot-toast';
import toast from 'react-hot-toast';
import Sidebar from './components/Sidebar';
import Navbar from './components/Navbar';
import Dashboard from './pages/Dashboard';
import MapPage from './pages/MapPage';
import GlobePage from './pages/GlobePage';
import PredictPage from './pages/PredictPage';
import WeatherPage from './pages/WeatherPage';
import AlertsPage from './pages/AlertsPage';
import RoutingPage from './pages/RoutingPage';
import AnalyticsPage from './pages/AnalyticsPage';
import ReportsPage from './pages/ReportsPage';
import SettingsPage from './pages/SettingsPage';
import RiskDbPage from './pages/RiskDbPage';
import useWebSocket from './hooks/useWebSocket';
import { getAlerts } from './services/api';
import './App.css';

const WS_URL = process.env.REACT_APP_WEBSOCKET_URL || 'ws://localhost:8000/ws';

/**
 * Live alert state, shared by the navbar badge, the dashboard feed and the
 * alerts page. Previously each page fetched once on mount and the navbar badge
 * was the literal constant 8, so nothing on screen was actually live.
 */
const AlertsContext = createContext({ alerts: [], refresh: () => {}, lastEvent: null });
export const useAlerts = () => useContext(AlertsContext);

function App() {
  const [collapsed, setCollapsed] = useState(false);
  const [alerts, setAlerts] = useState([]);
  const { status: wsStatus, lastMessage } = useWebSocket(WS_URL);

  const refresh = useCallback(async () => {
    try {
      setAlerts(await getAlerts());
    } catch (e) {
      // Non-fatal: the badge just stays at its last known value.
      console.warn('alert refresh failed:', e.message);
    }
  }, []);

  useEffect(() => { refresh(); }, [refresh]);

  // Push updates: the socket used to be opened purely to colour a status dot,
  // and every message it delivered was discarded.
  useEffect(() => {
    if (!lastMessage || typeof lastMessage !== 'object') return;
    // alert_feed = an alert removed from / restored to the dashboard feed
    // (keeps every open tab's feed in step).
    if (lastMessage.type === 'alert' || lastMessage.type === 'alert_ack' || lastMessage.type === 'alert_feed') {
      refresh();
      if (lastMessage.type === 'alert' && lastMessage.alert) {
        toast(`${lastMessage.alert.level}: ${lastMessage.alert.title}`, { icon: '🚨' });
      }
    }
  }, [lastMessage, refresh]);

  const activeCount = useMemo(
    () => alerts.filter((a) => a.status === 'active').length,
    [alerts],
  );

  const ctx = useMemo(
    () => ({ alerts, refresh, lastEvent: lastMessage }),
    [alerts, refresh, lastMessage],
  );

  return (
    <AlertsContext.Provider value={ctx}>
    <Router>
      <div className="app-bg min-h-screen flex text-gray-100">
        <Sidebar collapsed={collapsed} onToggle={() => setCollapsed((c) => !c)} />

        <div
          className={`flex-1 flex flex-col min-h-screen transition-all duration-300
            ${collapsed ? 'ml-[72px]' : 'ml-64'}`}
        >
          <Navbar
            onToggleSidebar={() => setCollapsed((c) => !c)}
            wsStatus={wsStatus}
            alertCount={activeCount}
          />

          <main className="flex-1 overflow-auto p-4 md:p-6 relative">
            <Routes>
              <Route path="/" element={<Dashboard />} />
              <Route path="/map" element={<MapPage />} />
              <Route path="/globe" element={<GlobePage />} />
              <Route path="/predict" element={<PredictPage />} />
              <Route path="/weather" element={<WeatherPage />} />
              <Route path="/alerts" element={<AlertsPage />} />
              <Route path="/routing" element={<RoutingPage />} />
              <Route path="/analytics" element={<AnalyticsPage />} />
              <Route path="/risk-db" element={<RiskDbPage />} />
              <Route path="/reports" element={<ReportsPage />} />
              <Route path="/settings" element={<SettingsPage />} />
            </Routes>
          </main>
        </div>

        <Toaster
          position="top-right"
          toastOptions={{
            className: 'glass-panel text-sm',
            style: {
              background: 'rgba(15, 21, 37, 0.95)',
              color: '#e5e7eb',
              border: '1px solid rgba(0, 240, 255, 0.2)',
            },
            success: { iconTheme: { primary: '#00f0ff', secondary: '#0a0e1a' } },
            error: { iconTheme: { primary: '#ef4444', secondary: '#0a0e1a' } },
          }}
        />
      </div>
    </Router>
    </AlertsContext.Provider>
  );
}

export default App;
