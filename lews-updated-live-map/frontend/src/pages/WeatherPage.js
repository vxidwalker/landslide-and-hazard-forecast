import React, { useState, useEffect, useCallback } from 'react';
import { motion } from 'framer-motion';
import {
  FaCloudSunRain, FaTint, FaWind, FaTemperatureHigh,
  FaCloudShowersHeavy, FaSun, FaCloud, FaBolt, FaExclamationTriangle
} from 'react-icons/fa';
import { getCurrentWeather, getWeatherForecast, getRegions } from '../services/api';
import { NER_CENTER, fmt } from '../utils/helpers';

const iconMap = {
  rain: FaCloudShowersHeavy,
  storm: FaBolt,
  cloud: FaCloud,
  sun: FaSun,
};

const WeatherPage = () => {
  const [weather, setWeather] = useState(null);
  const [forecast, setForecast] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  // The page was hardwired to Guwahati via the default args of the two API
  // helpers, on a system that covers eight states.
  const [places, setPlaces] = useState([]);
  const [place, setPlace] = useState({
    name: 'Guwahati', lat: NER_CENTER.lat, lon: NER_CENTER.lon,
  });

  useEffect(() => {
    getRegions()
      .then((r) => {
        const list = (r.states || []).flatMap((s) =>
          (s.districts || [])
            .filter((d) => Number.isFinite(d.lat) && Number.isFinite(d.lon))
            .map((d) => ({ name: `${d.name}, ${s.name}`, lat: d.lat, lon: d.lon })));
        setPlaces(list);
        if (list.length) setPlace(list.find((p) => p.name.startsWith('Kamrup')) || list[0]);
      })
      .catch(() => { /* the default location still works */ });
  }, []);

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const [w, f] = await Promise.all([
        getCurrentWeather(place.lat, place.lon),
        getWeatherForecast(place.lat, place.lon),
      ]);
      setWeather(w);
      setForecast(f);
      setError(null);
    } catch (e) {
      // There was no .catch() here at all — a failed fetch produced an unhandled
      // rejection and the page rendered em-dashes as if that were the weather.
      setError(e.message || 'Could not load weather');
      setWeather(null);
      setForecast([]);
    } finally {
      setLoading(false);
    }
  }, [place]);

  useEffect(() => { load(); }, [load]);

  if (loading) {
    return (
      <div className="flex items-center justify-center h-[50vh]">
        <div className="w-10 h-10 border-2 border-neon-cyan/30 border-t-neon-cyan rounded-full animate-spin" />
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <motion.div initial={{ opacity: 0, y: -8 }} animate={{ opacity: 1, y: 0 }}>
        <div className="flex items-center gap-2 mb-1">
          <FaCloudSunRain className="text-neon-cyan" />
          <span className="section-title">Atmospheric Intelligence</span>
        </div>
        <h1 className="font-display text-2xl font-bold tracking-wide">Weather Intel</h1>
        <p className="text-sm text-gray-500 mt-1">
          Open-Meteo (primary) · Rainfall is a primary landslide trigger
        </p>
      </motion.div>

      {places.length > 0 && (
        <select
          value={place.name}
          onChange={(e) => {
            const p = places.find((x) => x.name === e.target.value);
            if (p) setPlace(p);
          }}
          className="input-field text-sm max-w-xs"
        >
          {places.map((p) => <option key={p.name} value={p.name}>{p.name}</option>)}
        </select>
      )}

      {error && (
        <div className="glass-panel px-4 py-3 border border-neon-red/40 bg-neon-red/5 flex items-center gap-2">
          <FaExclamationTriangle className="text-neon-red shrink-0" />
          <span className="text-sm text-gray-200">{error}</span>
        </div>
      )}

      {/* Current conditions */}
      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-4">
        <div className="glass-panel p-5 md:col-span-2 relative overflow-hidden">
          <div className="absolute top-0 right-0 w-40 h-40 bg-neon-cyan/5 rounded-full blur-3xl -translate-y-1/2 translate-x-1/3" />
          <p className="section-title mb-2">Current Conditions</p>
          {/* No "Guwahati, Assam" fallback label: it showed a place name for
              data that had failed to load or was for somewhere else entirely. */}
          <p className="text-lg text-gray-300 mb-1">{place.name}</p>
          <div className="flex items-end gap-4 mt-4">
            <span className="font-display text-5xl font-bold text-white">
              {fmt(weather?.temp, 1)}°
            </span>
            <div className="pb-1">
              <p className="text-neon-cyan font-medium">{weather?.condition || '—'}</p>
              {/* "Feels like" removed — it was aliased to the dry-bulb
                  temperature, so it printed the same number under a label that
                  implies an apparent-temperature calculation. */}
              <p className="text-xs text-gray-500">
                24h rainfall {fmt(weather?.rainfall_24h, 1)} mm
              </p>
            </div>
          </div>
          {weather?.source && (
            <p className="text-[10px] font-mono text-gray-600 mt-3">source: {weather.source}</p>
          )}
        </div>

        <div className="glass-card p-5 flex flex-col justify-between">
          <div className="flex items-center gap-2 text-gray-500 text-xs uppercase tracking-wider">
            <FaTint className="text-neon-cyan" /> Humidity
          </div>
          <p className="font-display text-3xl font-bold mt-3">{fmt(weather?.humidity, 0)}%</p>
        </div>

        <div className="glass-card p-5 flex flex-col justify-between">
          <div className="flex items-center gap-2 text-gray-500 text-xs uppercase tracking-wider">
            <FaCloudShowersHeavy className="text-neon-cyan" /> Rainfall (now)
          </div>
          <p className="font-display text-3xl font-bold mt-3">
            {fmt(weather?.rainfall, 1)} <span className="text-lg text-gray-500">mm</span>
          </p>
        </div>

        <div className="glass-card p-5 flex flex-col justify-between">
          <div className="flex items-center gap-2 text-gray-500 text-xs uppercase tracking-wider">
            <FaWind className="text-neon-cyan" /> Wind
          </div>
          <p className="font-display text-3xl font-bold mt-3">
            {fmt(weather?.wind_speed_kmh, 1)} <span className="text-lg text-gray-500">km/h</span>
          </p>
        </div>

        <div className="glass-card p-5 flex flex-col justify-between">
          <div className="flex items-center gap-2 text-gray-500 text-xs uppercase tracking-wider">
            <FaTemperatureHigh className="text-neon-cyan" /> Pressure
          </div>
          <p className="font-display text-3xl font-bold mt-3">
            {fmt(weather?.pressure, 0)} <span className="text-lg text-gray-500">hPa</span>
          </p>
        </div>
      </div>

      {/* 7-day forecast */}
      <div className="glass-panel p-5">
        <h3 className="font-display text-xs uppercase tracking-widest text-white mb-5">7-Day Forecast</h3>
        {forecast.length === 0 ? (
          <p className="text-xs text-gray-600 text-center py-6">No forecast available.</p>
        ) : (
          <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-7 gap-3">
            {forecast.map((d, i) => {
              const Icon = iconMap[d.icon] || FaCloud;
              return (
                <motion.div
                  /* Keyed by date: `key={d.day}` used weekday names, which
                     collide as soon as the horizon exceeds 7 days. */
                  key={d.key}
                  initial={{ opacity: 0, y: 12 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ delay: i * 0.05 }}
                  className="glass-card p-4 text-center hover:border-neon-cyan/30"
                >
                  <p className="text-xs font-mono text-gray-500 mb-2">{d.day}</p>
                  <Icon className={`mx-auto text-2xl mb-2 ${d.precip_mm > 20 ? 'text-neon-cyan' : 'text-gray-400'}`} />
                  <p className="text-sm font-medium">{fmt(d.high, 0)}° / {fmt(d.low, 0)}°</p>
                  {/* Millimetres, the unit the provider returns. This used to
                      print `mm * 3` with a "%" suffix as if it were a
                      probability of precipitation. */}
                  <p className="text-[11px] text-neon-cyan mt-1 font-mono">
                    {fmt(d.precip_mm, 1)} mm
                  </p>
                </motion.div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
};

export default WeatherPage;
