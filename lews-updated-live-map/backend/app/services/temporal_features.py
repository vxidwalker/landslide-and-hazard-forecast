"""
Shared math for turning a rolling weather window + seismic query into the
precursor/time-series feature block. Used by BOTH the offline dataset builder
(scripts/05_build_temporal_dataset.py) and live inference (prediction.py) so
training and serving compute identical numbers from identical inputs.
"""
from typing import Dict, List, Optional

import numpy as np

QUIET_EARTHQUAKE_BASELINE = 1.5  # magnitude-scale default when no USGS event is found


def compute_temporal_features(history: List[Dict], eq: Optional[Dict] = None) -> Dict:
    """
    history: daily dicts from WeatherService.get_historical_window(), oldest -> newest
             each: {date, precipitation, temp_max, temp_min, soil_moisture, soil_moisture_deep}
    eq: SeismicService.get_activity() result, or None.

    Returns the 5 new TEMPORAL_FEATURE_COLS entries + an `earthquake_activity`
    override (real USGS magnitude in place of the constant training default),
    plus the raw daily series (for RNN sequence input / UI trend charts).

    Identical code runs offline (scripts 05/06) and at inference, so training and
    serving compute the same numbers from the same inputs.
    """
    eq = eq or {}
    n = len(history)

    rainfall = [float(d.get("precipitation") or 0.0) for d in history]
    temp_max = [d.get("temp_max") for d in history if d.get("temp_max") is not None]

    # Soil moisture, kept ALIGNED to the day index. The previous version filtered
    # the Nones out first and then took `soil[-1] - soil[0]`, so if the first and
    # last days were missing the "7-day trend" silently spanned some shorter
    # interior stretch — or 2 adjacent days.
    soil_pairs = [(i, d.get("soil_moisture")) for i, d in enumerate(history)]
    soil_pairs = [(i, v) for i, v in soil_pairs if v is not None]
    if not soil_pairs:  # fall back to the deeper layer if the surface layer is missing
        soil_pairs = [(i, d.get("soil_moisture_deep")) for i, d in enumerate(history)]
        soil_pairs = [(i, v) for i, v in soil_pairs if v is not None]

    rainfall_7d_sum = float(sum(rainfall)) if rainfall else 0.0

    rainfall_trend = 0.0
    if n >= 2 and any(rainfall):
        x = np.arange(n, dtype=float)
        rainfall_trend = float(np.polyfit(x, np.array(rainfall, dtype=float), 1)[0])

    # Per-day rate scaled back over the window, so a gappy window is not read as
    # a flat one.
    soil_moisture_trend = 0.0
    soil_trend_span_days = 0
    if len(soil_pairs) >= 2:
        i0, v0 = soil_pairs[0]
        i1, v1 = soil_pairs[-1]
        soil_trend_span_days = i1 - i0
        if soil_trend_span_days > 0:
            per_day = (float(v1) - float(v0)) / soil_trend_span_days
            # Report the change over the nominal window length, as the column
            # name ("change over the window") promises.
            soil_moisture_trend = per_day * max(1, n - 1)

    temp_spike_c = float(max(temp_max) - (sum(temp_max) / len(temp_max))) if temp_max else 0.0

    # A FAILED USGS query and a genuinely quiet month both produced
    # max_magnitude == 0 and therefore the same 1.5 baseline. They are now
    # distinguished, and the caller can see which it got via `earthquake_available`.
    eq_available = bool(eq.get("available", False))
    max_mag = float(eq.get("max_magnitude") or 0.0)
    if eq_available and max_mag > 0:
        earthquake_activity = max_mag
    else:
        # Quiet catalogue *and* unavailable catalogue both fall back to the
        # training-time baseline, but only the former is a real observation.
        earthquake_activity = QUIET_EARTHQUAKE_BASELINE
    earthquake_7d_count = int(eq.get("count") or 0) if eq_available else 0

    return {
        "rainfall_7d_sum": round(rainfall_7d_sum, 2),
        "rainfall_trend": round(rainfall_trend, 4),
        "soil_moisture_trend": round(soil_moisture_trend, 5),
        "temp_spike_c": round(temp_spike_c, 2),
        "earthquake_7d_count": earthquake_7d_count,
        "earthquake_activity": round(earthquake_activity, 2),
        "earthquake_available": eq_available,
        "soil_trend_span_days": soil_trend_span_days,
        "rainfall_series": rainfall,
        "soil_moisture_series": [float(v) for _i, v in soil_pairs],
        # Current (most recent non-null) surface soil moisture, m3/m3. Real
        # measurement — prediction.py used to derive soil saturation from
        # relative humidity even when this was available.
        "soil_moisture_now": float(soil_pairs[-1][1]) if soil_pairs else None,
    }


# NEUTRAL_TEMPORAL_DEFAULTS was removed.
#
# It supplied the zero-fill that ModelTrainer.load_data_from_csv applied to the
# precursor columns of every source without date history. Because only the
# temporal dataset had real values, `rainfall_7d_sum == 0.0` became an exact
# fingerprint of "this row came from a legacy file" — and the legacy files have
# a different class balance, so the model could read the label off the
# imputation pattern. Sources are no longer mixed across schemas, so there is
# nothing left to neutral-fill.

# ---------------------------------------------------------------------------
# Daily sequence used by the attention time-series model (TemporalAttentionNet)
# ---------------------------------------------------------------------------
DAILY_VARS = ["precipitation", "soil_moisture", "soil_moisture_deep", "temp_max", "temp_min"]
DAILY_N_FEATURES = len(DAILY_VARS)
# Per-variable fallbacks when ERA5 returns null for a day (reanalysis lag, gaps).
_DAILY_FALLBACK = {
    "precipitation": 0.0, "soil_moisture": 0.25, "soil_moisture_deep": 0.25,
    "temp_max": 25.0, "temp_min": 15.0,
}


def build_daily_sequence(history: List[Dict], days: int = 7) -> np.ndarray:
    """
    Turn the raw daily window into a fixed (days, DAILY_N_FEATURES) float32 matrix,
    oldest -> newest. Missing values are forward-filled, then back-filled, then
    fall back to a per-variable constant. Short windows are left-padded by
    repeating the earliest available day so the model always sees `days` steps.

    This is the genuine per-day sequence the Bahdanau-attention LSTM reads —
    unlike the old "reshape the flat feature vector" hack, each timestep here is
    an actual calendar day.
    """
    rows: List[List[float]] = []
    last_seen = dict(_DAILY_FALLBACK)
    for d in history[-days:]:
        row = []
        for var in DAILY_VARS:
            v = d.get(var)
            if v is None:
                v = last_seen[var]          # forward fill
            else:
                last_seen[var] = float(v)
            row.append(float(v))
        rows.append(row)

    if not rows:
        rows = [[_DAILY_FALLBACK[v] for v in DAILY_VARS]]

    while len(rows) < days:                  # left-pad with the earliest day
        rows.insert(0, list(rows[0]))

    return np.asarray(rows[-days:], dtype=np.float32)
