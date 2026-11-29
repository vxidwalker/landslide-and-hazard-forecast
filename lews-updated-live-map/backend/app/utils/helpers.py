"""
Small shared helpers.

`risk_level` / `risk_color` are THE backend implementation of the 5-tier scale in
config.RISK_BANDS. Everything that labels a score — PredictionService,
/geo/live-context, the alert pipeline — goes through here, so a score can never
read CRITICAL in one panel and HIGH in another (it used to: three separate
thresholds lived in prediction.py, routes.py and model_training.py).
"""
from math import atan2, cos, radians, sin, sqrt
from typing import Optional

from ..core.config import config


def validate_coordinates(lat: float, lon: float) -> bool:
    """True when (lat, lon) is a usable WGS-84 pair (rejects NaN)."""
    try:
        lat = float(lat)
        lon = float(lon)
    except (TypeError, ValueError):
        return False
    # NaN fails every comparison, so this also rejects NaN.
    return -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0


def calculate_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in km."""
    R = 6371.0
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    return 2.0 * R * atan2(sqrt(a), sqrt(1.0 - a))


def to_score_100(value: Optional[float]) -> float:
    """
    Normalise a 0-1 probability to the 0-100 scale.

    Callers must pass a probability; a value above 1 is assumed to already be on
    the 0-100 scale. (The old frontend helper guessed with `n <= 1`, which read a
    genuine score of 1/100 as 100%.)
    """
    try:
        v = float(value)
    except (TypeError, ValueError):
        return 0.0
    if v != v:          # NaN
        return 0.0
    return v * 100.0 if v <= 1.0 else v


def risk_level(score: Optional[float]) -> str:
    """Level name for a 0-1 probability (or a 0-100 score)."""
    s = to_score_100(score)
    for ceiling, name, _hex in config.RISK_BANDS:
        if s <= ceiling:
            return name
    return config.RISK_BANDS[-1][1]


def risk_color(level_or_score) -> str:
    """Hex colour for a level name or a score."""
    if isinstance(level_or_score, str):
        target = level_or_score.strip().upper()
        # Legacy names that predate the 5-tier scale.
        target = {'MEDIUM': 'MODERATE', 'SAFE': 'LOW'}.get(target, target)
        for _ceiling, name, hex_ in config.RISK_BANDS:
            if name == target:
                return hex_
        return '#9ca3af'          # UNKNOWN
    return risk_color(risk_level(level_or_score))


def risk_bands_payload() -> list:
    """The band table, for /models/status and the frontend to mirror."""
    return [
        {'max': ceiling, 'level': name, 'hex': hex_}
        for ceiling, name, hex_ in config.RISK_BANDS
    ]


# Backwards-compatible alias (old name, now consistent with RISK_BANDS).
def generate_risk_color(level: Optional[str]) -> str:
    return risk_color(level or 'UNKNOWN')
