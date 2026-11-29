"""
Backend API tests.

These cover the behaviours that were actually broken, not just that the server
boots: coordinate validation, the single risk scale, alert honesty, settings
persistence and the weather-window maths.

Run with:  py -3.13 -m pytest tests/ -v
"""
import asyncio
import json
import os
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

BACKEND = Path(__file__).resolve().parent.parent.parent / 'backend'
sys.path.insert(0, str(BACKEND))

# Before the app (and its .env) loads: keep the suite off the real alert log,
# settings and field reports, and out of Twilio entirely. It used to write
# "pytest ..." alerts into the live dashboard and hit the real SMS API on every
# run. load_dotenv() does not override variables that are already set.
_SANDBOX = Path(tempfile.mkdtemp(prefix="lews-tests-"))
os.environ.update({
    "ALERT_LOG_PATH": str(_SANDBOX / "alert_log.json"),
    "SETTINGS_PATH": str(_SANDBOX / "settings.json"),
    "FIELD_REPORTS_PATH": str(_SANDBOX / "field_reports.json"),
    "TWILIO_ACCOUNT_SID": "",
    "RISK_GRID_AUTO_REFRESH": "false",
})

from app.core.config import config            # noqa: E402
from app.main import app                      # noqa: E402
from app.services.regions import region_index  # noqa: E402
from app.services.temporal_features import compute_temporal_features  # noqa: E402
from app.services.weather import WeatherService  # noqa: E402
from app.utils.helpers import risk_level, validate_coordinates  # noqa: E402

client = TestClient(app)


# --------------------------------------------------------------------- basics
def test_root():
    r = client.get("/")
    assert r.status_code == 200
    assert r.json()["status"] == "running"


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "healthy"
    assert "model_loaded" in body


# ------------------------------------------------------------- risk band scale
@pytest.mark.parametrize("score,expected", [
    (0.0, "LOW"), (0.40, "LOW"), (0.41, "MODERATE"), (0.60, "MODERATE"),
    (0.61, "HIGH"), (0.89, "HIGH"), (0.90, "SEVERE"), (0.95, "SEVERE"),
    (0.96, "CRITICAL"), (1.0, "CRITICAL"),
])
def test_risk_level_scale(score, expected):
    assert risk_level(score) == expected


def test_risk_scale_is_shared_by_live_context():
    """
    /geo/live-context used to carry its own 0.70/0.45/0.25 thresholds, so a 0.72
    cell read CRITICAL there and HIGH in the predict panel.
    """
    r = client.get("/api/v1/geo/live-context", params={"lat": 25.58, "lon": 91.88})
    assert r.status_code == 200
    risk = r.json()["data"]["risk"]
    if risk.get("risk_score") is not None:
        assert risk["risk_level"] == risk_level(risk["risk_score"])


COVERED_STATES = {
    'Arunachal Pradesh', 'Assam', 'Manipur', 'Meghalaya', 'Mizoram',
    'Nagaland', 'Sikkim', 'Tripura', 'West Bengal Hills',
}


KINDS = ("riskiest", "moderate", "safest")


def test_map_pins_are_each_districts_live_points():
    """
    The pins used to be the recorded landslide inventory's lat/longs — places a
    slide happened in 2007-2017. They are now each district's riskiest,
    moderate and safest point from a live scan of every lat/long in it.
    """
    r = client.get("/api/v1/predict/high-risk-areas")
    assert r.status_code == 200
    areas = r.json()["data"]["areas"]
    assert areas, "no pins — run a scan: python backend/scripts/07_refresh_live_risk.py"
    assert all(a["source"] == "district_live" and a["kind"] in KINDS for a in areas)
    assert all(a["state"] in COVERED_STATES and a["district"] for a in areas)
    per = {}
    for a in areas:
        per.setdefault((a["state"], a["district"]), set()).add(a["kind"])
    assert all(k == set(KINDS) for k in per.values())
    # every pin is a live, timestamped score
    assert all(a["probability"] is not None and a["as_of"] for a in areas)
    probs = [a["probability"] for a in areas]
    assert probs == sorted(probs, reverse=True)
    summary = client.get("/api/v1/dashboard/summary").json()["data"]
    assert summary["monitored_points"] > 200_000


def test_every_district_is_scanned_in_full():
    doc = json.loads(Path(config.NER_DISTRICTS_PATH).read_text(encoding="utf-8"))
    expected = {f"{s['name']}::{d['name']}" for s in doc["states"] for d in s["districts"]}
    data = client.get("/api/v1/districts/live").json()["data"]
    assert data["available"]
    assert data["refresh_s"] == config.DISTRICT_REFRESH_S and data["next_scan_at"]
    got = {d["key"]: d for d in data["districts"]}
    assert set(got) == expected
    # a block whose live read failed on the very first scan has no score yet
    assert sum(d["n_scored"] for d in got.values()) >= 0.95 * sum(d["n_points"] for d in got.values())
    for d in got.values():
        h = d["hotspots"]
        assert d["n_points"] >= 100 and 0 < d["n_scored"] <= d["n_points"]
        assert h["riskiest"]["score"] >= h["moderate"]["score"] >= h["safest"]["score"]
        assert h["riskiest"]["score"] == d["stats"]["max"] and h["safest"]["score"] == d["stats"]["min"]
        assert d["level"] == risk_level(h["riskiest"]["score"])
        assert isinstance(d["stale"], bool) and all(isinstance(x["stale"], bool) for x in h.values())


def test_hotspots_are_the_extremes_of_every_point_in_the_district():
    pts = client.get("/api/v1/districts/live/points",
                     params={"state": "Sikkim", "district": "Gangtok"}).json()["data"]
    scores = [s for s in pts["score"] if s is not None]
    assert pts["count"] == len(pts["lat"]) == len(scores) > 100
    d = next(x for x in client.get("/api/v1/districts/live", params={"state": "Sikkim"}).json()["data"]["districts"]
             if x["district"] == "Gangtok")
    assert d["hotspots"]["riskiest"]["score"] == pytest.approx(max(scores), abs=1e-4)
    assert d["hotspots"]["safest"]["score"] == pytest.approx(min(scores), abs=1e-4)
    i = scores.index(max(scores))
    assert (d["hotspots"]["riskiest"]["lat"], d["hotspots"]["riskiest"]["lon"]) == \
        pytest.approx((pts["lat"][i], pts["lon"][i]), abs=1e-4)


def test_district_endpoints_reject_unknowns():
    assert client.get("/api/v1/districts/live", params={"state": "Atlantis"}).status_code == 404
    assert client.post("/api/v1/districts/live/refresh", params={"state": "Atlantis"}).status_code == 404
    assert client.get("/api/v1/districts/live/points",
                      params={"state": "Sikkim", "district": "Atlantis"}).status_code == 404


def test_freshness_and_scan_schedule():
    from app.services.district_monitor import due_in_s, freshness
    now = 1_800_000_000.0
    iso = lambda t: datetime.fromtimestamp(t, timezone.utc).isoformat()  # noqa: E731
    assert freshness(iso(now - 600), now)["stale"] is False
    assert freshness(iso(now - config.DISTRICT_STALE_AFTER_S - 1), now)["stale"] is True
    assert freshness(None, now)["stale"] is True
    assert due_in_s(None, 7200, now) == 0                                  # never scanned: now
    assert due_in_s(iso(now - 1800), 7200, now) == pytest.approx(5400)     # 30 min ago: 1.5 h left
    assert due_in_s(iso(now - 9000), 7200, now) < 0                        # overdue


def test_scan_tracks_how_each_point_changed():
    """Between scans the riskiest/moderate points move with the scores, and say so."""
    import time
    import numpy as np
    from app.services.district_monitor import DistrictMonitor, Grid
    lat = np.array([27.0, 27.01, 27.02, 27.1, 27.2])
    g = Grid("sig", [{"key": "S::D", "state": "S", "district": "D", "hq": "H", "lat": 27.0, "lon": 88.0}],
             lat, np.full(5, 88.0), np.full(5, 20.0, np.float32), np.full(5, 1000.0, np.float32),
             np.zeros(5, np.int16), np.array([True, False, False, False, False]))
    now = time.time()

    def scores(vals, at=None):
        return {"score": np.array(vals, np.float32), "at": np.array(at or [int(now)] * 5, np.int64),
                "rain24": np.zeros(5, np.float32), "rain7d": np.zeros(5, np.float32)}

    mon = DistrictMonitor(None)
    first = mon._summarise(g, 0, scores([.3, .5, .7, .4, .2]), np.ones(5, bool), now, None)
    h = first["hotspots"]
    assert (h["riskiest"]["lat"], h["moderate"]["lat"], h["safest"]["lat"]) == (27.02, 27.1, 27.2)
    assert h["riskiest"]["delta"] is None                       # nothing to compare with yet

    second = mon._summarise(g, 0, scores([.3, .5, .6, .8, .2]), np.ones(5, bool), now + 7200, first)
    h = second["hotspots"]
    assert h["riskiest"]["lat"] == 27.1 and h["riskiest"]["delta"] == pytest.approx(0.1, abs=1e-3)
    assert h["riskiest"]["moved_km"] == pytest.approx(8.9, abs=0.1)
    assert h["moderate"]["lat"] == 27.01                        # median moved from .4 to .5
    assert h["safest"]["moved_km"] == 0 and h["safest"]["delta"] == 0
    assert len(second["history"]) == 2

    # a point whose block hasn't had a live read for longer than the stale
    # window can't stand in as the riskiest while fresh scores exist
    old = int(now - config.DISTRICT_STALE_AFTER_S - 60)
    third = mon._summarise(g, 0, scores([.3, .5, .9, .4, .2], [int(now), int(now), old, int(now), int(now)]),
                           np.ones(5, bool), now, None)
    assert third["hotspots"]["riskiest"]["lat"] == 27.01


class _Resp:
    def __init__(self, payload, status=200):
        self.status_code, self._p = status, payload

    def json(self):
        return self._p


def test_one_weather_request_fills_current_and_window(monkeypatch):
    """A scan block used to cost two Open-Meteo calls; the prefetch is one."""
    from app.services import weather as wmod
    ws = wmod.WeatherService()
    today = datetime.now(timezone.utc).date()
    days = [(today - timedelta(days=k)).isoformat() for k in range(7, -2, -1)]
    hours = [(datetime.now(timezone.utc) - timedelta(hours=h)).strftime("%Y-%m-%dT%H:00") for h in range(30, -1, -1)]
    payload = {
        "current": {"temperature_2m": 20, "relative_humidity_2m": 80, "precipitation": 0.4, "weather_code": 61,
                    "wind_speed_10m": 5, "pressure_msl": 1008, "time": "t"},
        "hourly": {"time": hours, "precipitation": [1.0] * len(hours)},
        "daily": {"time": days, "precipitation_sum": [2.0] * len(days), "temperature_2m_max": [25] * len(days),
                  "temperature_2m_min": [15] * len(days), "soil_moisture_0_to_7cm_mean": [0.3] * len(days),
                  "soil_moisture_7_to_28cm_mean": [0.31] * len(days)},
    }
    calls = []
    monkeypatch.setattr(wmod.requests, "get", lambda *a, **k: calls.append(k) or _Resp(payload))
    assert ws.prefetch_live(27.3, 88.6, 7)
    cur = ws.get_current_weather(27.3, 88.6)
    win = ws.get_historical_window(27.3, 88.6, today.isoformat(), days=7)
    assert len(calls) == 1
    assert cur["source"] == "open-meteo" and 23.0 <= cur["rainfall_24h"] <= 25.0
    assert [r["date"] for r in win] == days[1:8]


def test_one_usgs_query_fills_every_block(monkeypatch):
    """Seismic input for a scan: one regional query instead of one per block."""
    from app.services import seismic as smod
    ss = smod.SeismicService()
    quakes = {"features": [
        {"properties": {"mag": 4.1, "time": 1}, "geometry": {"coordinates": [88.6, 27.4, 10]}},   # near A
        {"properties": {"mag": 3.0, "time": 2}, "geometry": {"coordinates": [94.0, 26.0, 10]}},   # near B only
    ]}
    calls = []
    monkeypatch.setattr(smod.requests, "get", lambda *a, **k: calls.append(k) or _Resp(quakes))
    a, b = (27.3, 88.6), (25.9, 94.1)
    assert ss.prefetch_points([a, b], "2026-09-26")
    ra, rb = ss.get_activity(*a, "2026-09-26"), ss.get_activity(*b, "2026-09-26")
    assert len(calls) == 1
    assert (ra["count"], ra["max_magnitude"]) == (1, 4.1)
    assert (rb["count"], rb["max_magnitude"]) == (1, 3.0)


# ------------------------------------------------------------------ alert mode
ALERT_KEY = "Sikkim::Testdist"


def _alert_mode(risks, state_map):
    """Feed one district's freshly scored points through alert mode."""
    from app.api.routes import district_monitor
    peak = {"kind": "riskiest", "state": "Sikkim", "district": "Testdist", "lat": 27.0, "lon": 88.5,
            "score": max(risks), "slope_deg": 30.0, "elevation_m": 1500, "rain_24h": 80.0, "rain_7d": 300.0}
    n_alert = sum(r > 0.89 for r in risks)
    return asyncio.run(district_monitor._alert_mode({ALERT_KEY: peak}, {ALERT_KEY: (len(risks), n_alert)},
                                                    state_map))


def test_alert_mode_raises_once_escalates_and_clears():
    before = len(client.get("/api/v1/alerts").json()["data"])
    state = {}
    out = _alert_mode([0.30, 0.92], state)                 # one site SEVERE
    assert out["raised"] == [ALERT_KEY]
    assert state[ALERT_KEY]["active"] and state[ALERT_KEY]["level"] == "SEVERE"
    assert out["dispatch"]["attempted"] is True and out["dispatch"]["mode"] == "mock"
    assert _alert_mode([0.93], state)["raised"] == []      # same level, inside the repeat window
    out = _alert_mode([0.97], state)                       # escalation re-alerts
    assert out["raised"] == [ALERT_KEY] and state[ALERT_KEY]["level"] == "CRITICAL"
    out = _alert_mode([0.50], state)                       # back below the alert bands
    assert out["cleared"] == [ALERT_KEY] and not state[ALERT_KEY]["active"]

    alerts = client.get("/api/v1/alerts").json()["data"]
    new = alerts[:len(alerts) - before]
    assert [a["level"] for a in new] == ["CRITICAL", "SEVERE"]
    assert all(a["source"] == "district_live" and a["district"] == "Testdist" for a in new)


def test_alert_mode_repeats_after_the_interval():
    old = "2026-01-01T00:00:00+00:00"
    state = {ALERT_KEY: {"active": True, "level": "SEVERE", "since": old, "last_alert_at": old}}
    assert _alert_mode([0.91], state)["raised"] == [ALERT_KEY]
    assert state[ALERT_KEY]["since"] == old                # same episode, not a new one


def test_alert_mode_respects_the_auto_alert_setting():
    client.patch("/api/v1/settings", json={"auto_alerts": False})
    try:
        out = _alert_mode([0.99], {})
        assert out["raised"] == [ALERT_KEY]                # still logged and shown…
        assert out["dispatch"]["attempted"] is False       # …but no phone dispatch
        assert out["dispatch"]["mode"] == "disabled"
    finally:
        client.patch("/api/v1/settings", json={"auto_alerts": True})


@pytest.mark.parametrize("lat,lon,state", [
    (25.58, 91.88, "Meghalaya"),
    (27.04, 88.26, "West Bengal Hills"),
    (22.57, 88.36, None),   # Kolkata
    (25.62, 96.30, None),   # Hpakant, Myanmar — "Arunachal Pradesh" in the CSV
    (22.35, 91.78, None),   # Chittagong, Bangladesh
])
def test_region_lookup_uses_real_boundaries(lat, lon, state):
    assert region_index().locate(lat, lon)["state"] == state


def test_live_context_does_not_invent_a_state_outside_the_region():
    # Kolkata came back as "Agartala, Tripura" — the nearest of 12 hardcoded
    # towns, with no distance limit.
    r = client.get("/api/v1/geo/live-context", params={"lat": 22.57, "lon": 88.36})
    loc = r.json()["data"]["location"]
    assert loc["state"] is None
    assert loc["in_ner_bounds"] is False
    assert loc["distance_to_town_km"] > 200


def test_models_status_serves_the_band_table():
    r = client.get("/api/v1/models/risk-bands")
    assert r.status_code == 200
    bands = r.json()["data"]["bands"]
    assert [b["level"] for b in bands] == \
        ["LOW", "MODERATE", "HIGH", "SEVERE", "CRITICAL"]


# ------------------------------------------------------------------ validation
@pytest.mark.parametrize("payload", [
    {"latitude": 91.0, "longitude": 0.0},
    {"latitude": 0.0, "longitude": 181.0},
    {"latitude": "not-a-number", "longitude": 0.0},
])
def test_predict_rejects_bad_coordinates(payload):
    assert client.post("/api/v1/predict/location", json=payload).status_code == 422


def test_validate_coordinates_rejects_nan():
    assert validate_coordinates(25.0, 91.0) is True
    assert validate_coordinates(float("nan"), 91.0) is False
    assert validate_coordinates(None, 91.0) is False


def test_district_surface_rejects_absurd_radius():
    r = client.post("/api/v1/predict/district-surface",
                    json={"latitude": 25.5, "longitude": 91.8,
                          "radius_km": 500, "spacing_m": 100})
    assert r.status_code == 422


# ----------------------------------------------------------------- 24h rainfall
def test_observed_rain_24h_ignores_future_hours():
    """
    `rainfall_24h` must sum only hours that have already happened. It used to be
    `sum(precipitation[-24:])` over a past_days=1/forecast_days=1 response, whose
    last 24 entries are *today* — mostly forecast.
    """
    from datetime import datetime, timedelta, timezone
    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    times, values = [], []
    for offset in range(-30, 7):                    # 30 h past .. 6 h future
        times.append((now + timedelta(hours=offset)).strftime("%Y-%m-%dT%H:%M"))
        values.append(1.0)
    total = WeatherService._observed_rain_24h({"time": times, "precipitation": values})
    # 24 past hours at 1 mm; the 6 future hours and the 6 hours older than the
    # window must be excluded.
    assert 24.0 <= total <= 26.0


def test_observed_rain_24h_handles_empty():
    assert WeatherService._observed_rain_24h({}) == 0.0
    assert WeatherService._observed_rain_24h({"time": [], "precipitation": []}) == 0.0


# ------------------------------------------------------- temporal feature maths
def test_zero_rainfall_stays_zero():
    """A dry window must report 0 mm, not a humidity-derived substitute."""
    history = [{"date": f"2026-09-{d:02d}", "precipitation": 0.0,
                "temp_max": 30.0, "temp_min": 20.0, "soil_moisture": 0.20}
               for d in range(1, 8)]
    feats = compute_temporal_features(history, {"available": True, "count": 0,
                                                "max_magnitude": 0.0})
    assert feats["rainfall_7d_sum"] == 0.0
    assert feats["rainfall_trend"] == 0.0


def test_unavailable_seismic_is_not_reported_as_quiet():
    """A failed USGS query and a genuinely quiet month must be distinguishable."""
    history = [{"date": "2026-09-01", "precipitation": 1.0, "soil_moisture": 0.2}]
    failed = compute_temporal_features(history, {"available": False})
    quiet = compute_temporal_features(history, {"available": True, "count": 0,
                                                "max_magnitude": 0.0})
    assert failed["earthquake_available"] is False
    assert quiet["earthquake_available"] is True


def test_soil_trend_uses_aligned_days():
    """
    The trend must span the real day gap. Filtering the Nones out first and then
    taking soil[-1] - soil[0] silently measured whatever interior stretch
    happened to have data.
    """
    history = [
        {"date": "2026-09-01", "precipitation": 0.0, "soil_moisture": None},
        {"date": "2026-09-02", "precipitation": 0.0, "soil_moisture": 0.20},
        {"date": "2026-09-03", "precipitation": 0.0, "soil_moisture": None},
        {"date": "2026-09-04", "precipitation": 0.0, "soil_moisture": 0.26},
    ]
    feats = compute_temporal_features(history, None)
    assert feats["soil_trend_span_days"] == 2
    assert feats["soil_moisture_now"] == pytest.approx(0.26)


# ----------------------------------------------------------------- alert honesty
def test_alert_status_does_not_leak_the_phone_number():
    body = client.get("/api/v1/alerts/status").json()["data"]
    if body.get("to"):
        assert body["to"].startswith("*")
    assert "cooldown_s" in body


def test_trigger_alert_reports_real_outcome():
    """
    `sent` must reflect whether a channel actually succeeded. The UI used to
    report success unconditionally.
    """
    r = client.post("/api/v1/alerts/trigger", json={
        "message": "pytest synthetic alert", "risk_level": "LOW",
        "include_call": False, "include_sms": False, "location": "test",
    })
    assert r.status_code == 200
    data = r.json()["data"]
    assert isinstance(data["sent"], bool)
    if data["mode"] == "mock":
        assert data["sent"] is False       # mock mode delivers nothing


def test_suite_is_sandboxed():
    from app.services.alerts import alert_service
    assert alert_service.mode == "mock"
    assert Path(config.ALERT_LOG_PATH).parent == _SANDBOX


def test_include_sms_false_sends_no_sms():
    """The flag was accepted by the API but never passed down: SMS always went out."""
    from app.services.alerts import alert_service
    alert_service.initialized, alert_service.client = True, _NoNetworkTwilio()
    try:
        result = alert_service._send_blocking("x", "LOW", include_call=False, include_sms=False)
    finally:
        alert_service.initialized, alert_service.client = False, None
    assert result["sms"]["attempted"] is False
    assert result["voice"]["attempted"] is False
    assert result["success"] is False


class _NoNetworkTwilio:
    """Fails the test if anything tries to place a call or send an SMS."""
    class _Refuse:
        def create(self, **_):
            raise AssertionError("tried to reach Twilio")
    calls = _Refuse()
    messages = _Refuse()


def test_alert_roundtrip_and_acknowledge():
    client.post("/api/v1/alerts/trigger", json={
        "message": "pytest ack target", "risk_level": "LOW",
        "include_call": False, "include_sms": False, "location": "test",
    })
    alerts = client.get("/api/v1/alerts").json()["data"]
    assert alerts, "alert log should not be empty after a dispatch"
    target = alerts[0]
    assert target["timestamp"], "alerts must carry a real timestamp, not 'just now'"
    acked = client.post(f"/api/v1/alerts/{target['id']}/acknowledge")
    assert acked.status_code == 200
    assert acked.json()["data"]["status"] == "acknowledged"


def test_acknowledge_unknown_alert_is_404():
    assert client.post("/api/v1/alerts/does-not-exist/acknowledge").status_code == 404


# ---------------------------------------------------------------- settings/reports
def test_settings_persist():
    original = client.get("/api/v1/settings").json()["data"]
    patched = client.patch("/api/v1/settings", json={"refresh_interval_s": 120})
    assert patched.status_code == 200
    assert patched.json()["data"]["refresh_interval_s"] == 120
    assert client.get("/api/v1/settings").json()["data"]["refresh_interval_s"] == 120
    client.patch("/api/v1/settings",
                 json={"refresh_interval_s": original.get("refresh_interval_s", 60)})


def test_settings_rejects_out_of_range():
    assert client.patch("/api/v1/settings",
                        json={"high_risk_threshold": 5.0}).status_code == 422


def test_field_report_is_persisted():
    """The Reports page used to discard submissions entirely."""
    r = client.post("/api/v1/reports", json={
        "location": "pytest ridge", "description": "synthetic test observation",
        "severity": "LOW",
    })
    assert r.status_code == 200
    rid = r.json()["data"]["id"]
    listed = client.get("/api/v1/reports").json()["data"]
    assert any(x["id"] == rid for x in listed)


# ------------------------------------------------------------------- dashboard
def test_dashboard_never_invents_an_accuracy():
    """`model_accuracy` must come from metrics.json or be null — never 94.2."""
    data = client.get("/api/v1/dashboard/summary").json()["data"]
    if data["model_accuracy"] is not None:
        assert data["model_metrics_available"] is True
        metrics_path = Path(config.MODEL_METRICS_PATH)
        assert metrics_path.exists()


def test_model_metrics_endpoint_shape():
    data = client.get("/api/v1/models/metrics").json()["data"]
    assert "available" in data
    if data["available"]:
        assert "member_metrics" in data
        assert "rf_test_metrics" in data
