import asyncio
import json
import logging
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from ..core.config import config
from .weather import weather_service

logger = logging.getLogger(__name__)

# Inventory line counts and the parsed hot-spot list are derived from files that
# change only when someone re-runs the collectors, but the dashboard polls them.
# Recomputing meant re-reading a 22 MB CSV per request.
_INVENTORY_TTL_S = 900


def _read_json(path: Path, default):
    """UTF-8 JSON read that never raises. `open()` without an explicit encoding
    used the ANSI code page on Windows and blew up on non-ASCII place names."""
    try:
        if not path.exists():
            return default
        return json.loads(path.read_text(encoding='utf-8'))
    except Exception as e:  # noqa: BLE001
        logger.warning(f"Could not read {path.name}: {e}")
        return default


def _write_json_atomic(path: Path, data) -> bool:
    """Write via a temp file + replace so a crash cannot truncate the store."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + '.tmp')
        tmp.write_text(json.dumps(data, indent=2, default=str), encoding='utf-8')
        tmp.replace(path)
        return True
    except Exception as e:  # noqa: BLE001
        logger.warning(f"Could not write {path.name}: {e}")
        return False


class DataProcessor:
    """Process-wide singleton — see `data_processor` at the bottom of the module."""

    def __init__(self):
        self.raw_dir = Path(config.RAW_DIR)
        self.processed_dir = Path(config.PROCESSED_DIR)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        # Shared instance, not a third private copy with its own cache.
        self.weather_service = weather_service
        self._lock = threading.Lock()
        self._cache: Dict[str, tuple] = {}
        # Alerts are persisted so they survive a restart AND are visible to
        # every uvicorn worker. They used to live in a per-process list, so with
        # --workers 4 an alert pushed by one worker was invisible to the next
        # request.
        self._alert_path = Path(config.ALERT_LOG_PATH)

    # ------------------------------------------------------------------ cache
    def _cached(self, key: str, producer, ttl: float = _INVENTORY_TTL_S):
        with self._lock:
            hit = self._cache.get(key)
            if hit and (time.monotonic() - hit[0]) < ttl:
                return hit[1]
        value = producer()
        with self._lock:
            self._cache[key] = (time.monotonic(), value)
        return value

    def invalidate(self, key: str) -> None:
        with self._lock:
            self._cache.pop(key, None)

    # ------------------------------------------------------------- inventory
    def load_landslide_csv(self) -> pd.DataFrame:
        """Load primary inventory: unified first, then NER NASA, then legacy events."""
        candidates = [
            Path(getattr(config, 'UNIFIED_CSV_PATH', self.raw_dir / 'landslide_unified.csv')),
            Path(getattr(config, 'NER_LANDSLIDES_CSV_PATH', self.raw_dir / 'ner_landslides.csv')),
            Path(getattr(config, 'LANDSLIDE_CSV_PATH', self.raw_dir / 'landslide_events.csv')),
        ]
        for csv_path in candidates:
            if not csv_path.exists():
                continue
            try:
                df = pd.read_csv(csv_path)
                logger.info(f"Loaded {len(df)} landslide records from {csv_path.name}")
                return df
            except Exception as e:  # noqa: BLE001
                logger.error(f"Error loading {csv_path}: {e}")
        logger.error("No landslide CSV found under data/raw/")
        return pd.DataFrame()

    def load_kaggle_dataset(self) -> pd.DataFrame:
        csv_path = Path(getattr(config, 'KAGGLE_DATA_PATH', self.raw_dir / 'kaggle_dataset.csv'))
        if not csv_path.exists():
            logger.warning(f"Kaggle dataset not found at: {csv_path}")
            return pd.DataFrame()
        try:
            df = pd.read_csv(csv_path)
            logger.info(f"Loaded {len(df)} Kaggle records")
            return df
        except Exception as e:  # noqa: BLE001
            logger.error(f"Error loading Kaggle dataset: {e}")
            return pd.DataFrame()

    _COVERED_STATES = {'Arunachal Pradesh', 'Assam', 'Manipur', 'Meghalaya', 'Mizoram',
                       'Nagaland', 'Sikkim', 'Tripura'}
    _WB_HILL_DISTRICTS = {'Darjeeling', 'Kalimpong'}
    # "<slide id>  <State>  <District>  ..." — records sit three to a line.
    _SLIDE_RECORD = re.compile(
        r'\b([A-Z]{2,3}/[A-Z]{2,4}/[0-9A-Z]{3,6}/\d{4}/\d+)\s+([A-Za-z][A-Za-z ]*?)\s{2,}'
        r'([A-Za-z][A-Za-z .-]*?)\s{2,}'
    )

    def _count_inventory_events(self) -> int:
        """
        Field-validated slides recorded in the covered region (the eight NE
        states plus the Darjeeling/Kalimpong hills), counted by unique slide ID.

        landslide_events.csv is an ALL-INDIA inventory extracted from PDF with
        three records per line. This used to report its line count (~48.5k):
        not the record count (~30.8k), and mostly Himachal, Uttarakhand,
        Kerala etc. rather than this region (~10.1k). It also fell back to the
        Kaggle training table's row count, which is not an event inventory.
        """
        path = self.raw_dir / 'landslide_events.csv'
        try:
            text = path.read_text(encoding='utf-8', errors='replace')
        except FileNotFoundError:
            return 0
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Could not read the field inventory: {e}")
            return 0
        ids = set()
        for slide_id, state, district in self._SLIDE_RECORD.findall(text):
            state, district = state.strip().title(), district.strip().title()
            if state in self._COVERED_STATES or (
                    state == 'West Bengal' and district in self._WB_HILL_DISTRICTS):
                ids.add(slide_id)
        return len(ids)

    def generate_training_dataset(self) -> pd.DataFrame:
        logger.info("Generating training dataset...")
        landslide_df = self.load_landslide_csv()
        if landslide_df.empty:
            logger.error("No data to process")
            return pd.DataFrame()
        output_path = self.processed_dir / 'training_dataset.csv'
        landslide_df.to_csv(output_path, index=False)
        logger.info(f"Training dataset saved to: {output_path}")
        _write_json_atomic(self.processed_dir / 'dataset_metadata.json', {
            'total_records': len(landslide_df),
            'columns': list(landslide_df.columns),
            'generated_at': datetime.now(timezone.utc).isoformat(),
        })
        return landslide_df

    # ------------------------------------------------------------- dashboard
    def model_metrics(self) -> Optional[Dict[str, Any]]:
        """Real held-out metrics written by training, or None when absent."""
        return self._cached(
            'metrics',
            lambda: _read_json(Path(config.MODEL_METRICS_PATH), None),
            ttl=60,
        )

    async def get_dashboard_summary(self) -> Dict:
        try:
            # ~0.6 s regex pass over a 22 MB file on a cache miss: off the loop.
            events = await asyncio.to_thread(self._cached, 'event_count', self._count_inventory_events)
            model_path = Path(config.OUTPUT_MODEL_PATH)
            model_loaded = model_path.exists()
            metrics = self.model_metrics() or {}
            alerts = self.list_alerts()

            # Accuracy comes from the metrics file that training writes, or it is
            # reported as unknown. It used to be the literal constant 94.2.
            rf = (metrics.get('rf_test_metrics') or {})
            accuracy = rf.get('accuracy')

            return {
                # Filled in by the route from the live district scan.
                'monitored_points': None,
                'districts_in_alert': None,
                'active_alerts': len([a for a in alerts if a.get('status') == 'active']),
                'total_historical_events': events,
                'total_landslides': events,
                'model_accuracy': round(accuracy * 100, 1) if accuracy is not None else None,
                'model_metrics_available': bool(metrics),
                'model_auc': rf.get('auc'),
                'model_f1': rf.get('f1'),
                'model_trained_at': metrics.get('training_date'),
                'model_loaded': model_loaded,
                'last_update': datetime.now(timezone.utc).isoformat(),
            }
        except Exception as e:  # noqa: BLE001
            logger.error(f"Dashboard summary error: {e}")
            return {
                'monitored_points': None,
                'districts_in_alert': None,
                'active_alerts': 0,
                'total_historical_events': 0,
                'total_landslides': 0,
                'model_accuracy': None,
                'model_metrics_available': False,
                'model_loaded': False,
                'last_update': datetime.now(timezone.utc).isoformat(),
                'error': str(e),
            }

    # ---------------------------------------------------------------- alerts
    def list_alerts(self, limit: int = 100) -> List[Dict]:
        alerts = _read_json(self._alert_path, [])
        return alerts[:limit] if isinstance(alerts, list) else []

    def push_alert(self, alert: Dict) -> Dict:
        now = datetime.now(timezone.utc)
        entry = {
            # Monotonic-ish unique id. `len(store) + 1` collided as soon as the
            # list was truncated to 100.
            'id': f"{int(now.timestamp() * 1000)}-{abs(hash(alert.get('title', ''))) % 10000:04d}",
            'level': alert.get('level', 'HIGH'),
            'title': alert.get('title', alert.get('message', 'Alert')),
            'message': alert.get('message', ''),
            'location': alert.get('location', 'NER'),
            'latitude': alert.get('latitude'),
            'longitude': alert.get('longitude'),
            # Absolute timestamp only. `time: 'just now'` was stored literally,
            # so every alert read "just now" forever; the UI now derives age.
            'timestamp': now.isoformat(),
            'status': 'active',
            'dispatch': alert.get('dispatch'),
            # Where it came from, e.g. source='district_live' + district/state.
            # channel='feed' marks a feed-only entry (listed, never dispatched).
            **{k: alert[k] for k in ('source', 'district', 'state', 'channel') if alert.get(k) is not None},
        }
        with self._lock:
            alerts = _read_json(self._alert_path, [])
            if not isinstance(alerts, list):
                alerts = []
            alerts.insert(0, entry)
            _write_json_atomic(self._alert_path, alerts[:200])
        return entry

    def acknowledge_alert(self, alert_id: str) -> Optional[Dict]:
        with self._lock:
            alerts = _read_json(self._alert_path, [])
            if not isinstance(alerts, list):
                return None
            for a in alerts:
                if str(a.get('id')) == str(alert_id):
                    a['status'] = 'acknowledged'
                    a['acknowledged_at'] = datetime.now(timezone.utc).isoformat()
                    _write_json_atomic(self._alert_path, alerts)
                    return a
        return None

    def set_alert_dismissed(self, alert_id: str, dismissed: bool) -> Optional[Dict]:
        """
        Hide an alert from the dashboard's live feed (or bring it back). A flag,
        not a delete: the alert log is the audit trail, so the Alert Hub keeps
        showing the entry and its status (active/acknowledged) is untouched.
        """
        with self._lock:
            alerts = _read_json(self._alert_path, [])
            if not isinstance(alerts, list):
                return None
            for a in alerts:
                if str(a.get('id')) == str(alert_id):
                    if dismissed:
                        a['dismissed'] = True
                        a['dismissed_at'] = datetime.now(timezone.utc).isoformat()
                    else:
                        a.pop('dismissed', None)
                        a.pop('dismissed_at', None)
                    _write_json_atomic(self._alert_path, alerts)
                    return a
        return None

    def restore_dismissed_alerts(self) -> int:
        """Put every hidden alert back in the feed; returns how many."""
        with self._lock:
            alerts = _read_json(self._alert_path, [])
            if not isinstance(alerts, list):
                return 0
            n = 0
            for a in alerts:
                if a.pop('dismissed', None):
                    a.pop('dismissed_at', None)
                    n += 1
            if n:
                _write_json_atomic(self._alert_path, alerts)
            return n

    # --------------------------------------------------------- field reports
    def list_field_reports(self, limit: int = 100) -> List[Dict]:
        reports = _read_json(Path(config.FIELD_REPORTS_PATH), [])
        return reports[:limit] if isinstance(reports, list) else []

    def push_field_report(self, report: Dict) -> Dict:
        now = datetime.now(timezone.utc)
        entry = {
            'id': f"fr-{int(now.timestamp() * 1000)}",
            'location': report.get('location', ''),
            'latitude': report.get('latitude'),
            'longitude': report.get('longitude'),
            'severity': report.get('severity', 'MEDIUM'),
            'description': report.get('description', ''),
            'submitted_at': now.isoformat(),
            'status': 'queued',
        }
        path = Path(config.FIELD_REPORTS_PATH)
        with self._lock:
            reports = _read_json(path, [])
            if not isinstance(reports, list):
                reports = []
            reports.insert(0, entry)
            _write_json_atomic(path, reports[:500])
        return entry

    # -------------------------------------------------------------- settings
    DEFAULT_SETTINGS = {
        'auto_alerts': True,
        'voice_alerts': False,
        'high_risk_threshold': 0.9,
        'refresh_interval_s': 60,
        'dark_map': True,
    }

    def get_settings(self) -> Dict:
        stored = _read_json(Path(config.SETTINGS_PATH), {}) or {}
        return {**self.DEFAULT_SETTINGS, **stored}

    def save_settings(self, patch: Dict) -> Dict:
        with self._lock:
            merged = {**self.get_settings(), **{
                k: v for k, v in patch.items() if k in self.DEFAULT_SETTINGS
            }}
            _write_json_atomic(Path(config.SETTINGS_PATH), merged)
        return merged

    # ----------------------------------------------------------- geo layers
    def load_risk_grid(self) -> dict:
        return self._cached(
            'risk_grid',
            lambda: _read_json(Path(getattr(config, 'RISK_GRID_PATH',
                                            self.raw_dir / 'risk_grid.json')), {}),
        )

    def load_corridors(self) -> dict:
        return self._cached('corridors', lambda: _read_json(
            Path(getattr(config, 'CORRIDORS_GEOJSON_PATH', self.raw_dir / 'corridors.geojson')),
            {"type": "FeatureCollection", "features": []},
        ))

    def load_ner_landslides_geojson(self) -> dict:
        return self._cached('ner_geojson', lambda: _read_json(
            Path(getattr(config, 'NER_LANDSLIDES_GEOJSON_PATH',
                         self.raw_dir / 'ner_landslides.geojson')),
            {"type": "FeatureCollection", "features": []},
        ))

    def load_susceptibility_grid(self) -> dict:
        return self._cached('susceptibility', lambda: _read_json(
            Path(getattr(config, 'SUSCEPTIBILITY_GRID_PATH',
                         self.raw_dir / 'susceptibility_grid.geojson')),
            {"type": "FeatureCollection", "features": []},
        ))


# Process-wide singleton.
data_processor = DataProcessor()
