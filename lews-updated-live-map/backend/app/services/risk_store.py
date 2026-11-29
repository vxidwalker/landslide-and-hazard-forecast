"""
Risk index database: every point's risk score, scan by scan (SQLite).

Tables
  points          one row per scored location — the ~239k-point district lattice
                  (layer 'district') and the ~2.6k-cell inspector grid (layer 'grid').
  scans           one row per scan, live or imported from the pre-database files.
  scores          every point's risk index in every scan; rows older than
                  RISK_DB_SCAN_RETENTION_DAYS are pruned (the scan row stays,
                  marked `pruned`).
  daily_scores    per point per UTC day: peak, low and last score and how many
                  scans saw it; kept RISK_DB_DAILY_RETENTION_DAYS.
  district_stats  per district per scan: level and max/median/min/mean/p90 —
                  kept forever (130 rows a scan).

Scores are stored as integers (risk index x 10 000, rainfall in mm x 10), which
keeps a full scan at ~4 MB. The v_* views turn them back into real numbers and
add the risk level, for browsing the file with any SQLite tool.

Every write is best-effort: a database problem is logged and never breaks a
scan or a prediction.
"""
import csv
import hashlib
import io
import json
import logging
import math
import sqlite3
import threading
import time
from datetime import date, datetime, timedelta, timezone
from itertools import repeat
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence

import numpy as np

from ..core.config import config

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
SCORE_SCALE = 10_000          # risk index 0..1  -> integer 0..10000
RAIN_SCALE = 10               # mm               -> integer tenths of a mm
PRUNE_EVERY_S = 3600

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);

CREATE TABLE IF NOT EXISTS points (
    point_id    INTEGER PRIMARY KEY,
    layer       TEXT    NOT NULL,          -- 'district' (~1.1 km lattice) | 'grid' (~18 km cells)
    grid_sig    TEXT    NOT NULL,          -- which build of that layer the point belongs to
    idx         INTEGER NOT NULL,          -- row of the point in that build
    lat         REAL    NOT NULL,
    lon         REAL    NOT NULL,
    state       TEXT,
    district    TEXT,
    slope_deg   REAL,
    elevation_m REAL,
    is_hq       INTEGER NOT NULL DEFAULT 0,
    UNIQUE (layer, grid_sig, idx)
);
CREATE INDEX IF NOT EXISTS ix_points_layer_latlon ON points(layer, lat, lon);
CREATE INDEX IF NOT EXISTS ix_points_district     ON points(state, district);

CREATE TABLE IF NOT EXISTS scans (
    scan_id       INTEGER PRIMARY KEY,
    layer         TEXT    NOT NULL,
    scanned_at    TEXT    NOT NULL,        -- UTC ISO-8601, when the scores were computed
    as_of         TEXT    NOT NULL,        -- YYYY-MM-DD the inputs describe
    state         TEXT,                    -- NULL = the whole region
    source        TEXT    NOT NULL,        -- 'live' | 'import'
    points        INTEGER NOT NULL,        -- per-point rows written (0 = summary only)
    blocks        INTEGER,
    blocks_failed INTEGER,
    seconds       INTEGER,
    members       TEXT,                    -- JSON list of ensemble members
    pruned        INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS ix_scans_layer_time ON scans(layer, scanned_at);

CREATE TABLE IF NOT EXISTS scores (
    scan_id  INTEGER NOT NULL,
    point_id INTEGER NOT NULL,
    score    INTEGER NOT NULL,             -- risk index x 10000
    rain_24h INTEGER,                      -- mm x 10
    rain_7d  INTEGER,                      -- mm x 10
    PRIMARY KEY (scan_id, point_id)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS daily_scores (
    point_id   INTEGER NOT NULL,
    day        INTEGER NOT NULL,           -- YYYYMMDD, UTC
    max_score  INTEGER NOT NULL,
    min_score  INTEGER NOT NULL,
    last_score INTEGER NOT NULL,
    scans      INTEGER NOT NULL,
    PRIMARY KEY (point_id, day)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS district_stats (
    scan_id  INTEGER NOT NULL,
    state    TEXT    NOT NULL,
    district TEXT    NOT NULL,
    level    TEXT,
    max      REAL,
    median   REAL,
    min      REAL,
    mean     REAL,
    p90      REAL,
    n_scored INTEGER,
    PRIMARY KEY (scan_id, state, district)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS ix_district_stats_name ON district_stats(state, district, scan_id);
"""
# Files created before ad-hoc prediction logging was dropped keep an old
# `predictions` table; it is no longer written.


# ----------------------------------------------------------------- helpers
def _iso(dt: datetime) -> str:
    """UTC ISO-8601 at whole seconds, so stored timestamps sort as text."""
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat()


def _as_dt(value) -> datetime:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(float(value), timezone.utc)
    dt = datetime.fromisoformat(str(value))
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _day_int(d) -> int:
    return int(d.strftime('%Y%m%d'))


def _day_str(day: int) -> str:
    s = str(int(day))
    return f"{s[:4]}-{s[4:6]}-{s[6:]}"


def _scaled(values, scale: int) -> List[Optional[int]]:
    """Float array -> scaled ints, NaN -> None."""
    arr = np.asarray(values, dtype=float)
    out = np.rint(arr * scale)
    return [None if math.isnan(v) else int(v) for v in out.tolist()]


def _score_ints(values) -> np.ndarray:
    return np.rint(np.clip(np.asarray(values, dtype=float), 0.0, 1.0) * SCORE_SCALE).astype(np.int64)


def _num(v) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _level_sql(col: str) -> str:
    """SQL CASE mirroring utils.helpers.risk_level for a score stored x10000."""
    whens = " ".join(
        f"WHEN {col} <= {ceiling * SCORE_SCALE / 100:g} THEN '{name}'"
        for ceiling, name, _hex in config.RISK_BANDS[:-1]
    )
    return f"CASE {whens} ELSE '{config.RISK_BANDS[-1][1]}' END"


def level_of(score: Optional[float]) -> Optional[str]:
    if score is None:
        return None
    s = float(score) * 100.0
    for ceiling, name, _hex in config.RISK_BANDS:
        if s <= ceiling:
            return name
    return config.RISK_BANDS[-1][1]


def grid_signature(cells: Sequence[Dict]) -> str:
    """Identity of one set of grid cells (changes when the lattice does)."""
    h = hashlib.sha1()
    for c in cells:
        h.update(f"{float(c['lat']):.4f},{float(c['lon']):.4f};".encode())
    return h.hexdigest()[:16]


def _km(lat1, lon1, lat2, lon2) -> float:
    r = math.radians
    a = (math.sin(r(lat2 - lat1) / 2) ** 2
         + math.cos(r(lat1)) * math.cos(r(lat2)) * math.sin(r(lon2 - lon1) / 2) ** 2)
    return 2 * 6371.0 * math.asin(math.sqrt(min(1.0, a)))


class RiskStore:
    """Process-wide singleton — see `risk_store` at the bottom of the module."""

    def __init__(self, path: Optional[str] = None):
        self.path = Path(path or config.RISK_DB_PATH)
        self.enabled = bool(config.RISK_DB_ENABLED)
        self._write_lock = threading.Lock()     # SQLite allows one writer at a time
        self._init_lock = threading.Lock()
        self._ready = False
        self._point_ids: Dict[tuple, np.ndarray] = {}
        self._last_prune = 0.0

    # =============================================================== setup
    def _connect(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.path, timeout=30, check_same_thread=False)
        c.execute("PRAGMA busy_timeout=30000")
        c.execute("PRAGMA synchronous=NORMAL")
        return c

    def ensure(self) -> bool:
        """Create the file, tables and views on first use. False when disabled or broken."""
        if not self.enabled:
            return False
        if self._ready:
            return True
        with self._init_lock:
            if self._ready:
                return True
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                new = not self.path.exists()
                c = sqlite3.connect(self.path, timeout=30)
                try:
                    if new:
                        # Must precede the first table; lets pruning hand pages back.
                        c.execute("PRAGMA auto_vacuum=INCREMENTAL")
                    c.execute("PRAGMA journal_mode=WAL")
                    c.executescript(_SCHEMA)
                    self._create_views(c)
                    now = _iso(datetime.now(timezone.utc))
                    c.execute("INSERT OR IGNORE INTO meta VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),))
                    c.execute("INSERT OR IGNORE INTO meta VALUES ('created_at', ?)", (now,))
                    c.commit()
                finally:
                    c.close()
                self._ready = True
                if new:
                    logger.info(f"risk database created at {self.path}")
            except Exception as e:  # noqa: BLE001
                logger.error(f"risk database unavailable ({self.path}): {e}")
                return False
        return True

    @staticmethod
    def _create_views(c: sqlite3.Connection) -> None:
        # Rebuilt on every start so the level CASE follows config.RISK_BANDS.
        c.executescript(f"""
            DROP VIEW IF EXISTS v_point_scores;
            CREATE VIEW v_point_scores AS
              SELECT s.scan_id, sc.scanned_at, sc.as_of, sc.source, p.layer, p.point_id,
                     p.state, p.district, p.lat, p.lon, p.slope_deg, p.elevation_m, p.is_hq,
                     s.score / {SCORE_SCALE}.0 AS risk_index,
                     {_level_sql('s.score')} AS risk_level,
                     s.rain_24h / {RAIN_SCALE}.0 AS rain_24h_mm,
                     s.rain_7d / {RAIN_SCALE}.0 AS rain_7d_mm
              FROM scores s JOIN scans sc USING (scan_id) JOIN points p USING (point_id);

            DROP VIEW IF EXISTS v_daily_scores;
            CREATE VIEW v_daily_scores AS
              SELECT substr(d.day, 1, 4) || '-' || substr(d.day, 5, 2) || '-' || substr(d.day, 7, 2) AS day,
                     p.layer, p.point_id, p.state, p.district, p.lat, p.lon, p.slope_deg, p.elevation_m,
                     d.max_score / {SCORE_SCALE}.0 AS peak_risk_index,
                     {_level_sql('d.max_score')} AS peak_risk_level,
                     d.min_score / {SCORE_SCALE}.0 AS low_risk_index,
                     d.last_score / {SCORE_SCALE}.0 AS last_risk_index,
                     d.scans
              FROM daily_scores d JOIN points p USING (point_id);
        """)

    def get_meta(self, key: str) -> Optional[str]:
        if not self.ensure():
            return None
        c = self._connect()
        try:
            row = c.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
            return row[0] if row else None
        finally:
            c.close()

    def set_meta(self, key: str, value: str) -> None:
        if not self.ensure():
            return
        with self._write_lock:
            c = self._connect()
            try:
                with c:
                    c.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (key, value))
            finally:
                c.close()

    # ============================================================== points
    def point_ids(self, layer: str, sig: str, lat: Sequence[float], lon: Sequence[float], *,
                  state: Optional[Sequence] = None, district: Optional[Sequence] = None,
                  slope: Optional[Sequence] = None, elev: Optional[Sequence] = None,
                  is_hq: Optional[Sequence] = None) -> Optional[np.ndarray]:
        """
        point_id for every row of one build of a layer (registering new points,
        refreshing slope/elevation once per process). Index -1 = not stored.
        """
        n = len(lat)
        key = (layer, sig)
        cached = self._point_ids.get(key)
        if cached is not None and cached.size == n:
            return cached
        if not self.ensure():
            return None

        def opt(seq, i, rnd=None):
            if seq is None:
                return None
            v = seq[i]
            if v is None:
                return None
            if isinstance(v, (str, np.str_)):
                return str(v)
            f = float(v)
            if math.isnan(f):
                return None
            return round(f, rnd) if rnd is not None else f

        rows = ((layer, sig, i, round(float(lat[i]), 5), round(float(lon[i]), 5),
                 opt(state, i), opt(district, i), opt(slope, i, 1), opt(elev, i, 0),
                 int(bool(is_hq[i])) if is_hq is not None else 0) for i in range(n))
        with self._write_lock:
            c = self._connect()
            try:
                with c:
                    c.executemany(
                        """INSERT INTO points (layer, grid_sig, idx, lat, lon, state, district,
                                               slope_deg, elevation_m, is_hq)
                           VALUES (?,?,?,?,?,?,?,?,?,?)
                           ON CONFLICT (layer, grid_sig, idx) DO UPDATE SET
                             slope_deg = excluded.slope_deg, elevation_m = excluded.elevation_m,
                             state = excluded.state, district = excluded.district""",
                        rows,
                    )
                ids = np.full(n, -1, dtype=np.int64)
                for idx, pid in c.execute("SELECT idx, point_id FROM points WHERE layer = ? AND grid_sig = ?",
                                          (layer, sig)):
                    if 0 <= idx < n:
                        ids[idx] = pid
            finally:
                c.close()
        self._point_ids[key] = ids
        return ids

    # =============================================================== scans
    def record_scan(self, *, layer: str, point_ids: np.ndarray, rows: np.ndarray, score, rain24=None,
                    rain7d=None, scanned_at, as_of: Optional[str] = None, state: Optional[str] = None,
                    source: str = 'live', blocks: Optional[int] = None, blocks_failed: Optional[int] = None,
                    seconds: Optional[int] = None, members: Optional[Iterable[str]] = None,
                    district_stats: Optional[List[Dict]] = None) -> Optional[int]:
        """
        One scan: `rows` index the layer build (and `point_ids`), `score`/`rain*`
        align with `rows`. Writes scores + the daily rollup + district stats in
        one transaction. Returns the scan_id, or None when not stored.
        """
        if not self.ensure():
            return None
        try:
            when = _as_dt(scanned_at)
            rows = np.asarray(rows, dtype=np.int64)
            pids = np.asarray(point_ids, dtype=np.int64)[rows] if rows.size else np.zeros(0, np.int64)
            keep = pids >= 0
            pids = pids[keep]
            s = _score_ints(np.asarray(score, dtype=float)[keep]) if rows.size else np.zeros(0, np.int64)
            n = int(pids.size)
            r24 = _scaled(np.asarray(rain24, dtype=float)[keep], RAIN_SCALE) if rain24 is not None and n else repeat(None)
            r7 = _scaled(np.asarray(rain7d, dtype=float)[keep], RAIN_SCALE) if rain7d is not None and n else repeat(None)
            with self._write_lock:
                c = self._connect()
                try:
                    with c:
                        scan_id = c.execute(
                            """INSERT INTO scans (layer, scanned_at, as_of, state, source, points, blocks,
                                                  blocks_failed, seconds, members)
                               VALUES (?,?,?,?,?,?,?,?,?,?)""",
                            (layer, _iso(when), as_of or when.date().isoformat(), state, source, n,
                             blocks, blocks_failed, seconds,
                             json.dumps(sorted(members)) if members is not None else None),
                        ).lastrowid
                        if n:
                            plist, slist = pids.tolist(), s.tolist()
                            c.executemany("INSERT INTO scores VALUES (?,?,?,?,?)",
                                          zip(repeat(scan_id), plist, slist, r24, r7))
                            c.executemany(
                                """INSERT INTO daily_scores VALUES (?,?,?,?,?,1)
                                   ON CONFLICT (point_id, day) DO UPDATE SET
                                     max_score = max(max_score, excluded.max_score),
                                     min_score = min(min_score, excluded.min_score),
                                     last_score = excluded.last_score,
                                     scans = scans + 1""",
                                zip(plist, repeat(_day_int(when)), slist, slist, slist),
                            )
                        if district_stats:
                            c.executemany(
                                "INSERT OR REPLACE INTO district_stats VALUES (?,?,?,?,?,?,?,?,?,?)",
                                ((scan_id, d['state'], d['district'], d.get('level'),
                                  _num(d.get('max')), _num(d.get('median')), _num(d.get('min')),
                                  _num(d.get('mean')), _num(d.get('p90')), d.get('n_scored'))
                                 for d in district_stats),
                            )
                    self._prune(c)
                finally:
                    c.close()
            return int(scan_id)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"risk database: could not record {layer} scan: {e}")
            return None

    def record_grid(self, cells: List[Dict], rows: Sequence[int], *, score, rain24=None, rain7d=None,
                    scanned_at, source: str = 'live', blocks: Optional[int] = None,
                    blocks_failed: Optional[int] = None, members: Optional[Iterable[str]] = None) -> Optional[int]:
        """One rescore of the inspector grid (data/raw/risk_grid.json): `rows` index `cells`."""
        try:
            valid = [i for i, c in enumerate(cells) if c.get('lat') is not None and c.get('lon') is not None]
            if not valid:
                return None
            pos = {i: k for k, i in enumerate(valid)}
            sig = grid_signature([cells[i] for i in valid])
            ids = self.point_ids('grid', sig, [float(cells[i]['lat']) for i in valid],
                                 [float(cells[i]['lon']) for i in valid],
                                 slope=[cells[i].get('slope') for i in valid])
            if ids is None:
                return None
            keep = [k for k, i in enumerate(rows) if i in pos]
            return self.record_scan(
                layer='grid', point_ids=ids, rows=np.array([pos[rows[k]] for k in keep], dtype=np.int64),
                score=np.asarray(score, dtype=float)[keep] if keep else [],
                rain24=np.asarray(rain24, dtype=float)[keep] if rain24 is not None and keep else None,
                rain7d=np.asarray(rain7d, dtype=float)[keep] if rain7d is not None and keep else None,
                scanned_at=scanned_at, source=source, blocks=blocks, blocks_failed=blocks_failed,
                members=members)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"risk database: could not record grid scan: {e}")
            return None

    def import_grid_file(self, path: Optional[str] = None) -> int:
        """Copy the scores currently in risk_grid.json in, one scan per `scored_at`."""
        p = Path(path or config.RISK_GRID_PATH)
        try:
            doc = json.loads(p.read_text(encoding='utf-8')) if p.exists() else {}
        except Exception as e:  # noqa: BLE001
            logger.warning(f"risk database: could not read {p.name} for import: {e}")
            return 0
        cells = list(doc.get('cells') or [])
        groups: Dict[str, List[int]] = {}
        for i, c in enumerate(cells):
            if c.get('scored_at') and c.get('risk') is not None:
                groups.setdefault(c['scored_at'], []).append(i)
        n = 0
        for at in sorted(groups):
            rows = groups[at]
            if self.record_grid(cells, rows, score=[float(cells[i]['risk']) for i in rows],
                                scanned_at=at, source='import') is not None:
                n += 1
        return n

    def _prune(self, c: sqlite3.Connection, force: bool = False) -> Dict:
        """Drop per-scan rows past retention, then daily rows past theirs. Caller holds the write lock."""
        now = time.monotonic()
        if not force and now - self._last_prune < PRUNE_EVERY_S:
            return {}
        self._last_prune = now
        out = {"scans_pruned": 0, "daily_rows_deleted": 0}
        utc = datetime.now(timezone.utc)
        if config.RISK_DB_SCAN_RETENTION_DAYS > 0:
            cutoff = _iso(utc - timedelta(days=config.RISK_DB_SCAN_RETENTION_DAYS))
            old = [r[0] for r in c.execute(
                "SELECT scan_id FROM scans WHERE scanned_at < ? AND pruned = 0 AND points > 0", (cutoff,))]
            with c:
                for sid in old:
                    c.execute("DELETE FROM scores WHERE scan_id = ?", (sid,))
                    c.execute("UPDATE scans SET pruned = 1 WHERE scan_id = ?", (sid,))
            out["scans_pruned"] = len(old)
        if config.RISK_DB_DAILY_RETENTION_DAYS > 0:
            dcut = _day_int((utc - timedelta(days=config.RISK_DB_DAILY_RETENTION_DAYS)).date())
            with c:
                out["daily_rows_deleted"] = c.execute("DELETE FROM daily_scores WHERE day < ?", (dcut,)).rowcount
        if out["scans_pruned"] or out["daily_rows_deleted"]:
            c.execute("PRAGMA incremental_vacuum").fetchall()
            logger.info(f"risk database pruned: {out}")
        return out

    # =============================================================== reads
    def _file_bytes(self) -> int:
        total = 0
        for suffix in ('', '-wal', '-shm'):
            p = Path(str(self.path) + suffix)
            if p.exists():
                total += p.stat().st_size
        return total

    def status(self) -> Dict:
        if not self.enabled:
            return {"available": False, "reason": "RISK_DB_ENABLED=false"}
        if not self.ensure():
            return {"available": False, "reason": f"database could not be opened at {self.path}"}
        c = self._connect()
        try:
            layers = {}
            for layer, n_points in c.execute("SELECT layer, count(*) FROM points GROUP BY layer"):
                layers[layer] = {"points": n_points}
            for layer, n, n_full, rows, first, last in c.execute(
                    """SELECT layer, count(*), sum(points > 0 AND pruned = 0),
                              sum(CASE WHEN pruned = 0 THEN points ELSE 0 END),
                              min(scanned_at), max(scanned_at)
                       FROM scans GROUP BY layer"""):
                layers.setdefault(layer, {}).update({
                    "scans": n, "scans_with_point_scores": n_full or 0, "score_rows": rows or 0,
                    "first_scan_at": first, "last_scan_at": last,
                })
            day_range = c.execute("SELECT min(day), max(day) FROM daily_scores").fetchone()
            meta = dict(c.execute("SELECT key, value FROM meta"))
            return {
                "available": True,
                "path": str(self.path),
                "size_bytes": self._file_bytes(),
                "schema_version": int(meta.get('schema_version', SCHEMA_VERSION)),
                "created_at": meta.get('created_at'),
                "imported_at": meta.get('imported_at'),
                "layers": layers,
                "daily": {"first_day": _day_str(day_range[0]) if day_range[0] else None,
                          "last_day": _day_str(day_range[1]) if day_range[1] else None},
                "retention": {"scan_days": config.RISK_DB_SCAN_RETENTION_DAYS,
                              "daily_days": config.RISK_DB_DAILY_RETENTION_DAYS},
                "views": ["v_point_scores", "v_daily_scores"],
            }
        finally:
            c.close()

    def scans(self, layer: Optional[str] = None, limit: int = 100) -> List[Dict]:
        if not self.ensure():
            return []
        c = self._connect()
        c.row_factory = sqlite3.Row
        try:
            q = "SELECT * FROM scans" + (" WHERE layer = ?" if layer else "") + " ORDER BY scanned_at DESC LIMIT ?"
            out = []
            for r in c.execute(q, ((layer, limit) if layer else (limit,))):
                d = dict(r)
                d['members'] = json.loads(d['members']) if d.get('members') else None
                d['pruned'] = bool(d['pruned'])
                d['has_point_scores'] = d['points'] > 0 and not d['pruned']
                out.append(d)
            return out
        finally:
            c.close()

    def scan(self, scan_id: int) -> Optional[Dict]:
        if not self.ensure():
            return None
        c = self._connect()
        c.row_factory = sqlite3.Row
        try:
            r = c.execute("SELECT * FROM scans WHERE scan_id = ?", (scan_id,)).fetchone()
            return dict(r) if r else None
        finally:
            c.close()

    def nearest_point(self, lat: float, lon: float, layer: str = 'district') -> Optional[Dict]:
        """The stored point of `layer` nearest to (lat, lon), from its latest build."""
        if not self.ensure():
            return None
        c = self._connect()
        c.row_factory = sqlite3.Row
        try:
            sig = c.execute("SELECT grid_sig FROM points WHERE layer = ? ORDER BY point_id DESC LIMIT 1",
                            (layer,)).fetchone()
            if not sig:
                return None
            for half in ((0.02, 0.1, 0.5, 2.0) if layer == 'district' else (0.3, 1.0, 3.0)):
                cand = c.execute(
                    """SELECT * FROM points WHERE layer = ? AND grid_sig = ?
                       AND lat BETWEEN ? AND ? AND lon BETWEEN ? AND ?""",
                    (layer, sig[0], lat - half, lat + half, lon - half, lon + half)).fetchall()
                if cand:
                    best = min(cand, key=lambda r: _km(lat, lon, r['lat'], r['lon']))
                    d = dict(best)
                    d['distance_km'] = round(_km(lat, lon, d['lat'], d['lon']), 3)
                    d['is_hq'] = bool(d['is_hq'])
                    return d
            return None
        finally:
            c.close()

    def point_history(self, lat: float, lon: float, layer: str = 'district', days: float = 30) -> Dict:
        """Every stored score of the nearest point, per scan and per day."""
        p = self.nearest_point(lat, lon, layer)
        if p is None:
            return {"available": False, "reason": f"no {layer} points stored yet — wait for the first scan"}
        since = datetime.now(timezone.utc) - timedelta(days=days)
        c = self._connect()
        try:
            per_scan = [{
                "scan_id": sid, "scanned_at": at, "as_of": as_of,
                "score": sc / SCORE_SCALE, "level": level_of(sc / SCORE_SCALE),
                "rain_24h": None if r24 is None else r24 / RAIN_SCALE,
                "rain_7d": None if r7 is None else r7 / RAIN_SCALE,
            } for sid, at, as_of, sc, r24, r7 in c.execute(
                """SELECT sc.scan_id, sc.scanned_at, sc.as_of, s.score, s.rain_24h, s.rain_7d
                   FROM scans sc JOIN scores s ON s.scan_id = sc.scan_id AND s.point_id = ?
                   WHERE sc.layer = ? AND sc.scanned_at >= ?
                   ORDER BY sc.scanned_at""", (p['point_id'], layer, _iso(since)))]
            daily = [{
                "day": _day_str(day), "max": mx / SCORE_SCALE, "min": mn / SCORE_SCALE,
                "last": last / SCORE_SCALE, "scans": n, "level": level_of(mx / SCORE_SCALE),
            } for day, mx, mn, last, n in c.execute(
                """SELECT day, max_score, min_score, last_score, scans FROM daily_scores
                   WHERE point_id = ? AND day >= ? ORDER BY day""",
                (p['point_id'], _day_int(since.date())))]
        finally:
            c.close()
        return {"available": True, "point": p, "layer": layer, "days": days,
                "scans": per_scan, "daily": daily}

    def district_history(self, state: str, district: str, days: float = 30) -> Dict:
        if not self.ensure():
            return {"available": False, "reason": "database unavailable"}
        since = _iso(datetime.now(timezone.utc) - timedelta(days=days))
        c = self._connect()
        try:
            rows = [{
                "scan_id": sid, "scanned_at": at, "source": src, "level": lvl,
                "max": mx, "median": med, "min": mn, "mean": mean, "p90": p90, "n_scored": n,
            } for sid, at, src, lvl, mx, med, mn, mean, p90, n in c.execute(
                """SELECT sc.scan_id, sc.scanned_at, sc.source, d.level, d.max, d.median, d.min,
                          d.mean, d.p90, d.n_scored
                   FROM district_stats d JOIN scans sc USING (scan_id)
                   WHERE d.state = ? AND d.district = ? AND sc.scanned_at >= ?
                   ORDER BY sc.scanned_at""", (state, district, since))]
        finally:
            c.close()
        if not rows:
            return {"available": False, "reason": f"no stored history for {district}, {state}"}
        return {"available": True, "state": state, "district": district, "days": days, "history": rows}

    # ============================================================= exports
    _CSV_HEADER = ['point_id', 'layer', 'state', 'district', 'lat', 'lon', 'slope_deg', 'elevation_m',
                   'is_hq', 'risk_index', 'risk_level', 'rain_24h_mm', 'rain_7d_mm']

    def export_scan_csv(self, scan_id: int, state: Optional[str] = None,
                        district: Optional[str] = None) -> Iterator[str]:
        """Every point's score in one scan, as CSV text chunks."""
        c = self._connect()
        try:
            q = ["""SELECT p.point_id, p.layer, p.state, p.district, p.lat, p.lon, p.slope_deg,
                           p.elevation_m, p.is_hq, s.score, s.rain_24h, s.rain_7d
                    FROM scores s JOIN points p USING (point_id) WHERE s.scan_id = ?"""]
            args: list = [scan_id]
            if state:
                q.append("AND p.state = ?"); args.append(state)
            if district:
                q.append("AND p.district = ?"); args.append(district)
            q.append("ORDER BY s.point_id")
            yield from self._csv(self._CSV_HEADER, (
                (pid, layer, st, dist, lat, lon, slope, elev, hq, sc / SCORE_SCALE,
                 level_of(sc / SCORE_SCALE),
                 None if r24 is None else r24 / RAIN_SCALE, None if r7 is None else r7 / RAIN_SCALE)
                for pid, layer, st, dist, lat, lon, slope, elev, hq, sc, r24, r7 in c.execute(" ".join(q), args)))
        finally:
            c.close()

    _DAILY_HEADER = ['day', 'point_id', 'layer', 'state', 'district', 'lat', 'lon', 'slope_deg',
                     'elevation_m', 'peak_risk_index', 'peak_risk_level', 'low_risk_index',
                     'last_risk_index', 'scans']

    def export_daily_csv(self, day: date, state: Optional[str] = None,
                         district: Optional[str] = None) -> Iterator[str]:
        """Every point's peak/low/last score on one UTC day, as CSV text chunks."""
        c = self._connect()
        try:
            q = ["""SELECT d.day, p.point_id, p.layer, p.state, p.district, p.lat, p.lon, p.slope_deg,
                           p.elevation_m, d.max_score, d.min_score, d.last_score, d.scans
                    FROM daily_scores d JOIN points p USING (point_id) WHERE d.day = ?"""]
            args: list = [_day_int(day)]
            if state:
                q.append("AND p.state = ?"); args.append(state)
            if district:
                q.append("AND p.district = ?"); args.append(district)
            yield from self._csv(self._DAILY_HEADER, (
                (_day_str(dy), pid, layer, st, dist, lat, lon, slope, elev, mx / SCORE_SCALE,
                 level_of(mx / SCORE_SCALE), mn / SCORE_SCALE, last / SCORE_SCALE, n)
                for dy, pid, layer, st, dist, lat, lon, slope, elev, mx, mn, last, n
                in c.execute(" ".join(q), args)))
        finally:
            c.close()

    @staticmethod
    def _csv(header: List[str], rows: Iterable[tuple], chunk_rows: int = 5000) -> Iterator[str]:
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator='\n')
        w.writerow(header)
        for i, r in enumerate(rows, 1):
            w.writerow(r)
            if i % chunk_rows == 0:
                yield buf.getvalue()
                buf.seek(0); buf.truncate()
        yield buf.getvalue()


# Process-wide singleton.
risk_store = RiskStore()
