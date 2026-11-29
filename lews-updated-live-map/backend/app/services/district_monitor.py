"""
Live district-wise risk: every lat/long of every district, rescored on a
2-hour cycle; each district reports its riskiest, moderate and safest point.

The live map used to score the recorded landslide inventory's lat/longs
(ner_landslides.csv, NASA GLC 2007-2017) — places a slide happened years ago,
and nothing in between — and pins went stale between infrequent refreshes.

  * Grid — every point of a DISTRICT_SITE_SPACING_DEG grid (0.01 deg, ~1.1 km)
    inside the real state polygons, plus every district HQ: ~239k points. A
    point belongs to the district whose HQ is nearest within its state:
    ner_districts.json has HQ points, not boundaries, so district extents are
    an HQ-proximity approximation.
  * Terrain — DEM slope/elevation per point (AWS Terrain Tiles z12, ~34 m),
    sampled once into DISTRICT_SITES_PATH.
  * Live inputs — weather, the 7-day precursor window and seismic activity,
    read once per DISTRICT_BLOCK_DEG block (~457) and shared by its points;
    one Open-Meteo request per block and one regional USGS query per scan.
  * Members — every loaded tabular member plus the attention LSTM. The
    Sentinel-1 CNN-2D is left out of the bulk scan (one CDSE request per
    block); /predict/location still runs it for a single point.
  * Cadence — the whole scan re-runs every DISTRICT_REFRESH_S (2 h). Scores
    older than DISTRICT_STALE_AFTER_S are flagged stale wherever shown, and
    the hotspots are only picked among fresh scores while any exist.

Per district, after every scan: the riskiest point (max), the safest (min) and
the moderate one (closest to the district median), each with its change and
how far it moved since the previous scan, plus a 48 h history of max/median/min.

Alert mode: a district whose riskiest freshly-scored point is in
config.ALERT_LEVELS raises an alert — alert log + WebSocket push, and one
consolidated phone dispatch per scan when auto alerts are on. It re-notifies
only when it escalates, or after DISTRICT_ALERT_REPEAT_S.

Feed tier: a district whose riskiest point reaches config.FEED_ALERT_MIN_LEVEL
(HIGH) but not ALERT_LEVELS is listed in the alert feed (log + WebSocket, with
the point's lat/lon) on the same escalate-or-repeat rule — no phone dispatch.
"""
import asyncio
import hashlib
import json
import logging
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from requests.adapters import HTTPAdapter

from ..core.config import config
from .alerts import alert_service
from .data_processor import data_processor
from .prediction import DEFAULT_SLOPE_DEG, PredictionService
from . import site_data
from .regions import region_index
from .risk_store import risk_store
from .terrain import TILE_PX, TerrainService

logger = logging.getLogger(__name__)

# Bump when the grid or summary format changes, to force a rebuild.
SCHEMA = 2
KINDS = ('riskiest', 'moderate', 'safest')
HISTORY_LEN = 24                       # scans kept per district (48 h at 2-hourly)
FAILED_SCAN_RETRY_S = 600              # a full scan that failed is retried after this
BLOCK_RETRY_DELAY_S = 20               # pause before re-reading blocks whose live read failed
BAND_CEILINGS = np.array([c for c, _n, _h in config.RISK_BANDS], dtype=float)
BAND_NAMES = [n for _c, n, _h in config.RISK_BANDS]
LEVEL_RANK = {name: i for i, name in enumerate(BAND_NAMES)}
ALERT_LEVELS = set(config.ALERT_LEVELS)
# Feed tier: from FEED_ALERT_MIN_LEVEL (HIGH) up. Levels in it but below
# ALERT_LEVELS are listed in the alert feed only — no phone dispatch.
FEED_MIN_RANK = LEVEL_RANK.get(config.FEED_ALERT_MIN_LEVEL, LEVEL_RANK['HIGH'])
ASSIGNMENT_NOTE = ("district = nearest HQ within the point's state (real state polygons); "
                   "district boundaries are approximated by HQ proximity")


def district_key(state: str, district: str) -> str:
    return f"{state}::{district}"


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(float(epoch), timezone.utc).isoformat()


def _parse_iso(value) -> Optional[datetime]:
    try:
        return datetime.fromisoformat(value) if value else None
    except (TypeError, ValueError):
        return None


def _level_idx(scores: np.ndarray) -> np.ndarray:
    """Vectorised utils.helpers.risk_level: band index per 0-1 score."""
    return np.minimum(np.searchsorted(BAND_CEILINGS, np.asarray(scores) * 100.0, side='left'),
                      len(BAND_NAMES) - 1)


def level_of(score: float) -> str:
    return BAND_NAMES[int(_level_idx(np.array([score]))[0])]


def freshness(scored_at: Optional[str], now: Optional[float] = None) -> Dict:
    """{'age_s', 'stale'} for a score timestamp — stale past DISTRICT_STALE_AFTER_S."""
    t = _parse_iso(scored_at)
    if t is None:
        return {'age_s': None, 'stale': True}
    age = (now if now is not None else time.time()) - t.timestamp()
    return {'age_s': round(age), 'stale': age > config.DISTRICT_STALE_AFTER_S}


def due_in_s(generated_at: Optional[str], interval_s: float, now: Optional[float] = None) -> float:
    """Seconds until the next full scan is due (<= 0: due now)."""
    t = _parse_iso(generated_at)
    if t is None:
        return 0.0
    return t.timestamp() + interval_s - (now if now is not None else time.time())


def _km(lat1, lon1, lat2, lon2) -> float:
    r = math.radians
    a = (math.sin(r(lat2 - lat1) / 2) ** 2
         + math.cos(r(lat1)) * math.cos(r(lat2)) * math.sin(r(lon2 - lon1) / 2) ** 2)
    return 2 * 6371.0 * math.asin(math.sqrt(min(1.0, a)))


def _read_json(path: Path) -> Dict:
    try:
        return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    except Exception as e:  # noqa: BLE001
        logger.warning(f"Could not read {path.name}: {e}")
        return {}


def _write_json_atomic(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(payload, separators=(',', ':')), encoding='utf-8')
    tmp.replace(path)


def _save_npz_atomic(path: Path, meta: Dict, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + '.tmp.npz')      # np.savez appends .npz otherwise
    np.savez_compressed(tmp, meta=np.array(json.dumps(meta)), **arrays)
    os.replace(tmp, path)


def _load_npz(path: Path) -> Tuple[Dict, Dict[str, np.ndarray]]:
    try:
        with np.load(path, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files if k != 'meta'}
            meta = json.loads(z['meta'].item()) if 'meta' in z.files else {}
        return meta, arrays
    except FileNotFoundError:
        return {}, {}
    except Exception as e:  # noqa: BLE001
        logger.warning(f"Could not read {path.name}: {e}")
        return {}, {}


async def _push_ws(payload: Dict) -> None:
    try:
        from ..api.websocket import websocket_manager
        await websocket_manager.broadcast_json(payload)
    except Exception as e:  # noqa: BLE001
        logger.debug(f"WebSocket broadcast skipped: {e}")


class Grid:
    """The static district grid: one row per point (numpy arrays)."""

    def __init__(self, signature: str, districts: List[Dict], lat, lon, slope, elev, dist, is_hq):
        self.signature = signature
        self.districts = districts            # [{key, state, district, hq, lat, lon}]
        self.lat, self.lon = lat, lon
        self.slope, self.elev = slope, elev
        self.dist, self.is_hq = dist, is_hq
        order = np.argsort(dist, kind='stable')
        bounds = np.searchsorted(dist[order], np.arange(len(districts) + 1))
        self.members = [order[bounds[d]:bounds[d + 1]] for d in range(len(districts))]

    @property
    def n(self) -> int:
        return int(self.lat.size)

    def index_of(self, key: str) -> Optional[int]:
        return next((i for i, d in enumerate(self.districts) if d['key'] == key), None)

    def districts_in(self, state: Optional[str]) -> List[int]:
        return [i for i, d in enumerate(self.districts) if state is None or d['state'] == state]


class DistrictMonitor:
    def __init__(self, predictor: PredictionService):
        self.predictor = predictor
        self._grid: Optional[Grid] = None
        self._grid_lock = threading.Lock()
        self._refresh_lock = asyncio.Lock()
        self._running: Optional[Dict] = None
        self._task: Optional[asyncio.Task] = None
        self._last_failure = 0.0              # monotonic time of the last failed full scan
        self._summary_cache: Tuple[Optional[int], Dict] = (None, {})
        self._scores_cache: Tuple[Optional[int], Dict] = (None, {})
        self._block_centres: Optional[List[Tuple[float, float]]] = None
        self._relief_cache: Tuple[Optional[str], Optional[np.ndarray]] = (None, None)

    # ================================================================== grid
    @staticmethod
    def _signature() -> str:
        """Changes when the districts, the state polygons or the spacing do."""
        h = hashlib.sha1()
        for p in (config.NER_DISTRICTS_PATH, config.NER_STATES_GEOJSON_PATH):
            try:
                h.update(Path(p).read_bytes())
            except OSError:
                h.update(b'missing')
        h.update(f"{config.DISTRICT_SITE_SPACING_DEG:.5f}|{SCHEMA}".encode())
        return h.hexdigest()[:16]

    def cached_grid(self) -> Optional[Grid]:
        """The grid if already built (memory or disk). Never samples the DEM."""
        sig = self._signature()
        if self._grid is not None and self._grid.signature == sig:
            return self._grid
        meta, a = _load_npz(Path(config.DISTRICT_SITES_PATH))
        if meta.get('signature') != sig or 'lat' not in a:
            return None
        self._grid = Grid(sig, meta['districts'], a['lat'], a['lon'], a['slope'], a['elev'],
                          a['dist'], a['is_hq'])
        return self._grid

    def ensure_grid(self) -> Optional[Grid]:
        """
        Build the grid, or top up points whose DEM tile failed last time.
        Blocking: the first build samples ~3.8k DEM tiles (a few minutes).
        """
        with self._grid_lock:
            g = self.cached_grid()
            built = g is None
            if built:
                g = self._build_grid()
                if g is None:
                    return None
            missing = np.flatnonzero(np.isnan(g.slope))
            added = self._sample_terrain(g, missing) if missing.size else 0
            if built or added:
                _save_npz_atomic(Path(config.DISTRICT_SITES_PATH), {
                    'schema': SCHEMA, 'signature': g.signature,
                    'spacing_deg': config.DISTRICT_SITE_SPACING_DEG,
                    'dem': 'AWS Terrain Tiles (Terrarium) z12, Horn 3x3 slope',
                    'district_assignment': ASSIGNMENT_NOTE,
                    'generated_at': _iso(time.time()),
                    'districts': g.districts,
                }, lat=g.lat, lon=g.lon, slope=g.slope, elev=g.elev, dist=g.dist, is_hq=g.is_hq)
            if missing.size:
                logger.info(f"district grid: DEM terrain for {added}/{missing.size} points "
                            f"({missing.size - added} still missing)")
            self._grid = g
            return g

    def _build_grid(self) -> Optional[Grid]:
        regions = region_index()
        if not regions.available:
            logger.warning("No state boundaries — cannot build the district grid; "
                           "run scripts/00_fetch_ner_boundaries.py")
            return None
        step = config.DISTRICT_SITE_SPACING_DEG
        x0, y0, x1, y1 = regions.bounds
        la = np.round(np.arange(math.floor(y0 / step), math.ceil(y1 / step) + 1) * step, 5)
        lo = np.round(np.arange(math.floor(x0 / step), math.ceil(x1 / step) + 1) * step, 5)
        LA, LO = (a.ravel() for a in np.meshgrid(la, lo, indexing='ij'))
        dist = regions.assign_many(LA, LO)
        keep = dist >= 0
        hqs = regions.hqs
        # Every HQ too: the town itself is always scored, however the grid falls.
        lat = np.concatenate([LA[keep], [h['lat'] for h in hqs]])
        lon = np.concatenate([LO[keep], [h['lon'] for h in hqs]])
        g = Grid(
            self._signature(),
            [{'key': district_key(h['state'], h['district']), 'state': h['state'],
              'district': h['district'], 'hq': h['name'], 'lat': h['lat'], 'lon': h['lon']} for h in hqs],
            lat, lon,
            np.full(lat.size, np.nan, dtype=np.float32), np.full(lat.size, np.nan, dtype=np.float32),
            np.concatenate([dist[keep], np.arange(len(hqs))]).astype(np.int16),
            np.concatenate([np.zeros(int(keep.sum()), bool), np.ones(len(hqs), bool)]),
        )
        logger.info(f"district grid: {g.n} points at {step} deg over {len(hqs)} districts")
        return g

    @staticmethod
    def _sample_terrain(g: Grid, idx: np.ndarray) -> int:
        """DEM slope/elevation for grid rows `idx`, filled in place. Returns how many were found."""
        # Own instance with a small cache: this walks thousands of tiles and must
        # not evict the tiles interactive requests are using. Groups go in tile
        # order so edge neighbours are usually still cached.
        terrain = TerrainService(cache_tiles=64)
        # 8 groups x up to 4 tiles each in flight: past requests' default pool of 10.
        terrain._session.mount('https://', HTTPAdapter(pool_connections=2, pool_maxsize=32))
        groups: Dict[tuple, List[int]] = {}
        for i in idx:
            x, y = terrain._pixel(float(g.lat[i]), float(g.lon[i]))
            groups.setdefault((int(y // TILE_PX), int(x // TILE_PX)), []).append(int(i))

        def run(rows):
            return rows, terrain.sample([(float(g.lat[i]), float(g.lon[i])) for i in rows])

        added = 0
        with ThreadPoolExecutor(max_workers=8) as pool:
            for rows, found in pool.map(run, [groups[k] for k in sorted(groups)]):
                for i, t in zip(rows, found):
                    if t is not None:
                        g.slope[i] = round(t['slope_deg'], 1)
                        g.elev[i] = round(t['elevation_m'])
                        added += 1
        return added

    # ================================================================ stores
    def _summary_doc(self) -> Dict:
        path = Path(config.DISTRICT_LIVE_PATH)
        try:
            mtime = path.stat().st_mtime_ns
        except OSError:
            return {}
        if self._summary_cache[0] != mtime:
            doc = _read_json(path)
            self._summary_cache = (mtime, doc if doc.get('schema') == SCHEMA else {})
        return self._summary_cache[1]

    def _scores(self, g: Grid) -> Dict[str, np.ndarray]:
        """Latest score arrays aligned with `g` (fresh NaN arrays when absent/mismatched)."""
        path = Path(config.DISTRICT_SCORES_PATH)
        try:
            mtime = path.stat().st_mtime_ns
        except OSError:
            mtime = None
        if mtime is not None and self._scores_cache[0] == mtime \
                and self._scores_cache[1].get('_sig') == g.signature:
            return self._scores_cache[1]
        meta, a = _load_npz(path) if mtime is not None else ({}, {})
        if meta.get('signature') == g.signature and a.get('score') is not None \
                and a['score'].size == g.n:
            s = dict(a)
        else:
            s = {'score': np.full(g.n, np.nan, np.float32), 'at': np.zeros(g.n, np.int64),
                 'rain24': np.full(g.n, np.nan, np.float32), 'rain7d': np.full(g.n, np.nan, np.float32)}
        s['_sig'] = g.signature
        self._scores_cache = (mtime, s)
        return s

    # =============================================================== refresh
    def refresh_status(self) -> Dict:
        return {"running": self._running is not None, **(self._running or {})}

    def seconds_until_due(self) -> float:
        """Until the next full scan: the 2 h cadence, or the retry delay after a failed one."""
        due = due_in_s(self._summary_doc().get('generated_at'), config.DISTRICT_REFRESH_S)
        retry = self._last_failure + FAILED_SCAN_RETRY_S - time.monotonic() if self._last_failure else 0.0
        return max(0.0, due, retry)

    def start_refresh(self, state: Optional[str] = None) -> Dict:
        """Kick off a live rescore in the background (a full one takes minutes)."""
        if self._running is not None or (self._task and not self._task.done()):
            return {"started": False, "reason": "a live scan is already running",
                    "refresh": self.refresh_status()}
        self._running = {"state": state, "started_at": _iso(time.time())}
        self._task = asyncio.create_task(self._refresh_logged(state))
        return {"started": True, "state": state, "refresh": self.refresh_status()}

    async def _refresh_logged(self, state: Optional[str]):
        try:
            r = await self.refresh(state)
            logger.info(f"district live scan ({state or 'all'}): "
                        + (f"{r['points']} points / {r['blocks']} blocks in {r['seconds']}s"
                           if r.get('available') else f"skipped — {r.get('reason')}"))
        except Exception:  # noqa: BLE001
            logger.exception("district live scan failed")
        finally:
            self._running = None

    async def refresh_all(self) -> Dict:
        """Every district's grid, then the inspector's risk grid."""
        districts = await self.refresh()
        grid = await self.predictor.regenerate_risk_grid()
        return {"available": bool(districts.get("available") or grid.get("available")),
                "districts": districts, "grid": grid}

    async def refresh(self, state: Optional[str] = None, only_if_due: bool = False) -> Dict:
        async with self._refresh_lock:
            if only_if_due and self.seconds_until_due() > 0:
                return {"available": False, "skipped": True, "reason": "not due yet"}
            self._running = {"state": state, "started_at": _iso(time.time())}
            try:
                result = await self._refresh(state)
            except Exception:
                if state is None:
                    self._last_failure = time.monotonic()
                raise
            finally:
                self._running = None
            if state is None:
                self._last_failure = 0.0 if result.get('available') else time.monotonic()
            return result

    async def _refresh(self, state: Optional[str]) -> Dict:
        t0 = time.time()
        p = self.predictor
        if not p.model_loaded:
            return {"available": False, "reason": "Model not loaded — run scripts/03_train_model.py"}
        g = await asyncio.to_thread(self.ensure_grid)
        if g is None:
            return {"available": False,
                    "reason": "no district grid — state boundaries missing "
                              "(run scripts/00_fetch_ner_boundaries.py)"}
        targets = g.districts_in(state)
        if not targets:
            return {"available": False, "reason": f"no districts in state {state!r}"}
        sel = np.concatenate([g.members[d] for d in targets])

        slopes = g.slope[sel].astype(float)
        for k in np.flatnonzero(np.isnan(slopes)):        # DEM tile unavailable
            gs = p._slope_from_grid(float(g.lat[sel[k]]), float(g.lon[sel[k]]))
            slopes[k] = DEFAULT_SLOPE_DEG if gs is None else gs
        # Each point's own DEM elevation and relief (over its 0.01 deg
        # neighbours — the same definition the training rows use).
        elevs = g.elev[sel].astype(float)
        reliefs = (await asyncio.to_thread(self._relief, g))[sel]

        # one live read per block, shared by every point in it
        b = config.DISTRICT_BLOCK_DEG
        bkey = (np.floor(g.lat[sel] / b).astype(np.int64) * 100_000
                + np.floor(g.lon[sel] / b).astype(np.int64))
        _u, inv = np.unique(bkey, return_inverse=True)
        order = np.argsort(inv, kind='stable')
        cuts = np.searchsorted(inv[order], np.arange(_u.size + 1))
        groups = [order[cuts[i]:cuts[i + 1]] for i in range(_u.size)]
        centres = [(float(g.lat[sel[gi]].mean()), float(g.lon[sel[gi]].mean())) for gi in groups]
        if state is None:
            self._block_centres = centres          # what the site-data prefetch keeps warm
        await p.prefetch_seismic(centres)

        def score(ids):
            return asyncio.gather(*(p._off_loop(p._score_block_arrays, centres[i][0], centres[i][1],
                                                slopes[groups[i]], elevs[groups[i]], reliefs[groups[i]])
                                    for i in ids))
        results = list(await score(range(len(groups))))
        # One retry for blocks whose read failed (Open-Meteo answers the odd
        # 503 under load) so they don't sit on the previous scan's scores.
        # Skipped when most blocks failed — that's an outage, not a blip.
        failed_ids = [i for i, r in enumerate(results) if r is None]
        if failed_ids and len(failed_ids) <= len(groups) // 2:
            await asyncio.sleep(BLOCK_RETRY_DELAY_S)
            for i, r in zip(failed_ids, await score(failed_ids)):
                results[i] = r
            logger.info(f"district scan: retried {len(failed_ids)} failed blocks, "
                        f"{sum(results[i] is not None for i in failed_ids)} recovered")

        scores = {k: v.copy() for k, v in (await asyncio.to_thread(self._scores, g)).items() if k != '_sig'}
        now = time.time()
        fresh = np.zeros(g.n, dtype=bool)
        members = set()
        for gi, r in zip(groups, results):
            if r is None:
                continue
            rows = sel[gi]
            scores['score'][rows] = r['risk'].astype(np.float32)
            scores['at'][rows] = int(now)
            scores['rain24'][rows] = r['rain_24h']
            scores['rain7d'][rows] = r['rain_7d']
            fresh[rows] = True
            members.update(r['members'])
        failed = sum(r is None for r in results)
        if not fresh.any():
            # Points keep their previous score AND timestamp, so nothing looks
            # fresher than the data behind it (and it reads stale once too old).
            return {"available": False,
                    "reason": f"all {failed} blocks failed their live read — scores left untouched"}

        doc = await asyncio.to_thread(_read_json, Path(config.DISTRICT_LIVE_PATH))
        if doc.get('schema') != SCHEMA or doc.get('signature') != g.signature:
            doc = {}
        prev = doc.get('districts') or {}
        alert_state = doc.get('alerts') or {}
        touched = [d for d in targets if fresh[g.members[d]].any()]
        summaries = {g.districts[d]['key']: self._summarise(g, d, scores, fresh, now, prev.get(g.districts[d]['key']))
                     for d in touched}
        peaks, counts = {}, {}
        for d in touched:
            rows = g.members[d][fresh[g.members[d]]]
            s = scores['score'][rows]
            i = int(rows[int(np.argmax(s))])
            key = g.districts[d]['key']
            peaks[key] = self._point(g, scores, i, 'riskiest')
            li = _level_idx(s)
            counts[key] = (int(rows.size), int(np.isin(li, [LEVEL_RANK[x] for x in ALERT_LEVELS]).sum()),
                           int((li >= FEED_MIN_RANK).sum()))
        outcome = await self._alert_mode(peaks, counts, alert_state)

        stamp = _iso(now)
        await asyncio.to_thread(_save_npz_atomic, Path(config.DISTRICT_SCORES_PATH),
                                {'signature': g.signature, 'updated_at': stamp},
                                score=scores['score'], at=scores['at'],
                                rain24=scores['rain24'], rain7d=scores['rain7d'])
        valid_keys = {d['key'] for d in g.districts}
        districts = {k: v for k, v in prev.items() if k in valid_keys}
        districts.update(summaries)
        seconds = round(time.time() - t0)
        # Every freshly scored point into the risk database (best-effort).
        scan_id = await asyncio.to_thread(
            self._record_scan, g, scores, np.flatnonzero(fresh), now, state,
            len(groups) - failed, failed, members,
            [self._stats_row(s) for s in summaries.values()], seconds)
        await asyncio.to_thread(_write_json_atomic, Path(config.DISTRICT_LIVE_PATH), {
            'schema': SCHEMA, 'signature': g.signature,
            'generated_at': stamp if state is None else doc.get('generated_at'),
            'updated_at': stamp,
            'spacing_deg': config.DISTRICT_SITE_SPACING_DEG,
            'block_deg': config.DISTRICT_BLOCK_DEG,
            'refresh_s': config.DISTRICT_REFRESH_S,
            'members': sorted(members | set(doc.get('members') or ()) if state else members),
            'last_refresh': {'at': stamp, 'state': state, 'points': int(fresh.sum()),
                             'blocks': len(groups) - failed, 'blocks_failed': failed, 'seconds': seconds},
            'districts': districts,
            'alerts': alert_state,
        })
        alerting = sorted(k for k, v in alert_state.items() if v.get('active'))
        await _push_ws({"type": "district_live", "updated_at": stamp, "state": state,
                        "alerting": alerting, "raised": outcome['raised'], "cleared": outcome['cleared']})
        return {"available": True, "state": state, "points": int(fresh.sum()),
                "districts": len(touched), "blocks": len(groups) - failed, "blocks_failed": failed,
                "generated_at": stamp, "seconds": seconds, "alerting": alerting, "alerts": outcome,
                "db_scan_id": scan_id}

    # ============================================================ site data
    def _relief(self, g: Grid) -> np.ndarray:
        """Per-point relief over the 0.01 deg neighbours, computed once per grid build."""
        sig, arr = self._relief_cache
        if sig != g.signature or arr is None or arr.size != g.n:
            arr = site_data.lattice_relief(g.lat, g.lon, g.elev)
            self._relief_cache = (g.signature, arr)
        return arr

    def block_centres(self) -> List[Tuple[float, float]]:
        """Centres of the scan's weather blocks (as _refresh groups them)."""
        if self._block_centres:
            return self._block_centres
        g = self.cached_grid()
        if g is None:
            return []
        b = config.DISTRICT_BLOCK_DEG
        key = np.floor(g.lat / b).astype(np.int64) * 100_000 + np.floor(g.lon / b).astype(np.int64)
        _u, inv = np.unique(key, return_inverse=True)
        lat_m = np.bincount(inv, weights=g.lat) / np.bincount(inv)
        lon_m = np.bincount(inv, weights=g.lon) / np.bincount(inv)
        return [(float(a), float(o)) for a, o in zip(lat_m, lon_m)]

    async def prefetch_site_data(self) -> Dict:
        """
        Keep the vegetation (MODIS, 8-day cache) and Sentinel-1 (6-day cache)
        readings warm for every scan block, gently — the scan itself only reads
        the cache, so the slow services never hold it up.
        """
        centres = await asyncio.to_thread(self.block_centres)
        sem = asyncio.Semaphore(3)
        done = {"vegetation": 0, "satellite": 0, "blocks": len(centres)}

        async def one(c):
            async with sem:
                v = await asyncio.to_thread(site_data.vegetation, c[0], c[1])
                done["vegetation"] += v.get('status') == 'ok'
                s = await asyncio.to_thread(site_data.satellite_block, self.predictor.satellite_service,
                                            c[0], c[1])
                done["satellite"] += bool(s.get('s1_available'))
        await asyncio.gather(*(one(c) for c in centres))
        return done

    # ========================================================= risk database
    def _store_point_ids(self, g: Grid) -> Optional[np.ndarray]:
        states = np.array([d['state'] for d in g.districts], dtype=object)
        names = np.array([d['district'] for d in g.districts], dtype=object)
        return risk_store.point_ids('district', g.signature, g.lat, g.lon,
                                    state=states[g.dist], district=names[g.dist],
                                    slope=g.slope, elev=g.elev, is_hq=g.is_hq)

    @staticmethod
    def _stats_row(summary: Dict) -> Dict:
        return {'state': summary['state'], 'district': summary['district'], 'level': summary.get('level'),
                **(summary.get('stats') or {}), 'n_scored': summary.get('n_scored')}

    def _record_scan(self, g: Optional[Grid], scores: Optional[Dict], rows: np.ndarray, scanned_at,
                     state: Optional[str], blocks: Optional[int], failed: Optional[int], members,
                     stats: List[Dict], seconds: Optional[int], source: str = 'live') -> Optional[int]:
        """One district scan: per-point scores for `rows` (may be empty) plus per-district `stats`."""
        try:
            ids = self._store_point_ids(g) if g is not None and rows.size else None
            if ids is None:
                rows = np.zeros(0, np.int64)
                ids = np.zeros(0, np.int64)
            return risk_store.record_scan(
                layer='district', point_ids=ids, rows=rows,
                score=scores['score'][rows] if rows.size else [],
                rain24=scores['rain24'][rows] if rows.size else None,
                rain7d=scores['rain7d'][rows] if rows.size else None,
                scanned_at=scanned_at, state=state, source=source, blocks=blocks, blocks_failed=failed,
                seconds=seconds, members=members if rows.size else None, district_stats=stats)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"risk database: district scan not recorded: {e}")
            return None

    def backfill_store(self) -> Dict:
        """
        One-off copy of what predates the database into it: every district's
        scan summaries (district_live.json `history`, max/median/min) and the
        latest scan's per-point scores (district_scores.npz). Per-point scores
        of the older scans were never kept, so those scans are summary-only.
        """
        out = {"summary_scans": 0, "point_rows": 0}
        doc = self._summary_doc()
        g = self.cached_grid()
        # Each point's latest score carries the time of the scan that wrote it, so
        # the npz holds one per-point slice per distinct `at` (e.g. the last full
        # scan for most points, plus a later single-state scan for one state's).
        scores, slices = None, {}
        if g is not None:
            scores = self._scores(g)
            ok = ~np.isnan(scores['score']) & (scores['at'] > 0)
            for ts in np.unique(scores['at'][ok]):
                slices[int(ts)] = np.flatnonzero(ok & (scores['at'] == ts))

        def take_slice(when: datetime) -> np.ndarray:
            ts = next((t for t in slices if abs(t - when.timestamp()) <= 2), None)
            return slices.pop(ts) if ts is not None else np.zeros(0, np.int64)

        districts = list((doc.get('districts') or {}).values())
        groups: Dict[str, List[Dict]] = {}
        for v in districts:
            for h in v.get('history') or []:
                groups.setdefault(h['at'], []).append({
                    'state': v['state'], 'district': v['district'], 'level': level_of(h.get('max', 0.0)),
                    'max': h.get('max'), 'median': h.get('median'), 'min': h.get('min'),
                })
        full = {(v['state'], v['district']): v for v in districts}
        n_districts = len(g.districts) if g is not None else len(districts)
        for at in sorted(groups, key=lambda a: _parse_iso(a) or datetime.min.replace(tzinfo=timezone.utc)):
            when = _parse_iso(at)
            if when is None:
                continue
            stats = []
            for s in groups[at]:
                v = full.get((s['state'], s['district']))
                scored = _parse_iso(v.get('scored_at')) if v else None
                # A district's own summary holds the full stats (mean, p90, level,
                # counts) of its most recent scan; older scans only have the history row.
                stats.append(self._stats_row(v) if scored and abs((scored - when).total_seconds()) <= 2 else s)
            rows = take_slice(when)
            states = {s['state'] for s in stats}
            scan_state = next(iter(states)) if len(states) == 1 and len(stats) < n_districts else None
            if self._record_scan(g, scores, rows, when, scan_state, None, None, doc.get('members'),
                                 stats, None, source='import') is not None:
                out["summary_scans"] += 1
                out["point_rows"] += int(rows.size)
        for ts in sorted(slices):          # per-point slices with no matching summary
            if self._record_scan(g, scores, slices[ts], ts, None, None, None, doc.get('members'),
                                 [], None, source='import') is not None:
                out["point_rows"] += int(slices[ts].size)
        return out

    # ============================================================= summaries
    @staticmethod
    def _point(g: Grid, scores: Dict, i: int, kind: str) -> Dict:
        s = float(scores['score'][i])
        slope, elev = g.slope[i], g.elev[i]
        d = g.districts[int(g.dist[i])]
        return {
            'kind': kind, 'index': i, 'state': d['state'], 'district': d['district'],
            'lat': round(float(g.lat[i]), 5), 'lon': round(float(g.lon[i]), 5),
            'score': round(s, 4), 'level': level_of(s),
            'slope_deg': None if np.isnan(slope) else round(float(slope), 1),
            'elevation_m': None if np.isnan(elev) else int(elev),
            'rain_24h': None if np.isnan(scores['rain24'][i]) else round(float(scores['rain24'][i]), 1),
            'rain_7d': None if np.isnan(scores['rain7d'][i]) else round(float(scores['rain7d'][i]), 1),
            'scored_at': _iso(scores['at'][i]),
            'is_hq': bool(g.is_hq[i]),
        }

    def _summarise(self, g: Grid, d: int, scores: Dict, fresh: np.ndarray, now: float,
                   prev: Optional[Dict]) -> Dict:
        rows = g.members[d]
        info = g.districts[d]
        s_all, at_all = scores['score'][rows], scores['at'][rows]
        scored = ~np.isnan(s_all)
        # Hotspots come from scores that are still fresh whenever any are, so a
        # block whose read failed for hours can't stand in as "riskiest".
        recent = scored & (now - at_all <= config.DISTRICT_STALE_AFTER_S)
        pool = rows[recent] if recent.any() else rows[scored]
        s = scores['score'][pool]
        med = float(np.median(s))
        pick = {'riskiest': int(pool[np.argmax(s)]), 'safest': int(pool[np.argmin(s)]),
                'moderate': int(pool[np.argmin(np.abs(s - med))])}
        hot = {}
        for kind in KINDS:
            h = self._point(g, scores, pick[kind], kind)
            before = ((prev or {}).get('hotspots') or {}).get(kind)
            if before:
                h['prev'] = {k: before.get(k) for k in ('score', 'lat', 'lon', 'scored_at')}
                h['delta'] = round(h['score'] - before['score'], 4)
                h['moved_km'] = round(_km(before['lat'], before['lon'], h['lat'], h['lon']), 2)
            else:
                h['prev'], h['delta'], h['moved_km'] = None, None, None
            hot[kind] = h
        lv = np.bincount(_level_idx(s_all[scored]), minlength=len(BAND_NAMES))
        history = list((prev or {}).get('history') or [])
        history.append({'at': _iso(now), 'max': round(float(s.max()), 4),
                        'median': round(med, 4), 'min': round(float(s.min()), 4)})
        hq_rows = rows[g.is_hq[rows]]
        hq_elev = g.elev[hq_rows[0]] if hq_rows.size else np.nan
        return {
            'key': info['key'], 'state': info['state'], 'district': info['district'],
            'hq': info['hq'], 'lat': info['lat'], 'lon': info['lon'],
            'hq_elevation_m': None if np.isnan(hq_elev) else int(hq_elev),
            'n_points': int(rows.size), 'n_scored': int(scored.sum()),
            'n_fresh': int(fresh[rows].sum()),
            'bbox': [round(float(g.lon[rows].min()), 4), round(float(g.lat[rows].min()), 4),
                     round(float(g.lon[rows].max()), 4), round(float(g.lat[rows].max()), 4)],
            'level': hot['riskiest']['level'],
            'stats': {'max': round(float(s.max()), 4), 'min': round(float(s.min()), 4),
                      'median': round(med, 4), 'mean': round(float(s.mean()), 4),
                      'p90': round(float(np.percentile(s, 90)), 4)},
            'bands': {name: int(lv[i]) for i, name in enumerate(BAND_NAMES)},
            'hotspots': hot,
            'history': history[-HISTORY_LEN:],
            'scored_at': _iso(at_all[scored].max()),
            'oldest_scored_at': _iso(at_all[scored].min()),
        }

    # ============================================================ alert mode
    async def _alert_mode(self, peaks: Dict[str, Dict], counts: Dict[str, Tuple[int, int]],
                          alert_state: Dict[str, Dict]) -> Dict:
        """
        Update each scanned district's alert state (in place) from its riskiest
        FRESHLY scored point — a district whose blocks all failed keeps its
        previous state rather than being cleared or raised on stale numbers.
        `peaks[key]` is that point; `counts[key]` = (fresh points, of them at
        alert level, of them at feed level or above).

        Feed tier: a district whose riskiest point is at FEED_ALERT_MIN_LEVEL
        (HIGH) or above is listed in the alert feed when it first gets there,
        when it escalates, and again every DISTRICT_ALERT_REPEAT_S while it
        stays. Below ALERT_LEVELS that listing is all that happens — no phone
        call or SMS. Its state lives in alert_state[k]['watch'], separate from
        alert mode, so HIGH never puts a district "in alert".
        """
        now = datetime.now(timezone.utc)
        now_iso = now.isoformat()
        raised, cleared, listed = [], [], []
        for k, peak in peaks.items():
            level = level_of(peak['score'])
            prev = alert_state.get(k) or {}
            was = prev.get('level') if prev.get('active') else None
            n_fresh, n_alert, n_feed = counts.get(k, (0, 0, 0))

            # ---- feed tier (watch) — evaluated for every district
            pw = prev.get('watch') or {}
            was_w = pw.get('level') if pw.get('active') else None
            if LEVEL_RANK[level] >= FEED_MIN_RANK:
                last_w = _parse_iso(pw.get('last_feed_at'))
                w_escalated = was_w is None or LEVEL_RANK[level] > LEVEL_RANK.get(was_w, -1)
                w_due = last_w is None or (now - last_w).total_seconds() >= config.DISTRICT_ALERT_REPEAT_S
                watch = {**pw, 'active': True, 'level': level,
                         'since': pw.get('since') if was_w else now_iso, 'cleared_at': None}
                # SEVERE+ is announced by alert mode below (with dispatch); only
                # the levels under it get a feed-only entry here.
                if level not in ALERT_LEVELS and (w_escalated or w_due):
                    watch['last_feed_at'] = now_iso
                    listed.append((k, peak, level, n_fresh, n_feed))
                elif level in ALERT_LEVELS:
                    watch['last_feed_at'] = now_iso
            elif was_w:
                watch = {**pw, 'active': False, 'level': level, 'cleared_at': now_iso}
            else:
                watch = pw or None
            if watch is not None:
                prev = {**prev, 'watch': watch}
                alert_state[k] = prev
            if level in ALERT_LEVELS:
                last = _parse_iso(prev.get('last_alert_at'))
                escalated = was is None or LEVEL_RANK[level] > LEVEL_RANK[was]
                due = last is None or (now - last).total_seconds() >= config.DISTRICT_ALERT_REPEAT_S
                entry = {**prev, 'active': True, 'level': level,
                         'since': prev.get('since') if was else now_iso,
                         'cleared_at': None, 'peak': peak, 'evaluated_at': now_iso,
                         'sites_scored': n_fresh, 'sites_in_alert': n_alert}
                if escalated or due:
                    entry['last_alert_at'] = now_iso
                    raised.append((k, entry))
                alert_state[k] = entry
            elif was:
                alert_state[k] = {**prev, 'active': False, 'level': level, 'cleared_at': now_iso,
                                  'peak': peak, 'evaluated_at': now_iso}
                cleared.append(k)
            elif k in alert_state:
                alert_state[k] = {**prev, 'active': False, 'level': level, 'evaluated_at': now_iso}

        dispatch = await self._dispatch(raised) if raised else None
        for k, entry in raised:
            p = entry['peak']
            score100 = p['score'] * 100
            slope = p['slope_deg'] if p.get('slope_deg') is not None else DEFAULT_SLOPE_DEG
            rain = p.get('rain_24h') or 0.0
            stored = data_processor.push_alert({
                'level': entry['level'],
                'title': f"{p['district']} district, {p['state']} — live peak {score100:.0f}/100",
                'message': (
                    f"{entry['sites_in_alert']} of {entry['sites_scored']} live points in "
                    f"{p['district']} are SEVERE or worse. Riskiest {score100:.0f}/100 at "
                    f"{p['lat']:.4f}, {p['lon']:.4f} (slope {slope:.0f}°, {rain:.1f} mm/24h, "
                    f"{p.get('rain_7d') or 0:.0f} mm/7d). "
                    + PredictionService._recommendation(entry['level'], rain, slope)
                ),
                'location': f"{p['district']} District, {p['state']}",
                'latitude': p['lat'], 'longitude': p['lon'],
                'dispatch': {'mode': dispatch.get('mode'), 'success': bool(dispatch.get('success'))},
                'source': 'district_live', 'district': p['district'], 'state': p['state'],
            })
            entry['last_alert_id'] = stored['id']
            await _push_ws({"type": "alert", "alert": stored})

        # Feed-only entries (HIGH): listed with the riskiest point's location so
        # the feed can open the map there. Deliberately no dispatch.
        for k, p, level, n_fresh, n_feed in listed:
            score100 = p['score'] * 100
            slope = p['slope_deg'] if p.get('slope_deg') is not None else DEFAULT_SLOPE_DEG
            rain = p.get('rain_24h') or 0.0
            stored = data_processor.push_alert({
                'level': level,
                'title': f"{p['district']} district, {p['state']} — live peak {score100:.0f}/100",
                'message': (
                    f"{n_feed} of {n_fresh} live points in {p['district']} are {level} or worse. "
                    f"Riskiest {score100:.0f}/100 at {p['lat']:.4f}, {p['lon']:.4f} (slope {slope:.0f}°, "
                    f"{rain:.1f} mm/24h, {p.get('rain_7d') or 0:.0f} mm/7d). "
                    + PredictionService._recommendation(level, rain, slope)
                ),
                'location': f"{p['district']} District, {p['state']}",
                'latitude': p['lat'], 'longitude': p['lon'],
                'source': 'district_live', 'district': p['district'], 'state': p['state'],
                'channel': 'feed',
            })
            if (alert_state.get(k) or {}).get('watch') is not None:
                alert_state[k]['watch']['last_feed_id'] = stored['id']
            await _push_ws({"type": "alert", "alert": stored})

        if raised or cleared or listed:
            logger.warning(f"alert mode: raised {[k for k, _ in raised]} cleared {cleared} "
                           f"feed-listed {[k for k, *_ in listed]}")
        return {"raised": [k for k, _ in raised], "cleared": cleared,
                "listed": [k for k, *_ in listed],
                "dispatch": None if dispatch is None else {
                    k: dispatch.get(k) for k in ('attempted', 'success', 'mode', 'reason', 'detail')}}

    @staticmethod
    async def _dispatch(raised: List[tuple]) -> Dict:
        """One phone dispatch per scan for every newly alerting district."""
        settings = data_processor.get_settings()
        if not (config.AUTO_ALERT_ON_HIGH_RISK and settings.get('auto_alerts', True)):
            return {"attempted": False, "success": False, "mode": "disabled",
                    "reason": "auto alerts are off (AUTO_ALERT_ON_HIGH_RISK / Settings)"}
        worst = max((e['level'] for _, e in raised), key=LEVEL_RANK.get)
        parts = [f"{e['level']} {e['peak']['district']} ({e['peak']['state']}) {e['peak']['score'] * 100:.0f}"
                 for _, e in raised]
        body = (f"LEWS live district alert - {len(parts)} district(s): " + "; ".join(parts[:8])
                + (f"; +{len(parts) - 8} more" if len(parts) > 8 else ""))
        result = await alert_service.send_alert(
            body, risk_level=worst,
            include_call=bool(settings.get('voice_alerts', False)) or worst == "CRITICAL",
            include_sms=True,
        )
        return {"attempted": True, **result}

    # ================================================================= views
    def auto_dispatch_status(self) -> Dict:
        settings = data_processor.get_settings()
        enabled = bool(config.AUTO_ALERT_ON_HIGH_RISK and settings.get('auto_alerts', True))
        return {"enabled": enabled, "channel": alert_service.mode,
                "voice": bool(settings.get('voice_alerts', False)),
                "levels": list(config.ALERT_LEVELS),
                "repeat_s": config.DISTRICT_ALERT_REPEAT_S}

    @staticmethod
    def _with_freshness(summary: Dict, alert: Optional[Dict], now: float) -> Dict:
        a = alert or {}
        hot = {k: {**h, **freshness(h.get('scored_at'), now)} for k, h in summary['hotspots'].items()}
        return {
            **summary, 'hotspots': hot, **freshness(summary.get('scored_at'), now),
            'alert': {'active': bool(a.get('active')), 'level': a.get('level') if a.get('active') else None,
                      'since': a.get('since') if a.get('active') else None,
                      'last_alert_at': a.get('last_alert_at'), 'cleared_at': a.get('cleared_at')},
        }

    def snapshot(self, state: Optional[str] = None) -> Dict:
        doc = self._summary_doc()
        if not doc.get('districts'):
            return {"available": False,
                    "reason": "no live scan yet — the first one builds the district grid "
                              "(samples the DEM once, a few minutes) and then scores every point",
                    "refresh": self.refresh_status(), "refresh_s": config.DISTRICT_REFRESH_S}
        now = time.time()
        alerts = doc.get('alerts') or {}
        districts = sorted((self._with_freshness(v, alerts.get(k), now)
                            for k, v in doc['districts'].items() if state is None or v['state'] == state),
                           key=lambda d: (d['state'], d['district']))
        alerting = sorted((d for d in districts if d['alert']['active']),
                          key=lambda d: (-LEVEL_RANK.get(d['alert']['level'], 0),
                                         -d['hotspots']['riskiest']['score']))
        gen = doc.get('generated_at')
        return {
            "available": True,
            "generated_at": gen,
            "updated_at": doc.get('updated_at'),
            "next_scan_at": _iso(_parse_iso(gen).timestamp() + config.DISTRICT_REFRESH_S) if gen else None,
            "refresh_s": config.DISTRICT_REFRESH_S,
            "stale_after_s": config.DISTRICT_STALE_AFTER_S,
            "last_refresh": doc.get('last_refresh'),
            "spacing_deg": doc.get('spacing_deg'),
            "block_deg": doc.get('block_deg'),
            "members": doc.get('members') or [],
            "district_assignment": ASSIGNMENT_NOTE,
            "point_count": sum(d['n_points'] for d in districts),
            "scored_count": sum(d['n_scored'] for d in districts),
            "district_count": len(districts),
            "stale_districts": [d['key'] for d in districts if d['stale']],
            "alerting": [d['key'] for d in alerting],
            "auto_dispatch": self.auto_dispatch_status(),
            "refresh": self.refresh_status(),
            "districts": districts,
        }

    def hotspots(self, state: Optional[str] = None, district: Optional[str] = None) -> List[Dict]:
        """Every district's riskiest / moderate / safest point, riskiest first."""
        doc = self._summary_doc()
        now = time.time()
        out = [{**h, 'id': f"{v['key']}::{kind}", **freshness(h.get('scored_at'), now)}
               for v in (doc.get('districts') or {}).values()
               if (state is None or v['state'] == state) and (district is None or v['district'] == district)
               for kind, h in v['hotspots'].items()]
        return sorted(out, key=lambda h: -h['score'])

    def points(self, state: str, district: str) -> Dict:
        """Every grid point of one district with its latest live score (for checking the hotspots)."""
        g = self.cached_grid()
        d = g.index_of(district_key(state, district)) if g else None
        if d is None:
            return {"available": False, "reason": "unknown district or grid not built"}
        rows = g.members[d]
        s = self._scores(g)
        score = s['score'][rows]
        return {
            "available": True, "state": state, "district": district, "count": int(rows.size),
            "lat": np.round(g.lat[rows], 5).tolist(), "lon": np.round(g.lon[rows], 5).tolist(),
            "score": [None if np.isnan(x) else round(float(x), 4) for x in score],
            "scored_at": [None if t == 0 else _iso(t) for t in s['at'][rows].tolist()],
        }

    def live_field(self, cell_deg: float = 0.05) -> Dict:
        """
        The live risk field for the map: in every cell_deg x cell_deg cell, the
        point with the highest latest score, plus its percentile rank among ALL
        scored points of the scan (so 'top 5% right now' can be drawn even when
        no point reaches an absolute HIGH+ band).
        """
        g = self.cached_grid()
        if g is None:
            return {"available": False, "reason": "district grid not built yet"}
        s = self._scores(g)
        key = (round(cell_deg, 4), self._scores_cache[0], g.signature)
        cached = getattr(self, "_field_cache", None)
        if cached and cached[0] == key:
            return cached[1]
        score = s['score']
        idx = np.flatnonzero(~np.isnan(score))
        if idx.size == 0:
            return {"available": False, "reason": "no scored points yet - the first scan is still running"}
        sc = score[idx].astype(float)
        order = np.argsort(sc, kind='stable')
        rank = np.empty(sc.size, np.float64)
        rank[order] = (np.arange(sc.size) + 1) / sc.size          # 1.0 = the riskiest point
        ci = np.floor(g.lat[idx] / cell_deg).astype(np.int64)
        cj = np.floor(g.lon[idx] / cell_deg).astype(np.int64)
        ck = ci * 100_000 + cj
        o = np.lexsort((-sc, ck))                                  # by cell, highest score first
        first = np.ones(o.size, bool)
        first[1:] = ck[o][1:] != ck[o][:-1]
        pick = o[first]
        rows = idx[pick]
        ats = s['at'][idx]
        out = {
            "available": True, "cell_deg": cell_deg, "points_scored": int(idx.size), "cells": int(pick.size),
            "scored_at": _iso(int(ats.max())) if ats.size and ats.max() > 0 else None,
            "score_quantiles": {q: round(float(np.quantile(sc, p)), 4)
                                for q, p in (("p50", .5), ("p80", .8), ("p95", .95), ("max", 1.0))},
            "districts": [{"state": d['state'], "district": d['district']} for d in g.districts],
            "lat": np.round(g.lat[rows], 4).tolist(), "lon": np.round(g.lon[rows], 4).tolist(),
            "score": np.round(sc[pick], 4).tolist(), "pct": np.round(rank[pick], 4).tolist(),
            "district_index": g.dist[rows].astype(int).tolist(),
        }
        self._field_cache = (key, out)
        return out

    def ranked_areas(self) -> List[Dict]:
        """The map's pins (/predict/high-risk-areas): each district's three live points."""
        return [{
            'id': f"pt-{h['id']}",
            'name': f"{h['district']} · {h['kind']} point",
            'kind': h['kind'], 'district': h['district'], 'state': h['state'],
            'latitude': h['lat'], 'longitude': h['lon'],
            'slope_deg': h['slope_deg'], 'elevation_m': h['elevation_m'],
            'source': 'district_live',
            'probability': h['score'], 'risk_level': h['level'], 'as_of': h['scored_at'],
            'stale': h['stale'], 'delta': h.get('delta'), 'moved_km': h.get('moved_km'),
            'rain_24h': h['rain_24h'], 'rain_7d': h['rain_7d'],
        } for h in self.hotspots()]

    def totals(self) -> Dict:
        """Point counts and the band split over every scored point (dashboard)."""
        g = self.cached_grid()
        if g is None:
            return {"points": None, "scored": None, "bands": None}
        s = self._scores(g)['score']
        scored = s[~np.isnan(s)]
        lv = np.bincount(_level_idx(scored), minlength=len(BAND_NAMES))
        return {"points": g.n, "scored": int(scored.size),
                "bands": {name: int(lv[i]) for i, name in enumerate(BAND_NAMES)}}

    def alerting_count(self) -> Optional[int]:
        doc = self._summary_doc()
        if not doc.get('districts'):
            return None
        return sum(1 for v in (doc.get('alerts') or {}).values() if v.get('active'))
