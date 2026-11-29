"""
SDMA directory (state / district disaster-management contacts for the NE
region) and the recorded-landslide layer for the main map.

Calls are NEVER placed to the authorities: every "call" rings the configured
ALERT_PHONE_NUMBER and announces which authority / number it was meant for
(services/alerts.py call_rerouted). The directory is data/raw/sdma_directory.json,
compiled with a source link and source type per number.
"""
import json
import logging
import math
import re
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from ..core.config import config
from .regions import region_index

logger = logging.getLogger(__name__)

DIRECTORY_PATH = Path(config.RAW_DIR) / "sdma_directory.json"
GSI_PATH = Path(config.PROCESSED_DIR) / "inventory_cleaned.csv"
NASA_PATH = Path(config.RAW_DIR) / "ner_landslides.csv"
CALL_COOLDOWN_S = 60.0
READ_KW = dict(keep_default_na=False, na_values=[""], low_memory=False)


def _s(v) -> Optional[str]:
    """Text or None: CSV blanks read as NaN, which is truthy and not valid JSON."""
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return None
    t = re.sub(r"\s+", " ", str(v)).strip()
    return t or None


def speak_number(number: str) -> str:
    """'03592-201145' -> '0 3 5 9 2, 2 0 1 1 4 5' so text-to-speech reads digits."""
    parts = re.split(r"[-\s]+", number.strip())
    return ", ".join(" ".join(ch for ch in p if ch.isdigit()) for p in parts if p)


class SdmaService:
    def __init__(self):
        self._lock = threading.Lock()
        self._dir = None
        self._mtime = None
        self._last_call: Dict[str, float] = {}
        self._slides = None

    # ------------------------------------------------------------- directory
    def directory(self) -> Dict:
        with self._lock:
            mtime = DIRECTORY_PATH.stat().st_mtime
            if self._dir is None or mtime != self._mtime:
                self._dir = json.loads(DIRECTORY_PATH.read_text(encoding="utf-8"))
                self._mtime = mtime
            return self._dir

    def _index(self) -> Dict[str, Tuple[Dict, Optional[str], str, Optional[str]]]:
        """contact id -> (contact, state, scope, district)."""
        d = self.directory()
        out = {}
        for c in d["national"]:
            out[c["id"]] = (c, None, "national", None)
        for c in d["generic"]:
            out[c["id"]] = (c, None, "generic", None)
        for state, e in d["states"].items():
            for c in e["contacts"]:
                out[c["id"]] = (c, state, "state", None)
            for dist, cs in (e.get("districts") or {}).items():
                for c in cs:
                    out[c["id"]] = (c, state, "district", dist)
        return out

    def for_point(self, lat: float, lon: float) -> Dict:
        d = self.directory()
        loc = region_index().locate(lat, lon)
        state = loc.get("state")
        hq = loc.get("nearest_hq") or {}
        district = hq.get("district") if state else None
        entry = d["states"].get(state) if state else None
        return {
            "latitude": lat, "longitude": lon, "in_region": bool(state), "state": state,
            "district": district, "nearest_hq": hq,
            "authority": entry,
            "district_contacts": (entry.get("districts") or {}).get(district, []) if entry and district else [],
            "generic": d["generic"], "national": d["national"],
            "checked_on": d["checked_on"], "note": d["note"],
        }

    # ------------------------------------------------------------------ call
    def cooldown_remaining(self, contact_id: str) -> float:
        last = self._last_call.get(contact_id)
        return 0.0 if last is None else max(0.0, CALL_COOLDOWN_S - (time.monotonic() - last))

    def mark_called(self, contact_id: str):
        self._last_call[contact_id] = time.monotonic()

    def prepare_call(self, contact_id: str, lat: Optional[float], lon: Optional[float],
                     site_name: Optional[str], risk_level: Optional[str],
                     probability: Optional[float]) -> Dict:
        idx = self._index()
        if contact_id not in idx:
            raise ValueError(f"unknown contact id '{contact_id}'")
        contact, state, scope, district = idx[contact_id]
        d = self.directory()
        authority = d["states"][state] if state else None
        where_state, where_district = state, district
        if lat is not None and lon is not None:
            loc = self.for_point(lat, lon)
            where_state = loc["state"] or where_state
            where_district = loc["district"] or where_district
        who = f"{authority['short']}, {authority['authority']}" if authority else contact["label"]
        bits = [
            "This is the Landslide Early Warning System.",
            f"This call was meant for {who}: {contact['label']}, number {speak_number(contact['number'])}.",
            "LEWS does not dial authorities directly, so the call has been rerouted to you.",
        ]
        if risk_level:
            bits.append(f"{risk_level.lower()} landslide risk"
                        + (f", {round(probability * 100)} percent" if probability is not None else "") + ".")
        place = []
        if site_name:
            place.append(site_name)
        if where_district:
            place.append(f"{where_district} district")
        if where_state:
            place.append(where_state)
        if place:
            bits.append("Location: " + ", ".join(place) + ".")
        if lat is not None and lon is not None:
            bits.append(f"Coordinates {abs(lat):.3f} {'north' if lat >= 0 else 'south'}, "
                        f"{abs(lon):.3f} {'east' if lon >= 0 else 'west'}.")
        return {
            "spoken": " ".join(bits),
            "intended": {"contact_id": contact_id, "label": contact["label"], "number": contact["number"],
                         "authority": authority["authority"] if authority else None,
                         "short": authority["short"] if authority else None,
                         "scope": scope, "state": state, "district": district,
                         "source": contact.get("source"), "source_type": contact.get("source_type")},
            "where": {"state": where_state, "district": where_district, "site_name": site_name,
                      "latitude": lat, "longitude": lon},
        }

    # -------------------------------------------------------- recorded slides
    def recorded_landslides(self) -> Dict:
        with self._lock:
            if self._slides is not None:
                return self._slides
            feats: List[Dict] = []
            if GSI_PATH.exists():
                g = pd.read_csv(GSI_PATH, **READ_KW)
                g = g[g["latitude"].notna() & g["longitude"].notna()]
                for r in g.itertuples(index=False):
                    if not (math.isfinite(r.latitude) and math.isfinite(r.longitude)):
                        continue
                    feats.append({"type": "Feature",
                                  "geometry": {"type": "Point", "coordinates": [round(r.longitude, 5), round(r.latitude, 5)]},
                                  "properties": {"src": "gsi", "name": _s(r.slide_name), "state": _s(r.state),
                                                 "district": _s(r.district), "material": _s(r.material),
                                                 "movement": _s(r.movement), "id": _s(r.slide_no)}})
            n_gsi = len(feats)
            if NASA_PATH.exists():
                n = pd.read_csv(NASA_PATH, **READ_KW)
                for r in n.itertuples(index=False):
                    if not (math.isfinite(r.latitude) and math.isfinite(r.longitude)):
                        continue
                    feats.append({"type": "Feature",
                                  "geometry": {"type": "Point", "coordinates": [round(r.longitude, 5), round(r.latitude, 5)]},
                                  "properties": {"src": "nasa", "name": _s(r.title),
                                                 "state": _s(r.state), "date": _s(r.date),
                                                 "trigger": _s(r.trigger), "size": _s(r.size),
                                                 "fatalities": int(r.fatalities) if pd.notna(r.fatalities) else None,
                                                 "id": _s(r.id)}})
            self._slides = {"type": "FeatureCollection", "features": feats,
                            "counts": {"gsi": n_gsi, "nasa": len(feats) - n_gsi},
                            "sources": {"gsi": "GSI field-validated landslide inventory (no dates)",
                                        "nasa": "NASA Global Landslide Catalog, NE India 2007-2017"}}
            logger.info("recorded landslides: %d GSI + %d NASA", n_gsi, len(feats) - n_gsi)
            return self._slides


sdma_service = SdmaService()
