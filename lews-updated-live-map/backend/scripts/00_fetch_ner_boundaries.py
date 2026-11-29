#!/usr/bin/env python3
"""
One-time: build data/raw/ner_states.geojson — real state boundaries for the
eight North-Eastern states plus West Bengal — from Natural Earth's 1:10m
admin-1 layer (public domain, https://www.naturalearthdata.com/).

Used by app/services/regions.py to decide which state a point is actually in.
The inventory's own `state` column cannot be trusted for that: it labels
Myanmar (Hpakant, Kachin), Bhutan (Punakha), Tibet (Lhasa), Bangladesh
(Chittagong) and Kolkata events as NER states.

Usage:
    python scripts/00_fetch_ner_boundaries.py
"""
import json
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.core.config import config

SOURCE = ("https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/"
          "geojson/ne_10m_admin_1_states_provinces.geojson")
STATES = {
    "Arunachal Pradesh", "Assam", "Manipur", "Meghalaya", "Mizoram",
    "Nagaland", "Sikkim", "Tripura", "West Bengal",
}


def main() -> int:
    out = Path(config.NER_STATES_GEOJSON_PATH)
    print(f"Downloading Natural Earth admin-1 (~40 MB) from\n  {SOURCE}")
    r = requests.get(SOURCE, timeout=300)
    r.raise_for_status()
    src = r.json()

    features = []
    for f in src.get("features", []):
        p = f.get("properties") or {}
        if p.get("admin") == "India" and p.get("name") in STATES:
            features.append({
                "type": "Feature",
                "properties": {"name": p["name"]},
                "geometry": f["geometry"],
            })
    found = {f["properties"]["name"] for f in features}
    missing = STATES - found
    if missing:
        print(f"FAILED: states not found in source: {sorted(missing)}")
        return 1

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "type": "FeatureCollection",
        "name": "ner_states",
        "source": "Natural Earth 1:10m admin-1 states/provinces (public domain)",
        "features": sorted(features, key=lambda f: f["properties"]["name"]),
    }), encoding="utf-8")
    print(f"Wrote {len(features)} states -> {out} ({out.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
