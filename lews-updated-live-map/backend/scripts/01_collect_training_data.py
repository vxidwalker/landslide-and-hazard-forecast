#!/usr/bin/env python3
"""
Step 1: inspect the raw inventories.

Read-only. It reports what is present under data/raw/ and what the later steps
will be able to use. It writes nothing.

Pipeline order (the numbering used to be misleading — 05 and 06 build the
datasets that 03 consumes, so running 01..04 in order produced a model with no
temporal or forecast data at all):

    01  inspect raw inventories            (this script)
    05  build the temporal dataset         -> data/processed/temporal_dataset.csv
    06  build the forecast dataset         -> data/processed/forecast_dataset.csv
    03  train the ensemble                 -> data/models/model.pkg + metrics.json
    04  smoke-test the trained ensemble
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.core.config import config
from app.services.data_processor import data_processor


def main():
    print("=" * 70)
    print("STEP 1: INSPECT RAW TRAINING DATA")
    print("=" * 70)

    print("\n[1/3] Landslide inventory...")
    landslide_df = data_processor.load_landslide_csv()
    if landslide_df.empty:
        print("\nERROR: no inventory found.")
        print(f"Place CSV files in: {config.RAW_DIR}")
        print("  - landslide_unified.csv / ner_landslides.csv / landslide_events.csv")
        print("  - kaggle_dataset.csv")
        return 1
    print(f"  {len(landslide_df)} records")
    print(f"  columns: {list(landslide_df.columns)[:12]}")

    print("\n[2/3] Kaggle geotechnical dataset...")
    kaggle_df = data_processor.load_kaggle_dataset()
    if kaggle_df.empty:
        print("  not found — the tabular members will train on the unified set only")
    else:
        print(f"  {len(kaggle_df)} records")
        missing = [c for c in config.TRAINING_FEATURE_COLS
                   if c not in kaggle_df.columns
                   and c.title() not in kaggle_df.columns]
        print(f"  snapshot columns present: {len(config.TRAINING_FEATURE_COLS) - len(missing)}"
              f"/{len(config.TRAINING_FEATURE_COLS)}")

    print("\n[3/3] Derived datasets...")
    for label, path in (
        ("temporal (script 05)", Path(config.TEMPORAL_DATASET_PATH)),
        ("forecast (script 06)", Path(config.FORECAST_DATASET_PATH)),
        ("model package", Path(config.OUTPUT_MODEL_PATH)),
        ("metrics", Path(config.MODEL_METRICS_PATH)),
    ):
        print(f"  {label:<22} {'present' if path.exists() else 'MISSING'}  {path}")

    print("\n" + "=" * 70)
    print("Next: python scripts/05_build_temporal_dataset.py --limit 300")
    print("      python scripts/06_build_forecast_dataset.py --limit 300")
    print("      python scripts/03_train_model.py")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
