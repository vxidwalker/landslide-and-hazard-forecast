#!/usr/bin/env python3
"""
Step 2 (OPTIONAL): dump a flat copy of the primary inventory for inspection.

NOTE: the training pipeline does NOT read this file. `ModelTrainer.load_data_from_csv`
reads data/raw/kaggle_dataset.csv, data/raw/landslide_unified.csv and
data/processed/temporal_dataset.csv directly. This step exists only so a human
can eyeball the merged inventory; it used to be presented as a required step
whose output nothing consumed.

Run 05 and 06 before 03 — see the header of 01_collect_training_data.py.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.services.data_processor import data_processor


def main():
    print("=" * 70)
    print("STEP 2 (optional): EXPORT INVENTORY SNAPSHOT")
    print("=" * 70)

    df = data_processor.generate_training_dataset()
    if df.empty:
        print("\nFailed: no inventory to export.")
        return 1

    out = data_processor.processed_dir / 'training_dataset.csv'
    print(f"\nExported {len(df)} records -> {out}")
    print(f"Columns: {list(df.columns)[:12]}")
    print("\nThis file is for inspection only; training does not read it.")
    print("Next: python scripts/05_build_temporal_dataset.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
