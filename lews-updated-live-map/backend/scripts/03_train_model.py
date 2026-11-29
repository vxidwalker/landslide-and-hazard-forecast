#!/usr/bin/env python3
"""
Train the ensemble.

Reads (all optional, but the attention members need 05/06 to have run):
    data/raw/kaggle_dataset.csv            snapshot features, balanced
    data/raw/landslide_unified.csv         snapshot features, non-synthetic rows
    data/processed/temporal_dataset.csv    snapshot + real precursor windows (05)
    data/processed/forecast_dataset.csv    lead-time labelled windows       (06)

Writes:
    data/models/model.pkg
    data/models/metrics.json               real held-out metrics, served by the API
"""
import argparse
import logging
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format='%(levelname)s %(name)s: %(message)s')

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.core.config import config
from app.services.model_training import ModelTrainer


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--unified', default=None, help='override the unified CSV path')
    args = ap.parse_args()

    print("=" * 70)
    print("TRAIN MODEL - Multi-Source Landslide Ensemble (NER India)")
    print("  * synthetic / jittered positives REMOVED")
    print("  * risk_grid label-leakage samples REMOVED")
    print("  * NER constant-feature positives REMOVED (rainfall==150.0 identified the label)")
    print("  * precursor columns are no longer zero-filled for legacy sources")
    print("    (the zero pattern identified the source, and the source predicted the label)")
    print("=" * 70)
    print(f"  Kaggle:    {config.KAGGLE_DATA_PATH}")
    print(f"  Unified:   {args.unified or config.UNIFIED_CSV_PATH}")
    print(f"  Temporal:  {config.TEMPORAL_DATASET_PATH}")
    print(f"  Forecast:  {config.FORECAST_DATASET_PATH}")
    print(f"  --> Model: {config.OUTPUT_MODEL_PATH}")
    print(f"  --> Stats: {config.MODEL_METRICS_PATH}")
    print("=" * 70)
    print()

    trainer = ModelTrainer()
    if args.unified:
        results = trainer.train_all_models(dataset_path=args.unified)
    else:
        results = trainer.train_all_models()

    print("\nDone. Model package:", config.OUTPUT_MODEL_PATH)
    print("Metrics (served at /api/v1/models/metrics):", config.MODEL_METRICS_PATH)
    return 0 if results else 1


if __name__ == "__main__":
    sys.exit(main())
