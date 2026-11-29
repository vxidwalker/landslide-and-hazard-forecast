#!/usr/bin/env python3
"""Step 4: smoke-test the trained ensemble against a few real NER locations."""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.core.config import config
from app.services.prediction import PredictionService

TEST_LOCATIONS = [
    (27.33, 88.62, "Gangtok, Sikkim"),
    (25.58, 91.88, "Shillong, Meghalaya"),
    (23.73, 92.72, "Aizawl, Mizoram"),
    (25.67, 94.11, "Kohima, Nagaland"),
    (24.82, 93.95, "Imphal, Manipur"),
]


async def run():
    print("=" * 70)
    print("STEP 4: TEST MODEL PERFORMANCE")
    print("=" * 70)

    service = PredictionService()
    if not service.model_loaded:
        print("\nModel not loaded.")
        print(f"  expected at: {config.OUTPUT_MODEL_PATH}")
        print("  train with:  python scripts/03_train_model.py")
        return 1

    status = service.get_model_status()
    print(f"\nSchema: {status['schema_version']}  ·  device: {status['device']}")
    print("Models available:")
    for name, available in status.get('models_available', {}).items():
        print(f"   {name:<16} {'yes' if available else 'no'}")
    print(f"\nTabular features ({status['feature_count']}): {status['feature_names']}")

    print("\n" + "-" * 70)
    print("TEST PREDICTIONS")
    print("-" * 70)

    # One event loop for all of them — the old version called asyncio.run() per
    # location, building and tearing down a loop each time.
    for lat, lon, name in TEST_LOCATIONS:
        result = await service.predict(lat, lon)
        print(f"\n{name}: ({lat:.4f}, {lon:.4f})")
        print(f"   Risk Level:     {result.get('risk_level')}")
        print(f"   Ensemble Score: {result.get('ensemble_score', 0):.4f}")
        factors = result.get('contributing_factors', {})
        print(f"   Rainfall 24h:   {factors.get('rainfall_mm', 0):.1f} mm"
              f"   Slope: {factors.get('slope_angle_deg', 0):.1f} deg"
              f"   Soil sat: {factors.get('soil_saturation', 0):.2f}")
        for model, score in (result.get('individual_predictions') or {}).items():
            print(f"      {model:<16} {score:.4f}")

    print("\n" + "=" * 70)
    print("Testing complete.")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(run()))
