"""
Retrain ONLY the satellite CNN-2D and write it into the existing model package.

The other members (RF, PINN, CNN-1D, BiLSTM, the attention and forecast nets)
and their metrics are left exactly as they are: this replaces
`cnn2d_state_dict` in data/models/model.pkg and `member_metrics.cnn2d` in
metrics.json. Both files are backed up first (once).

Run after scripts/15:
  py -3.13 scripts/16_train_cnn2d.py [--no-write]
"""
import argparse
import json
import logging
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.config import config  # noqa: E402
from app.services.model_training import ModelTrainer, load_cnn2d  # noqa: E402

logging.basicConfig(level=logging.INFO, format='%(levelname)s %(name)s: %(message)s')
log = logging.getLogger("train-cnn2d")


def backup(path: Path, tag: str):
    bak = path.with_name(f"{path.stem}.{tag}{path.suffix}")
    if path.exists() and not bak.exists():
        shutil.copy2(path, bak)
        log.info(f"backup: {bak.name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-write", action="store_true", help="train and print, change nothing")
    ap.add_argument("--reference", action="store_true",
                    help="add the same-season reference image as 2 extra channels (scripts/15 --baselines)")
    a = ap.parse_args()

    trainer = ModelTrainer()
    if trainer.train_cnn2d_if_available(use_reference=a.reference) is None:
        raise SystemExit("CNN-2D was not trained (see the log) — model package left unchanged")
    metrics = trainer.cnn2d_metrics
    print(json.dumps(metrics, indent=2, default=str))
    if a.no_write:
        return

    pkg_path = Path(config.MODEL_DIR) / 'model.pkg'
    met_path = Path(config.MODEL_METRICS_PATH)
    backup(pkg_path, 'pre-cnn2d-expand')
    backup(met_path, 'pre-cnn2d-expand')

    pkg = joblib.load(pkg_path)
    pkg['cnn2d_state_dict'] = {k: v.detach().cpu() for k, v in trainer.cnn2d.state_dict().items()}
    joblib.dump(pkg, pkg_path)

    results = json.loads(met_path.read_text(encoding='utf-8'))
    results.setdefault('member_metrics', {})['cnn2d'] = metrics
    met_path.write_text(json.dumps(results, indent=2, default=str), encoding='utf-8')

    # Read it back the way the API does and score one stored patch.
    m = load_cnn2d(joblib.load(pkg_path)['cnn2d_state_dict'], torch.device('cpu'))
    root = Path(config.SATELLITE_CACHE_TRAIN_DIR)
    entries = json.loads((root / 'manifest.json').read_text())
    entry = next(e for e in entries if m.in_channels == 2 or 'baseline' in e)
    arr = np.load(root / entry['npy'])[:2]
    if m.in_channels == 4:
        arr = np.concatenate([arr, np.load(root / entry['baseline'])[:2]], axis=0)
    x = torch.FloatTensor(arr).unsqueeze(0)
    with torch.no_grad():
        p = float(m(x).item())
    log.info(f"package reloaded: {m.in_channels} channels, variant {int(m.variant)}, sample score {p:.3f}; "
             f"metrics.json member_metrics.cnn2d updated (test AUC {metrics.get('auc')})")


if __name__ == "__main__":
    main()
