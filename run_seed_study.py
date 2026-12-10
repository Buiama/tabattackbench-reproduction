"""Repeats the main attack experiment for models trained with different random seeds.

Why: the weights of a trained model depend on the random seed, and our numbers differ from the paper
partly because the authors did not report (or fix) their seed. If the paper's numbers fall inside the
range that our five seeds produce, the remaining differences are explained by seed-to-seed variation.

Every attack runs at its representative epsilon (Table 7 of the paper), as in run_attacks.py.
C&W is slow, so by default it is run only on the datasets listed in --cw-datasets.

Run from the project root (after train_models.py, which already trained seeds 42 1 2 3 4):
    python run_seed_study.py                (about 5-8 minutes)
Optional arguments:  --seeds 42 1 2 3 4   --datasets BreastCancer jm1   --cw-datasets BreastCancer
"""
import argparse
import csv
import sys
import time

import torch

from tabattack.attacks import REPRESENTATIVE_EPSILON, run_attack
from tabattack.data import PROJECT_ROOT, load_dataset
from tabattack.metrics import OutlierDetector, attack_metrics
from tabattack.models import accuracy, build_model

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

NUMERICAL_DATASETS = ["BreastCancer", "WineQuality-Red", "WineQuality-White", "phoneme", "jm1", "house_16H"]
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = RESULTS_DIR / "models"

parser = argparse.ArgumentParser()
parser.add_argument("--seeds", nargs="+", type=int, default=[42, 1, 2, 3, 4])
parser.add_argument("--datasets", nargs="+", default=NUMERICAL_DATASETS)
parser.add_argument("--models", nargs="+", default=["LR", "MLP"])
parser.add_argument("--attacks", nargs="+", default=["Gaussian", "FGSM", "PGD", "BIM", "DeepFool"])
parser.add_argument("--cw-datasets", nargs="*", default=["BreastCancer", "WineQuality-Red"],
                    help="datasets on which the slow C&W attack is also run (one row at a time)")
parser.add_argument("--batch-size", type=int, default=256)
args = parser.parse_args()

print("TabAttackBench reproduction: seed study")
print(f"Seeds: {args.seeds}\nDatasets: {args.datasets}\nModels: {args.models}")
print(f"Attacks: {args.attacks} (+ C&W on {args.cw_datasets})\n")

rows = []
started = time.time()
for dataset_name in args.datasets:
    ds = load_dataset(dataset_name)
    detector = OutlierDetector(ds.X_train[:, :ds.n_numerical])
    attacks = args.attacks + (["C&W"] if dataset_name in args.cw_datasets else [])
    for kind in args.models:
        for seed in args.seeds:
            weights = MODELS_DIR / f"{dataset_name}_{kind}_seed{seed}.pt"
            if not weights.exists():
                sys.exit(f"Missing {weights}. Run train_models.py first.")
            model = build_model(kind, ds.n_features)
            model.load_state_dict(torch.load(weights))
            model.eval()
            clean_accuracy = accuracy(model, ds.X_test, ds.y_test)
            for attack_name in attacks:
                batch_size = 1 if attack_name == "C&W" else args.batch_size  # C&W: one row at a time
                adversarial, success = run_attack(model, attack_name, REPRESENTATIVE_EPSILON[attack_name],
                                                  ds.X_test, ds.y_test, batch_size=batch_size)
                m = attack_metrics(ds.X_test, adversarial, success, detector, ds.n_numerical)
                rows.append(dict(dataset=dataset_name, model=kind, model_seed=seed, attack=attack_name,
                                 epsilon=REPRESENTATIVE_EPSILON[attack_name], n_test=len(ds.y_test),
                                 clean_accuracy=clean_accuracy, **m))
            print(f"  {dataset_name:18s} {kind:3s} seed={seed:<3d} clean accuracy={clean_accuracy:.4f} "
                  f"({time.time() - started:.0f} s since start)", flush=True)

csv_path = RESULTS_DIR / "seed_study.csv"
with open(csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
print(f"\nSeed study finished in {time.time() - started:.0f} s. Saved {csv_path}")
print("\nDONE")
