"""Attacks the trained models and compares the results with Table B.11 of the paper.

For every (dataset, model, attack) it attacks the whole test set at the attack's representative
epsilon (Table 7 of the paper), computes ASR, l2 proximity, sparsity and outlier rate, writes
results/attack_results.csv and prints a side-by-side comparison with the paper.

Run from the project root (after train_models.py):  python run_attacks.py
Optional arguments:  --datasets BreastCancer phoneme   --models LR MLP
                     --attacks FGSM DeepFool           --seed 42   --batch-size 256   --cw-batch-size 1
"""
import argparse
import csv
import sys
import time

import torch

from tabattack.attacks import ATTACK_NAMES, REPRESENTATIVE_EPSILON, run_attack
from tabattack.data import PROJECT_ROOT, load_dataset
from tabattack.metrics import OutlierDetector, attack_metrics
from tabattack.models import accuracy, build_model
from tabattack.reference import TABLE_B11

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

NUMERICAL_DATASETS = ["BreastCancer", "WineQuality-Red", "WineQuality-White", "phoneme", "jm1", "house_16H"]
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = RESULTS_DIR / "models"

parser = argparse.ArgumentParser()
parser.add_argument("--datasets", nargs="+", default=NUMERICAL_DATASETS)
parser.add_argument("--models", nargs="+", default=["LR", "MLP"])
parser.add_argument("--attacks", nargs="+", default=ATTACK_NAMES)
parser.add_argument("--seed", type=int, default=42, help="seed of the trained models to attack")
parser.add_argument("--batch-size", type=int, default=256, help="rows per batch for the attacks")
parser.add_argument("--cw-batch-size", type=int, default=1,
                    help="rows per batch for C&W; 1 reproduces the authors' one-row-at-a-time runs")
args = parser.parse_args()


def within_tolerance(metric: str, ours: float, paper: float) -> bool:
    """Our own tolerances for calling a number 'close to the paper'."""
    difference = abs(ours - paper)
    if metric == "asr":
        return difference <= 0.05
    if metric == "l2":
        return difference <= max(0.05, 0.15 * paper)
    return difference <= 0.10  # outlier_rate and sparsity


print("TabAttackBench reproduction: attacks")
print(f"Datasets: {args.datasets}\nModels: {args.models}\nAttacks: {args.attacks}")
print(f"Attacked models: seed {args.seed}\n")

rows = []
started = time.time()
for dataset_name in args.datasets:
    ds = load_dataset(dataset_name)
    detector = OutlierDetector(ds.X_train[:, :ds.n_numerical])
    for kind in args.models:
        weights = MODELS_DIR / f"{dataset_name}_{kind}_seed{args.seed}.pt"
        if not weights.exists():
            sys.exit(f"Missing {weights}. Run train_models.py first.")
        model = build_model(kind, ds.n_features)
        model.load_state_dict(torch.load(weights))
        model.eval()
        clean_accuracy = accuracy(model, ds.X_test, ds.y_test)
        t0 = time.time()
        for attack_name in args.attacks:
            epsilon = REPRESENTATIVE_EPSILON[attack_name]
            t_attack = time.time()
            # NOTE: Foolbox stops C&W early when the loss stops improving, and it checks this for the
            # whole batch at once. The authors attacked one row at a time, and so do we for C&W.
            batch_size = args.cw_batch_size if attack_name == "C&W" else args.batch_size
            adversarial, success = run_attack(model, attack_name, epsilon, ds.X_test, ds.y_test,
                                              batch_size=batch_size)
            m = attack_metrics(ds.X_test, adversarial, success, detector, ds.n_numerical)
            print(f"    {dataset_name}/{kind}/{attack_name}: ASR={m['asr']:.3f} "
                  f"({time.time() - t_attack:.0f} s)", flush=True)
            rows.append(dict(dataset=dataset_name, model=kind, model_seed=args.seed, attack=attack_name,
                             epsilon=epsilon, n_test=len(ds.y_test), clean_accuracy=clean_accuracy, **m))
        print(f"  {dataset_name:18s} {kind:3s} clean accuracy={clean_accuracy:.4f}  "
              f"({len(args.attacks)} attacks in {time.time() - t0:.0f} s)")

csv_path = RESULTS_DIR / "attack_results.csv"
with open(csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
print(f"\nAll attacks finished in {time.time() - started:.0f} s. Saved {csv_path}\n")

# ---- Side-by-side comparison with Table B.11 (each cell is paper/ours) -------------------------
print("Comparison with Table B.11 (each cell: paper/ours)")
print(f"{'dataset':18s} {'model':5s} {'attack':8s} {'eps':>4s} | {'ASR':>13s} | {'L2':>13s} | "
      f"{'outlier rate':>13s} | {'sparsity':>13s} | verdict")
checked = {"asr": 0, "l2": 0, "outlier_rate": 0, "sparsity": 0}
close = {"asr": 0, "l2": 0, "outlier_rate": 0, "sparsity": 0}
bad_rows = []
for r in rows:
    paper = TABLE_B11.get((r["dataset"], r["model"], r["attack"]))
    if paper is None:
        continue
    cells, off = [], []
    for metric in ["asr", "l2", "outlier_rate", "sparsity"]:
        cells.append(f"{paper[metric]:6.3f}/{r[metric]:<6.3f}")
        checked[metric] += 1
        if within_tolerance(metric, r[metric], paper[metric]):
            close[metric] += 1
        else:
            off.append(metric)
    verdict = "OK" if not off else "CHECK: " + ", ".join(off)
    if off:
        bad_rows.append((r["dataset"], r["model"], r["attack"], off))
    print(f"{r['dataset']:18s} {r['model']:5s} {r['attack']:8s} {r['epsilon']:4.1f} | {cells[0]:>13s} | "
          f"{cells[1]:>13s} | {cells[2]:>13s} | {cells[3]:>13s} | {verdict}")

print("\nHow many numbers are close to the paper (our tolerances: ASR +-0.05, l2 +-15% or 0.05, "
      "outlier rate and sparsity +-0.10):")
for metric in checked:
    print(f"  {metric:13s} {close[metric]:3d} of {checked[metric]:3d}")
compared = sum(1 for r in rows if (r["dataset"], r["model"], r["attack"]) in TABLE_B11)
print(f"  rows with every metric close: {compared - len(bad_rows)} of {compared}")
print("\nDONE")
