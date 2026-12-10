"""Trains LR and MLP on the numerical datasets and compares the test accuracy with Table 6.

For every (dataset, model, seed) it trains one model, saves its weights to
results/models/ and appends one row to results/accuracy.csv.

Run from the project root:  python train_models.py
Optional arguments:         --datasets BreastCancer phoneme   --models LR MLP   --seeds 42 1 2 3 4
"""
import argparse
import csv
import sys
import time

import numpy as np
import torch

from tabattack.data import PROJECT_ROOT, load_dataset
from tabattack.models import accuracy, batch_size_for, build_model, predict, set_seed, train_model
from tabattack.reference import TABLE_6_ACCURACY

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

NUMERICAL_DATASETS = ["BreastCancer", "WineQuality-Red", "WineQuality-White", "phoneme", "jm1", "house_16H"]
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = RESULTS_DIR / "models"
SEED_USED_IN_PAPER = 42  # the paper states that the random seed was fixed to 42

parser = argparse.ArgumentParser()
parser.add_argument("--datasets", nargs="+", default=NUMERICAL_DATASETS)
parser.add_argument("--models", nargs="+", default=["LR", "MLP"])
parser.add_argument("--seeds", nargs="+", type=int, default=[42, 1, 2, 3, 4])
args = parser.parse_args()

MODELS_DIR.mkdir(parents=True, exist_ok=True)

print("TabAttackBench reproduction: model training")
print(f"Datasets: {args.datasets}\nModels: {args.models}\nSeeds: {args.seeds}\n")

rows = []
started = time.time()
for dataset_name in args.datasets:
    ds = load_dataset(dataset_name)
    batch_size = batch_size_for(dataset_name)
    for kind in args.models:
        for seed in args.seeds:
            set_seed(seed)
            model = build_model(kind, ds.n_features)
            train_model(model, ds.X_train, ds.y_train, batch_size)
            row = dict(
                dataset=dataset_name, model=kind, seed=seed, batch_size=batch_size,
                train_acc=accuracy(model, ds.X_train, ds.y_train),
                val_acc=accuracy(model, ds.X_val, ds.y_val),
                test_acc=accuracy(model, ds.X_test, ds.y_test),
                # Share of test rows predicted as class 1. Values of exactly 0 or 1 mean that the
                # model always gives the same answer (a degenerate model).
                test_class1_share=float(predict(model, ds.X_test).mean()),
            )
            rows.append(row)
            torch.save(model.state_dict(), MODELS_DIR / f"{dataset_name}_{kind}_seed{seed}.pt")
            print(f"  {dataset_name:18s} {kind:3s} seed={seed:<3d} batch={batch_size:<3d} "
                  f"train={row['train_acc']:.4f} val={row['val_acc']:.4f} test={row['test_acc']:.4f} "
                  f"class1_share={row['test_class1_share']:.3f}")

csv_path = RESULTS_DIR / "accuracy.csv"
with open(csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

print(f"\nTraining finished in {time.time() - started:.0f} s. Saved {csv_path}\n")

# ---- Comparison with Table 6 -------------------------------------------------------------
print("Test accuracy compared with Table 6 of the paper")
print(f"{'dataset':18s} {'model':5s} {'paper':>7s} {'seed 42':>8s} {'mean':>7s} {'std':>6s} "
      f"{'min':>7s} {'max':>7s}  verdict")
for dataset_name in args.datasets:
    for kind in args.models:
        runs = [r for r in rows if r["dataset"] == dataset_name and r["model"] == kind]
        accs = np.array([r["test_acc"] for r in runs])
        paper = TABLE_6_ACCURACY.get((dataset_name, kind))
        main = [r["test_acc"] for r in runs if r["seed"] == SEED_USED_IN_PAPER]
        main_text = f"{main[0]:8.4f}" if main else f"{'-':>8s}"
        std = accs.std(ddof=1) if len(accs) > 1 else 0.0
        if paper is None:
            verdict = "no reference value"
        elif main and abs(main[0] - paper) <= 0.02:
            verdict = "close (seed 42 within 0.02)"
        elif abs(accs.mean() - paper) <= 0.02:
            verdict = "close (mean within 0.02)"
        elif accs.min() <= paper <= accs.max():
            verdict = "paper value lies inside our seed range"
        else:
            verdict = "DIFFERENT - needs a closer look"
        paper_text = f"{paper:7.4f}" if paper is not None else f"{'-':>7s}"
        print(f"{dataset_name:18s} {kind:5s} {paper_text} {main_text} {accs.mean():7.4f} {std:6.4f} "
              f"{accs.min():7.4f} {accs.max():7.4f}  {verdict}")

print("\nDONE")
