"""Sweeps the attack budget epsilon and records how the metrics change.

For every (dataset, model, attack) the attack is run once for all epsilons in SWEEP_EPSILONS
(0.0, 0.01, 0.03, 0.05, 0.1, 0.3, 0.5, 1.0 - the values used by the authors). The result is
results/sweep_results.csv, which make_sweep_figures.py turns into curves like Figures 3-6 of the paper.

NOTE: epsilon = 0.0 means "no change at all", so the success rate there is simply the share of rows
that the model already gets wrong. It is the floor under every curve.

Run from the project root (after train_models.py):  python run_sweep.py
Optional arguments:  --datasets BreastCancer jm1   --models LR MLP   --attacks FGSM DeepFool
                     --seed 42   --batch-size 256   --cw-batch-size 1
"""
import argparse
import csv
import sys
import time

import torch

from tabattack.attacks import ATTACK_NAMES, SWEEP_EPSILONS, run_attack_sweep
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
parser.add_argument("--datasets", nargs="+", default=NUMERICAL_DATASETS)
parser.add_argument("--models", nargs="+", default=["LR", "MLP"])
parser.add_argument("--attacks", nargs="+", default=ATTACK_NAMES)
parser.add_argument("--seed", type=int, default=42, help="seed of the trained models to attack")
parser.add_argument("--batch-size", type=int, default=256)
parser.add_argument("--cw-batch-size", type=int, default=1,
                    help="rows per batch for C&W; 1 reproduces the authors' one-row-at-a-time runs")
args = parser.parse_args()

print("TabAttackBench reproduction: epsilon sweep")
print(f"Datasets: {args.datasets}\nModels: {args.models}\nAttacks: {args.attacks}")
print(f"Epsilons: {SWEEP_EPSILONS}\nAttacked models: seed {args.seed}\n")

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

        asr_table = {}  # attack -> list of success rates, for the printout below
        for attack_name in args.attacks:
            t_attack = time.time()
            batch_size = args.cw_batch_size if attack_name == "C&W" else args.batch_size
            results = run_attack_sweep(model, attack_name, SWEEP_EPSILONS, ds.X_test, ds.y_test,
                                       batch_size=batch_size)
            asr_table[attack_name] = []
            for epsilon, (adversarial, success) in zip(SWEEP_EPSILONS, results):
                m = attack_metrics(ds.X_test, adversarial, success, detector, ds.n_numerical)
                rows.append(dict(dataset=dataset_name, model=kind, model_seed=args.seed, attack=attack_name,
                                 epsilon=epsilon, n_test=len(ds.y_test), clean_accuracy=clean_accuracy, **m))
                asr_table[attack_name].append(m["asr"])
            print(f"    {dataset_name}/{kind}/{attack_name}: done ({time.time() - t_attack:.0f} s)", flush=True)

        print(f"\n  {dataset_name} / {kind}  (clean accuracy {clean_accuracy:.4f}) - attack success rate by epsilon")
        print("  " + f"{'attack':9s}" + "".join(f"{e:>7.2f}" for e in SWEEP_EPSILONS))
        for attack_name, values in asr_table.items():
            print("  " + f"{attack_name:9s}" + "".join(f"{v:7.3f}" for v in values))
        print()

csv_path = RESULTS_DIR / "sweep_results.csv"
with open(csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
print(f"Sweep finished in {time.time() - started:.0f} s. Saved {csv_path}")
print("\nDONE")
