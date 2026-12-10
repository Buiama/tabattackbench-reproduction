"""C&W budget ablation: is C&W weak in the benchmark because of its settings?

In the authors' code, C&W makes only 10 optimisation steps per binary-search step. On several
dataset/model combinations it then barely beats random noise (for example jm1: 19% and 49% success).
Here we re-run C&W on the same models with a larger step budget and compare it with DeepFool.

Everything else is identical to the main experiment (epsilon = 1, one row at a time). Because a
larger budget is slow, only the first --rows test rows (the test set is already shuffled) are used.
Each case is written as dataset:model.

Run from the project root (after train_models.py):  python run_cw_ablation.py   (about 10-15 minutes)
Optional arguments:  --rows 150   --configs 10:0.1 100:0.1   --cases jm1:MLP jm1:LR
(a configuration is steps:stepsize; 10:0.1 are the authors' settings)
"""
import argparse
import csv
import sys
import time

import foolbox as fb
import torch

from tabattack.attacks import run_attack_sweep
from tabattack.data import PROJECT_ROOT, load_dataset
from tabattack.metrics import OutlierDetector, attack_metrics
from tabattack.models import build_model
from tabattack.reference import TABLE_B11

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = RESULTS_DIR / "models"
EPSILON = 1.0  # the representative epsilon of C&W and DeepFool (Table 7)

parser = argparse.ArgumentParser()
parser.add_argument("--cases", nargs="+", default=["phoneme:LR", "jm1:LR", "jm1:MLP", "house_16H:LR",
                                                   "BreastCancer:MLP", "WineQuality-Red:MLP"])
parser.add_argument("--configs", nargs="+", default=["10:0.1", "100:0.1"])
parser.add_argument("--rows", type=int, default=150)
parser.add_argument("--seed", type=int, default=42, help="seed of the trained models to attack")
args = parser.parse_args()

print("TabAttackBench reproduction: C&W budget ablation")
print(f"Cases: {args.cases}\nConfigurations (steps:stepsize): {args.configs}\nTest rows per case: {args.rows}\n")

rows = []
started = time.time()
for case in args.cases:
    dataset_name, kind = case.split(":")
    ds = load_dataset(dataset_name)
    detector = OutlierDetector(ds.X_train[:, :ds.n_numerical])
    model = build_model(kind, ds.n_features)
    model.load_state_dict(torch.load(MODELS_DIR / f"{dataset_name}_{kind}_seed{args.seed}.pt"))
    model.eval()
    X, y = ds.X_test[:args.rows], ds.y_test[:args.rows]

    runs = [("DeepFool", "DeepFool (reference)", None)]
    for config in args.configs:
        steps, stepsize = config.split(":")
        attack = fb.attacks.L2CarliniWagnerAttack(binary_search_steps=10, steps=int(steps), stepsize=float(stepsize))
        runs.append(("C&W", f"C&W {steps} steps, stepsize {stepsize}", attack))

    for attack_name, label, attack in runs:
        t0 = time.time()
        batch_size = 256 if attack_name == "DeepFool" else 1
        adversarial, success = run_attack_sweep(model, attack_name, [EPSILON], X, y, batch_size=batch_size,
                                                attack=attack)[0]
        m = attack_metrics(X, adversarial, success, detector, ds.n_numerical)
        rows.append(dict(dataset=dataset_name, model=kind, setting=label, n_rows=len(y), seconds=time.time() - t0, **m))
        print(f"  {dataset_name:18s} {kind:3s} {label:30s} ASR={m['asr']:.3f} L2={m['l2']:.3f} "
              f"outlier rate={m['outlier_rate']:.3f} ({time.time() - t0:.0f} s)", flush=True)

csv_path = RESULTS_DIR / "cw_ablation.csv"
with open(csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

labels = ["DeepFool (reference)"] + [f"C&W {c.split(':')[0]} steps, stepsize {c.split(':')[1]}" for c in args.configs]
print(f"\nSummary: attack success rate on the first {args.rows} test rows "
      f"(paper column: C&W in Table B.11, full test set)")
print(f"{'case':22s} {'paper':>6s}  " + "  ".join(f"{name:>14s}" for name in ["DeepFool"] + [f"C&W {c}" for c in args.configs]))
for case in args.cases:
    dataset_name, kind = case.split(":")
    paper = TABLE_B11.get((dataset_name, kind, "C&W"), {}).get("asr")
    cells = []
    for label in labels:
        r = [x for x in rows if x["dataset"] == dataset_name and x["model"] == kind and x["setting"] == label][0]
        cells.append(f"{r['asr']:>14.3f}")
    paper_text = f"{paper:6.3f}" if paper is not None else f"{'-':>6s}"
    print(f"{case:22s} {paper_text}  " + "  ".join(cells))

print(f"\nAblation finished in {time.time() - started:.0f} s. Saved {csv_path}")
print("\nDONE")
