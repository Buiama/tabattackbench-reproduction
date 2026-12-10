"""Adult (a dataset with categorical features): do the attacks avoid categorical features because of one-hot
encoding, or because of how the authors' MLP is built?

The paper reports that, on mixed data, almost every attack leaves categorical features untouched when it attacks
the neural networks, and explains this with one-hot encoding. But the authors' MLP converts the one-hot columns
with ``.long()`` before an embedding lookup, which has no gradient. This script tests the explanation with three models:

    LR           logistic regression (differentiable in every column)
    MLP-authors  the authors' MLP, reproduced from their code (embedding lookup through .long())
    MLP-plain    the same network without the embedding branch (every column is an ordinary input)

For each model it reports (1) the clean accuracy against Table 6, (2) the average gradient of the loss with respect
to the numerical and to the categorical input columns, (3) the attack results against Table B.11, and (4) the share of
numerical and of categorical features that each attack changes (against Figure 7 of the paper).

Run from the project root (after download_data.py):  python run_adult_experiment.py   (about 3-6 minutes for three seeds)
Optional arguments:  --seeds 42 1 2 3 4     --attacks FGSM PGD BIM DeepFool Gaussian
"""
import argparse
import csv
import sys
import time

import numpy as np
import torch
import torch.nn as nn

from tabattack.attacks import REPRESENTATIVE_EPSILON, run_attack
from tabattack.data import PROJECT_ROOT, load_dataset
from tabattack.metrics import OutlierDetector, attack_metrics
from tabattack.models import accuracy, batch_size_for, build_model, set_seed, train_model
from tabattack.reference import FIGURE_7_ADULT_SPARSITY, TABLE_6_ACCURACY, TABLE_B11

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MODEL_KINDS = ["LR", "MLP-authors", "MLP-plain"]
PAPER_NAME = {"LR": "LR", "MLP-authors": "MLP"}  # the paper has no counterpart of MLP-plain

parser = argparse.ArgumentParser()
parser.add_argument("--seeds", nargs="+", type=int, default=[42, 1, 2])
parser.add_argument("--attacks", nargs="+", default=["Gaussian", "FGSM", "PGD", "BIM", "DeepFool"])
parser.add_argument("--batch-size", type=int, default=256)
args = parser.parse_args()

ds = load_dataset("Adult")
n_num = ds.n_numerical
detector = OutlierDetector(ds.X_train[:, :n_num])
print("TabAttackBench reproduction: Adult experiment")
print(f"Features: {n_num} numerical + {ds.n_encoded} one-hot columns ({ds.n_categorical} categorical features)")
print(f"Seeds: {args.seeds}\nAttacks: {args.attacks}\n")


def build(kind: str) -> nn.Module:
    if kind == "MLP-plain":
        return build_model("MLP", ds.n_features)
    return build_model(kind, ds.n_features, n_numerical=n_num, categorical_sizes=ds.categorical_sizes)


def input_gradient(model: nn.Module):
    """Average absolute gradient of the loss with respect to the numerical and the categorical input columns."""
    model.eval()
    X = torch.tensor(ds.X_test, dtype=torch.float32, requires_grad=True)
    loss = nn.CrossEntropyLoss()(model(X), torch.tensor(ds.y_test, dtype=torch.long))
    loss.backward()
    grad = X.grad.abs().mean(dim=0).numpy()
    return float(grad[:n_num].mean()), float(grad[n_num:].mean())


rows = []
started = time.time()
for seed in args.seeds:
    for kind in MODEL_KINDS:
        set_seed(seed)
        model = build(kind)
        train_model(model, ds.X_train, ds.y_train, batch_size_for("Adult"))
        model.eval()
        acc = accuracy(model, ds.X_test, ds.y_test)
        grad_num, grad_cat = input_gradient(model)
        print(f"  seed={seed:<3d} {kind:12s} test accuracy={acc:.4f}   mean |gradient|: numerical={grad_num:.5f} "
              f"categorical={grad_cat:.5f}", flush=True)
        for attack_name in args.attacks:
            adversarial, success = run_attack(model, attack_name, REPRESENTATIVE_EPSILON[attack_name],
                                              ds.X_test, ds.y_test, batch_size=args.batch_size)
            m = attack_metrics(ds.X_test, adversarial, success, detector, n_num)
            # share of numerical / categorical features that were changed (successful attacks only)
            diff = (adversarial - ds.X_test)[success]
            m["sparsity_numerical"] = float((diff[:, :n_num] != 0).mean()) if len(diff) else 0.0
            m["sparsity_categorical"] = float((diff[:, n_num:] != 0).mean()) if len(diff) else 0.0
            rows.append(dict(model=kind, seed=seed, attack=attack_name, epsilon=REPRESENTATIVE_EPSILON[attack_name],
                             clean_accuracy=acc, gradient_numerical=grad_num, gradient_categorical=grad_cat, **m))
        print(f"      attacks done ({time.time() - started:.0f} s since start)", flush=True)

csv_path = RESULTS_DIR / "adult_results.csv"
with open(csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
print(f"\nFinished in {time.time() - started:.0f} s. Saved {csv_path}")

# ---- 1. Clean accuracy ----------------------------------------------------------------------------------
main_seed = args.seeds[0]
print(f"\n1. Clean test accuracy (Table 6 of the paper), seed {main_seed}")
for kind in MODEL_KINDS:
    ours = [r for r in rows if r["model"] == kind and r["seed"] == main_seed][0]["clean_accuracy"]
    paper = TABLE_6_ACCURACY.get(("Adult", PAPER_NAME.get(kind, "")))
    print(f"   {kind:12s} paper={'-' if paper is None else f'{paper:.4f}'}  ours={ours:.4f}")

# ---- 2. Gradient check ----------------------------------------------------------------------------------
print(f"\n2. Average absolute gradient of the loss with respect to the input columns, seed {main_seed}")
print("   (exactly 0 means that gradient-based attacks cannot see these columns)")
for kind in MODEL_KINDS:
    r = [r for r in rows if r["model"] == kind and r["seed"] == main_seed][0]
    print(f"   {kind:12s} numerical columns: {r['gradient_numerical']:.6f}   categorical columns: {r['gradient_categorical']:.6f}")

# ---- 3. Attack results against Table B.11 ---------------------------------------------------------------
print(f"\n3. Attack results against Table B.11 (each cell: paper/ours), seed {main_seed}")
print(f"{'model':12s} {'attack':9s} | {'ASR':>13s} | {'L2':>13s} | {'outlier rate':>13s} | {'sparsity':>13s}")
for kind in MODEL_KINDS:
    for attack_name in args.attacks:
        r = [x for x in rows if x["model"] == kind and x["attack"] == attack_name and x["seed"] == main_seed][0]
        paper = TABLE_B11.get(("Adult", PAPER_NAME.get(kind, ""), attack_name))
        cells = []
        for metric in ["asr", "l2", "outlier_rate", "sparsity"]:
            left = f"{paper[metric]:6.3f}" if paper else f"{'-':>6s}"
            cells.append(f"{left}/{r[metric]:<6.3f}")
        print(f"{kind:12s} {attack_name:9s} | {cells[0]:>13s} | {cells[1]:>13s} | {cells[2]:>13s} | {cells[3]:>13s}")
    print()

# ---- 4. Which features do the attacks change? ------------------------------------------------------------
print(f"4. Share of features changed, against Figure 7 (each cell: paper/ours), seed {main_seed}")
print(f"{'model':12s} {'attack':9s} | {'categorical':>13s} | {'numerical':>13s}")
for kind in MODEL_KINDS:
    for attack_name in args.attacks:
        r = [x for x in rows if x["model"] == kind and x["attack"] == attack_name and x["seed"] == main_seed][0]
        paper = FIGURE_7_ADULT_SPARSITY.get((PAPER_NAME.get(kind, ""), attack_name))
        left_cat = f"{paper[1]:6.2f}" if paper else f"{'-':>6s}"
        left_num = f"{paper[2]:6.2f}" if paper else f"{'-':>6s}"
        print(f"{kind:12s} {attack_name:9s} | {left_cat}/{r['sparsity_categorical']:<6.2f} | "
              f"{left_num}/{r['sparsity_numerical']:<6.2f}")
    print()

# ---- 5. Is the picture the same for every seed? -------------------------------------------------------
if len(args.seeds) > 1 and "FGSM" in args.attacks:
    print(f"5. FGSM at epsilon {REPRESENTATIVE_EPSILON['FGSM']} for every seed: attack success rate and share of categorical features changed")
    print(f"{'model':12s} " + "  ".join(f"seed {sd:<3d}: ASR / cat." for sd in args.seeds))
    for kind in MODEL_KINDS:
        cells = []
        for sd in args.seeds:
            r = [x for x in rows if x["model"] == kind and x["attack"] == "FGSM" and x["seed"] == sd][0]
            cells.append(f"{r['asr']:5.3f} / {r['sparsity_categorical']:4.2f}   ")
        print(f"{kind:12s} " + "  ".join(f"{c:>17s}" for c in cells))
    print()

print("DONE")
