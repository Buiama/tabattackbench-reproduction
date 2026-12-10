"""Checks that our preprocessing reproduces the dataset profiles in Table 3 of the paper.

For every dataset it prints the split sizes and feature counts, compares them with
the paper, and runs a few sanity checks (value range, missing values, one-hot columns).

Run from the project root:  python check_data.py
"""
import sys

import numpy as np

from tabattack.data import AVAILABLE, RAW_DIR, load_dataset

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# Table 3 of the paper: (n_total, n_train, n_val, n_test, d_num, d_cat, d_encoded, d_total)
TABLE_3 = {
    "Adult":             (32561, 22792, 3256, 6513, 6, 8, 99, 105),
    "BreastCancer":      (569, 398, 57, 114, 30, 0, 0, 30),
    "WineQuality-White": (4898, 3428, 490, 980, 11, 0, 0, 11),
    "WineQuality-Red":   (1599, 1119, 160, 320, 11, 0, 0, 11),
    "phoneme":           (5404, 3782, 541, 1081, 5, 0, 0, 5),
    "jm1":               (10885, 7619, 1089, 2177, 21, 0, 0, 21),
    "house_16H":         (22784, 15948, 2279, 4557, 16, 0, 0, 16),
}

HEADER = ["n_total", "n_train", "n_val", "n_test", "d_num", "d_cat", "d_encoded", "d_total"]

print("TabAttackBench reproduction: data check")
print(f"Data directory: {RAW_DIR}\n")

all_problems = {}
rows = []
extra = []

for name in AVAILABLE:
    problems = []
    try:
        ds = load_dataset(name)
    except Exception as e:
        all_problems[name] = [f"could not be loaded: {type(e).__name__}: {e}"]
        continue

    ours = (ds.n_total_rows, len(ds.y_train), len(ds.y_val), len(ds.y_test),
            ds.n_numerical, ds.n_categorical, ds.n_encoded, ds.n_features)
    expected = TABLE_3[name]
    for label, a, b in zip(HEADER, ours, expected):
        if a != b:
            problems.append(f"{label}: ours {a}, paper {b}")

    # Sanity checks
    for split, X in [("train", ds.X_train), ("val", ds.X_val), ("test", ds.X_test)]:
        if not np.isfinite(X).all():
            problems.append(f"{split}: contains NaN or infinite values")
        if X.min() < 0.0 or X.max() > 1.0:
            problems.append(f"{split}: values outside [0, 1] ({X.min():.3f} .. {X.max():.3f})")
    if ds.n_encoded > 0:
        one_hot_part = ds.X_train[:, ds.n_numerical:]
        if not np.isin(one_hot_part, [0.0, 1.0]).all():
            problems.append("one-hot columns contain values other than 0 and 1")
    if set(np.unique(ds.y_train)) != {0, 1}:
        problems.append("training labels are not binary 0/1")

    rows.append((name, ours, "MATCH" if not problems else "DIFFERENT"))
    if problems:
        all_problems[name] = problems

    majority_test = max(np.mean(ds.y_test), 1 - np.mean(ds.y_test))
    extra.append((name, np.mean(ds.y_train), np.mean(ds.y_test), majority_test))

print(f"{'dataset':18s} {'N_total':>8s} {'train':>7s} {'val':>6s} {'test':>6s} | "
      f"{'d_num':>5s} {'d_cat':>5s} {'d_enc':>5s} {'d_tot':>5s} | vs Table 3")
for name, o, verdict in rows:
    print(f"{name:18s} {o[0]:8d} {o[1]:7d} {o[2]:6d} {o[3]:6d} | "
          f"{o[4]:5d} {o[5]:5d} {o[6]:5d} {o[7]:5d} | {verdict}")

print("\nClass balance (share of class 1) and the accuracy of always predicting the majority class:")
print(f"{'dataset':18s} {'train':>8s} {'test':>8s} {'majority-class accuracy (test)':>32s}")
for name, p_train, p_test, majority in extra:
    print(f"{name:18s} {p_train:8.3f} {p_test:8.3f} {majority:32.4f}")

print()
if all_problems:
    print("PROBLEMS FOUND:")
    for name, plist in all_problems.items():
        for p in plist:
            print(f"  {name}: {p}")
else:
    print("DONE: all datasets match Table 3 and pass the sanity checks")
