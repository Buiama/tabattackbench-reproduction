"""Summarises results/seed_study.csv: do the paper's numbers fall inside our seed-to-seed range?

Outputs:
    results/seed_study_summary.csv                    one line per (dataset, model, attack, metric)
    results/figures/fig6_seed_range_parity.png        paper against our seed range (bars: minimum to maximum)

Run from the project root (after run_seed_study.py):  python make_seed_report.py
"""
import sys

import matplotlib

matplotlib.use("Agg")  # draw into files only, never open a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tabattack.data import PROJECT_ROOT
from tabattack.reference import TABLE_B11

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

METRICS = ["asr", "l2", "outlier_rate", "sparsity"]
METRIC_LABELS = {"asr": "Attack success rate", "l2": "Mean L2 distance",
                 "outlier_rate": "Outlier rate", "sparsity": "Sparsity rate"}
# The same tolerances as in run_attacks.py
TOLERANCE = {"asr": lambda p: 0.05, "l2": lambda p: max(0.05, 0.15 * p),
             "outlier_rate": lambda p: 0.10, "sparsity": lambda p: 0.10}
MAIN_SEED = 42  # the seed named in the paper

df = pd.read_csv(RESULTS_DIR / "seed_study.csv")
seeds = [int(x) for x in sorted(df["model_seed"].unique())]
datasets = list(dict.fromkeys(df["dataset"]))

records = []
for (dataset, model, attack), group in df.groupby(["dataset", "model", "attack"]):
    paper = TABLE_B11.get((dataset, model, attack))
    if paper is None or group["model_seed"].nunique() < 2:
        continue
    for metric in METRICS:
        values = group[metric].to_numpy()
        main_value = group.loc[group["model_seed"] == MAIN_SEED, metric]
        tol = TOLERANCE[metric](paper[metric])
        records.append(dict(
            dataset=dataset, model=model, attack=attack, metric=metric, paper=paper[metric],
            seed42=float(main_value.iloc[0]) if len(main_value) else np.nan,
            mean=values.mean(), std=values.std(ddof=1), min=values.min(), max=values.max(), tolerance=tol,
            close_seed42=bool(len(main_value)) and abs(main_value.iloc[0] - paper[metric]) <= tol,
            inside_range=values.min() <= paper[metric] <= values.max(),
            inside_range_with_tolerance=values.min() - tol <= paper[metric] <= values.max() + tol))
summary = pd.DataFrame(records)
summary.to_csv(RESULTS_DIR / "seed_study_summary.csv", index=False)

print(f"Seeds used: {seeds}.  Compared values: {summary.groupby('metric').size().iloc[0]} per metric "
      f"({summary[['dataset', 'model', 'attack']].drop_duplicates().shape[0]} dataset/model/attack results).\n")
print("Share of the paper's numbers that we reproduce")
print("  (a) close to the paper using seed 42 only")
print("  (b) inside the [minimum, maximum] range of our seeds")
print("  (c) inside that range widened by our tolerance\n")
print(f"{'group':8s} {'metric':13s} {'(a) seed 42':>12s} {'(b) in range':>13s} {'(c) range+tol':>14s}")
for group_name, subset in [("all", summary), ("LR", summary[summary["model"] == "LR"]),
                           ("MLP", summary[summary["model"] == "MLP"])]:
    for metric in METRICS:
        s = subset[subset["metric"] == metric]
        print(f"{group_name:8s} {metric:13s} {s['close_seed42'].mean():12.0%} {s['inside_range'].mean():13.0%} "
              f"{s['inside_range_with_tolerance'].mean():14.0%}")
    print()

print("Seed-to-seed variation: average standard deviation across seeds")
variation = summary.groupby(["model", "metric"])["std"].mean().unstack()[METRICS]
print(variation.round(3).to_string())

unexplained = summary[~summary["inside_range_with_tolerance"]]
print(f"\nNumbers that stay outside our seed range even with the tolerance: {len(unexplained)} of {len(summary)}")
if len(unexplained):
    print(f"{'dataset':18s} {'model':5s} {'attack':9s} {'metric':13s} {'paper':>7s}   our seeds [min, max]")
    for _, r in unexplained.sort_values(["dataset", "model", "attack", "metric"]).iterrows():
        print(f"{r['dataset']:18s} {r['model']:5s} {r['attack']:9s} {r['metric']:13s} {r['paper']:7.3f}   "
              f"[{r['min']:.3f}, {r['max']:.3f}]")

# ---- Figure: paper against our seed range -----------------------------------------------------------
colours = dict(zip(datasets, plt.cm.tab10(np.arange(len(datasets)))))
fig, axes = plt.subplots(1, 4, figsize=(17, 4.4))
for ax, metric in zip(axes, METRICS):
    s = summary[summary["metric"] == metric]
    for _, r in s.iterrows():
        ax.plot([r["paper"], r["paper"]], [r["min"], r["max"]], color=colours[r["dataset"]], linewidth=1.6, alpha=0.7)
        ax.scatter(r["paper"], r["mean"], color=colours[r["dataset"]], s=22, zorder=3,
                   marker="o" if r["model"] == "LR" else "s", edgecolor="white", linewidth=0.4)
    upper = max(s["max"].max(), s["paper"].max()) * 1.05
    ax.plot([0, upper], [0, upper], color="black", linestyle="--", linewidth=1)
    ax.set_title(f"{METRIC_LABELS[metric]}\n{s['inside_range'].mean():.0%} of paper values inside our seed range",
                 fontsize=10)
    ax.set_xlabel("Paper (Table B.11)")
    ax.set_ylabel("This reproduction (mean and range over seeds)")
    ax.set_xlim(0, upper)
    ax.set_ylim(0, upper)
    ax.grid(alpha=0.25)
handles = [plt.Line2D([], [], marker="o", linestyle="", color=colours[d], label=d) for d in datasets]
handles += [plt.Line2D([], [], marker=m, linestyle="", markerfacecolor="white", markeredgecolor="black", label=n)
            for n, m in [("LR", "o"), ("MLP", "s")]]
fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=8, frameon=False)
fig.suptitle("A vertical bar spans the minimum to maximum over seeds; the dashed line is perfect agreement", fontsize=11)
fig.tight_layout(rect=[0, 0.07, 1, 0.94])
fig.savefig(FIGURES_DIR / "fig6_seed_range_parity.png", dpi=150)
plt.close(fig)

print(f"\nSaved results/seed_study_summary.csv and {FIGURES_DIR / 'fig6_seed_range_parity.png'}")
print("\nDONE")
