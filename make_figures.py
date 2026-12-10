"""Creates figures and summary tables from results/attack_results.csv.

Outputs (in results/):
    figures/fig1_reproduction_parity.png   our numbers against the paper's numbers (Table B.11)
    figures/fig2_effectiveness_vs_imperceptibility.png   success rate against l2 distance and outlier rate
    figures/fig3_summary_by_attack.png     average of every metric for each attack
    summary_by_attack.csv                  the numbers behind figure 3
    reproduction_quality.csv               how closely we reproduce the paper, metric by metric

Run from the project root (after run_attacks.py):  python make_figures.py
"""
import sys

import matplotlib

matplotlib.use("Agg")  # draw into files only, never open a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tabattack.attacks import ATTACK_NAMES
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
# Warm colours: l_inf attacks. Cool colours: l2 attacks. Grey: random noise.
ATTACK_COLOURS = {"Gaussian": "#7f7f7f", "FGSM": "#d62728", "PGD": "#ff7f0e",
                  "BIM": "#e6b800", "C&W": "#1f77b4", "DeepFool": "#17a2b8"}
MODEL_MARKERS = {"LR": "o", "MLP": "s"}
# Our own tolerances for "close to the paper" (the same as in run_attacks.py)
TOLERANCE = {"asr": lambda p: 0.05, "l2": lambda p: max(0.05, 0.15 * p),
             "outlier_rate": lambda p: 0.10, "sparsity": lambda p: 0.10}

df = pd.read_csv(RESULTS_DIR / "attack_results.csv")
paper = pd.DataFrame([dict(dataset=k[0], model=k[1], attack=k[2], **v) for k, v in TABLE_B11.items()])
merged = df.merge(paper, on=["dataset", "model", "attack"], suffixes=("", "_paper"))
datasets = list(dict.fromkeys(df["dataset"]))
dataset_colours = dict(zip(datasets, plt.cm.tab10(np.arange(len(datasets)))))

# ---- Table: how closely do we reproduce the paper? ----------------------------------------------
quality = []
for metric in METRICS:
    ours, theirs = merged[metric], merged[metric + "_paper"]
    within = [abs(o - p) <= TOLERANCE[metric](p) for o, p in zip(ours, theirs)]
    quality.append(dict(metric=metric, n_values=len(ours),
                        pearson_r=float(np.corrcoef(ours, theirs)[0, 1]),
                        mean_abs_error=float((ours - theirs).abs().mean()),
                        median_abs_error=float((ours - theirs).abs().median()),
                        share_within_tolerance=float(np.mean(within))))
quality = pd.DataFrame(quality)
quality.to_csv(RESULTS_DIR / "reproduction_quality.csv", index=False)

print("How closely we reproduce Table B.11 (all datasets, both models)")
print(quality.round(3).to_string(index=False))

# ---- Table: average of every metric for each attack ---------------------------------------------
summary = df.groupby("attack")[METRICS].agg(["mean", "std"]).reindex(ATTACK_NAMES)
summary.columns = [f"{m}_{s}" for m, s in summary.columns]
summary.to_csv(RESULTS_DIR / "summary_by_attack.csv")
print("\nAverage over the 12 dataset/model combinations (mean, standard deviation)")
print(summary.round(3).to_string())

by_model = merged.groupby("model")[["asr", "asr_paper"]].mean().rename(
    columns={"asr": "ours_mean_asr", "asr_paper": "paper_mean_asr"})
print("\nMean attack success rate per model")
print(by_model.round(3).to_string())

# ---- Figure 1: parity plots (ours against the paper) --------------------------------------------
fig, axes = plt.subplots(1, 4, figsize=(17, 4.4))
for ax, metric in zip(axes, METRICS):
    for _, row in merged.iterrows():
        ax.scatter(row[metric + "_paper"], row[metric], color=dataset_colours[row["dataset"]],
                   marker=MODEL_MARKERS[row["model"]], s=38, alpha=0.85, edgecolor="white", linewidth=0.4)
    upper = max(merged[metric].max(), merged[metric + "_paper"].max()) * 1.05
    ax.plot([0, upper], [0, upper], color="black", linewidth=1, linestyle="--")
    q = quality[quality["metric"] == metric].iloc[0]
    ax.set_title(f"{METRIC_LABELS[metric]}\nr = {q['pearson_r']:.3f}, mean abs. error = {q['mean_abs_error']:.3f}",
                 fontsize=10)
    ax.set_xlabel("Paper (Table B.11)")
    ax.set_ylabel("This reproduction")
    ax.set_xlim(0, upper)
    ax.set_ylim(0, upper)
    ax.grid(alpha=0.25)
handles = [plt.Line2D([], [], marker="o", linestyle="", color=dataset_colours[d], label=d) for d in datasets]
handles += [plt.Line2D([], [], marker=m, linestyle="", markerfacecolor="white", markeredgecolor="black", label=name)
            for name, m in MODEL_MARKERS.items()]
fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=8, frameon=False)
fig.suptitle("Reproduction quality: each point is one (dataset, model, attack) result; the dashed line is perfect agreement",
             fontsize=11)
fig.tight_layout(rect=[0, 0.07, 1, 0.94])
fig.savefig(FIGURES_DIR / "fig1_reproduction_parity.png", dpi=150)
plt.close(fig)

# ---- Figure 2: effectiveness against imperceptibility ---------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
for ax, (xmetric, xlabel) in zip(axes, [("l2", "Mean L2 distance (smaller = less visible)"),
                                        ("outlier_rate", "Outlier rate (smaller = more realistic)")]):
    for _, row in df.iterrows():
        ax.scatter(row[xmetric], row["asr"], color=ATTACK_COLOURS[row["attack"]],
                   marker=MODEL_MARKERS[row["model"]], s=42, alpha=0.8, edgecolor="white", linewidth=0.4)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Attack success rate (higher = more effective)")
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.25)
handles = [plt.Line2D([], [], marker="o", linestyle="", color=c, label=a) for a, c in ATTACK_COLOURS.items()]
handles += [plt.Line2D([], [], marker=m, linestyle="", markerfacecolor="white", markeredgecolor="black", label=name)
            for name, m in MODEL_MARKERS.items()]
fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=9, frameon=False)
fig.suptitle("Effectiveness against imperceptibility (ideal attacks sit in the top-left corner)", fontsize=11)
fig.tight_layout(rect=[0, 0.08, 1, 0.94])
fig.savefig(FIGURES_DIR / "fig2_effectiveness_vs_imperceptibility.png", dpi=150)
plt.close(fig)

# ---- Figure 3: average of every metric for each attack --------------------------------------------
# Bars show the mean; the dots are the individual dataset/model combinations behind it. (Error bars
# of one standard deviation would run above 1.0 for rates, which is impossible, so we show the dots.)
rng = np.random.default_rng(0)
fig, axes = plt.subplots(1, 4, figsize=(17, 4))
for ax, metric in zip(axes, METRICS):
    means = [summary.loc[a, metric + "_mean"] for a in ATTACK_NAMES]
    ax.bar(ATTACK_NAMES, means, color=[ATTACK_COLOURS[a] for a in ATTACK_NAMES], alpha=0.55)
    for i, attack in enumerate(ATTACK_NAMES):
        values = df.loc[df["attack"] == attack, metric]
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(values)), values, color="black", s=10, alpha=0.7, zorder=3)
    ax.set_title(METRIC_LABELS[metric], fontsize=10)
    ax.tick_params(axis="x", rotation=45)
    ax.grid(axis="y", alpha=0.25)
fig.suptitle("Average over the 12 dataset/model combinations (bars: mean; dots: the individual combinations)",
             fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig(FIGURES_DIR / "fig3_summary_by_attack.png", dpi=150)
plt.close(fig)

print(f"\nSaved 3 figures to {FIGURES_DIR}")
print("Saved results/summary_by_attack.csv and results/reproduction_quality.csv")
print("\nDONE")
