"""Creates figures and a summary table from results/sweep_results.csv.

Outputs (in results/):
    figures/fig4_success_rate_vs_epsilon.png   attack success rate against epsilon (like Figures 3-6 of the paper)
    figures/fig5_success_rate_vs_l2.png        attack success rate against the l2 distance actually used
    sweep_summary.csv                          the cost of reaching 90% success, for every attack

Run from the project root (after run_sweep.py):  python make_sweep_figures.py
"""
import sys

import matplotlib

matplotlib.use("Agg")  # draw into files only, never open a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tabattack.attacks import ATTACK_NAMES
from tabattack.data import PROJECT_ROOT

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

TARGET_ASR = 0.9  # "the attack works" for the summary table
# Warm colours: l_inf attacks. Cool colours: l2 attacks. Grey: random noise.
ATTACK_COLOURS = {"Gaussian": "#7f7f7f", "FGSM": "#d62728", "PGD": "#ff7f0e",
                  "BIM": "#e6b800", "C&W": "#1f77b4", "DeepFool": "#17a2b8"}
ATTACK_MARKERS = {"Gaussian": "x", "FGSM": "o", "PGD": "s", "BIM": "^", "C&W": "D", "DeepFool": "v"}

df = pd.read_csv(RESULTS_DIR / "sweep_results.csv")
datasets = list(dict.fromkeys(df["dataset"]))
models = list(dict.fromkeys(df["model"]))
attacks = [a for a in ATTACK_NAMES if a in set(df["attack"])]


def draw_grid(filename, x_column, x_label, log_x, title):
    """Draws one panel per (model, dataset): one line per attack."""
    fig, axes = plt.subplots(len(models), len(datasets), figsize=(3.3 * len(datasets), 3.2 * len(models) + 0.9),
                             squeeze=False, sharey=True)
    for r, model in enumerate(models):
        for c, dataset in enumerate(datasets):
            ax = axes[r][c]
            panel = df[(df["dataset"] == dataset) & (df["model"] == model)]
            for attack in attacks:
                line = panel[panel["attack"] == attack].sort_values("epsilon")
                if log_x:
                    line = line[line["epsilon"] > 0]  # epsilon = 0 cannot be drawn on a log axis
                ax.plot(line[x_column], line["asr"], color=ATTACK_COLOURS[attack], marker=ATTACK_MARKERS[attack],
                        markersize=4, linewidth=1.3, label=attack)
            clean_error = 1 - panel["clean_accuracy"].iloc[0]
            ax.axhline(clean_error, color="black", linestyle=":", linewidth=1)  # success rate with no attack
            if log_x:
                ax.set_xscale("log")
            ax.set_ylim(0, 1.05)
            ax.grid(alpha=0.25)
            if r == 0:
                ax.set_title(dataset, fontsize=10)
            if c == 0:
                ax.set_ylabel(f"{model}\nattack success rate")
            if r == len(models) - 1:
                ax.set_xlabel(x_label, fontsize=9)
    handles, labels = axes[0][0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color="black", linestyle=":"))
    labels.append("no attack (model error)")
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=9, frameon=False)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=[0, 0.06, 1, 0.95])
    fig.savefig(FIGURES_DIR / filename, dpi=130)
    plt.close(fig)


draw_grid("fig4_success_rate_vs_epsilon.png", "epsilon", "epsilon (log scale)", True,
          "Attack success rate against the attack budget epsilon")
draw_grid("fig5_success_rate_vs_l2.png", "l2", "mean L2 distance of the successful attacks", False,
          "Attack success rate against the L2 distance actually used (left = less visible)")

# ---- The cost of reaching 90% success ---------------------------------------------------------------
records = []
for (dataset, model, attack), group in df.groupby(["dataset", "model", "attack"]):
    group = group[group["epsilon"] > 0].sort_values("epsilon")
    reached = group[group["asr"] >= TARGET_ASR]
    if len(reached):
        first = reached.iloc[0]
        records.append(dict(dataset=dataset, model=model, attack=attack, reached=True, epsilon=first["epsilon"],
                            l2=first["l2"], outlier_rate=first["outlier_rate"], sparsity=first["sparsity"]))
    else:
        records.append(dict(dataset=dataset, model=model, attack=attack, reached=False, epsilon=np.nan,
                            l2=np.nan, outlier_rate=np.nan, sparsity=np.nan))
cost = pd.DataFrame(records)
cost.to_csv(RESULTS_DIR / "sweep_summary.csv", index=False)

total = len(datasets) * len(models)
print(f"For every attack: in how many of the {total} dataset/model combinations does the success rate reach "
      f"{TARGET_ASR:.0%} for some epsilon, and what does it cost there?")
print("(cost = L2 distance and outlier rate at the smallest epsilon of our grid that reaches the target)\n")
print(f"{'attack':9s} {'reached':>8s} {'median eps':>11s} {'median L2':>10s} {'median outlier rate':>20s}")
for attack in attacks:
    sub = cost[cost["attack"] == attack]
    ok = sub[sub["reached"]]
    if len(ok):
        print(f"{attack:9s} {len(ok):>4d}/{total:<3d} {ok['epsilon'].median():11.2f} {ok['l2'].median():10.3f} "
              f"{ok['outlier_rate'].median():20.3f}")
    else:
        print(f"{attack:9s} {0:>4d}/{total:<3d} {'-':>11s} {'-':>10s} {'-':>20s}")
print("\nNOTE: epsilon means a different thing for l_inf attacks (largest change of one feature) and for the")
print("l2 attacks (total length of the change), so only the L2 and outlier-rate columns compare fairly.")

print(f"\nSaved 2 figures to {FIGURES_DIR} and results/sweep_summary.csv")
print("\nDONE")
