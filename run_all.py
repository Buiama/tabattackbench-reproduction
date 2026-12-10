"""Runs the whole reproduction, step by step, with one command.

    python run_all.py            full run (about 1 hour on an ordinary laptop CPU; the results are deterministic)
    python run_all.py --quick    small check of the whole pipeline (a few minutes). It works in a separate folder
                                 called quick_check/, so the results/ folder of a full run is never touched.
    python run_all.py --only train_models.py run_attacks.py     run just some of the steps, in the usual order
    python run_all.py --quick --keep --only run_sweep.py        add --keep to reuse the existing quick_check/ folder

The steps are the same scripts that can also be run one by one (see README.md). A step that fails stops the run.
"""
import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(__file__).resolve().parent

# (script, description, extra arguments used only by --quick)
STEPS = [
    ("download_data.py", "Download the data files", []),
    ("check_data.py", "Check the datasets against Table 3 of the paper", []),
    ("train_models.py", "Train LR and MLP (Table 6)",
     ["--datasets", "BreastCancer", "WineQuality-Red", "--seeds", "42", "1"]),
    ("run_attacks.py", "Attack the models and compare with Table B.11",
     ["--datasets", "BreastCancer", "WineQuality-Red"]),
    ("make_figures.py", "Figures and tables for the main results", []),
    ("run_sweep.py", "Epsilon sweep", ["--datasets", "BreastCancer", "WineQuality-Red"]),
    ("make_sweep_figures.py", "Figures for the epsilon sweep", []),
    ("run_seed_study.py", "Seed study",
     ["--seeds", "42", "1", "--datasets", "BreastCancer", "WineQuality-Red", "--cw-datasets", "BreastCancer"]),
    ("make_seed_report.py", "Report on the seed study", []),
    ("run_cw_ablation.py", "C&W budget ablation",
     ["--rows", "20", "--cases", "BreastCancer:MLP", "WineQuality-Red:MLP"]),
    ("run_adult_experiment.py", "Adult experiment (categorical features)",
     ["--seeds", "42", "--attacks", "FGSM", "PGD", "BIM"]),
]

parser = argparse.ArgumentParser()
parser.add_argument("--quick", action="store_true", help="small check in a separate folder (quick_check/)")
parser.add_argument("--only", nargs="+", default=None, help="run only these scripts")
parser.add_argument("--keep", action="store_true", help="with --quick: do not empty quick_check/ first")
args = parser.parse_args()

if args.quick:
    work_dir = ROOT / "quick_check"
    if work_dir.exists() and not args.keep:
        shutil.rmtree(work_dir)
    work_dir.mkdir(exist_ok=True)
    # copy the code (not the data or the results) into the separate folder
    for script_path in ROOT.glob("*.py"):
        if script_path.name != "run_all.py":
            shutil.copy(script_path, work_dir / script_path.name)
    shutil.copytree(ROOT / "tabattack", work_dir / "tabattack", ignore=shutil.ignore_patterns("__pycache__"),
                    dirs_exist_ok=True)
    print(f"Quick mode: working in {work_dir}\n")
else:
    work_dir = ROOT

selected = [s for s in STEPS if args.only is None or s[0] in args.only]
if not selected:
    sys.exit(f"No matching steps. Available: {[s[0] for s in STEPS]}")

started = time.time()
report = []
for number, (script, description, quick_args) in enumerate(selected, start=1):
    print("=" * 100)
    print(f"[{number}/{len(selected)}] {description}  ({script})")
    print("=" * 100, flush=True)
    t0 = time.time()
    command = [sys.executable, script] + (quick_args if args.quick else [])
    result = subprocess.run(command, cwd=work_dir)
    seconds = time.time() - t0
    report.append((script, result.returncode, seconds))
    if result.returncode != 0:
        print(f"\nStep failed: {script} (exit code {result.returncode}). Stopping.")
        break

print("\n" + "=" * 100)
print(f"Summary ({'quick mode' if args.quick else 'full run'})")
for script, code, seconds in report:
    print(f"  {script:28s} {'OK' if code == 0 else 'FAILED':7s} {seconds:7.0f} s")
print(f"Total time: {time.time() - started:.0f} s")
failed = [s for s, c, _ in report if c != 0]
print("\nALL STEPS PASSED" if not failed and len(report) == len(selected) else "\nSOME STEPS FAILED")
sys.exit(1 if failed else 0)
