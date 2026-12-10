# Reproducing TabAttackBench: adversarial attacks on tabular data

This repository reproduces part of the benchmark described in

> He, Z., Ouyang, C., Wen, L., Liu, C., Moreira, C. (2026). *TabAttackBench: A benchmark for adversarial attacks on tabular data.*
> Expert Systems With Applications, 301, 130491. <https://doi.org/10.1016/j.eswa.2025.130491>
> (authors' code: <https://github.com/ZhipengHe/TabAttackBench>)

It is the final project of the course *AI & Cybersecurity*, written by Dmytro Buialo. The paper attacks four kinds of
tabular models with five gradient-based attacks and measures how *effective* and how *imperceptible* the attacks are.
Here we reproduce the clean accuracy (Table 6) and the attack results (Table B.11) for two of the four models,
and we add several experiments that test how robust those results are.

## Contents

1. [What was reproduced](#what-was-reproduced)
2. [How closely the paper is reproduced](#how-closely-the-paper-is-reproduced)
3. [Additional experiments](#additional-experiments)
4. [Differences between the paper and the authors' code](#differences-between-the-paper-and-the-authors-code)
5. [How to run](#how-to-run)
6. [Repository structure](#repository-structure)
7. [Limitations](#limitations)
8. [Acknowledgements](#acknowledgements)

## What was reproduced

| | Paper | This repository |
|---|---|---|
| Datasets | 11 | 6 numerical (BreastCancer, WineQuality-Red, WineQuality-White, phoneme, jm1, house_16H) for the main comparison, plus Adult (mixed numerical and categorical) for an extra experiment |
| Models | LR, MLP, TabTransformer, FTTransformer | LR and MLP |
| Attacks | FGSM, BIM, PGD, DeepFool, C&W, Gaussian-noise baseline | all six |
| Metrics | accuracy, attack success rate (ASR), L2 proximity, sparsity, outlier rate, sensitivity | accuracy, ASR, L2 proximity, outlier rate, sparsity |

All attacks are white-box, untargeted and run with the library [Foolbox](https://github.com/bethgelab/foolbox)
at the "representative" epsilon of each attack (Table 7 of the paper): 0.3 for FGSM, BIM and PGD, and 1.0 for DeepFool,
C&W and the Gaussian noise. The models are trained with seed 42, as in the paper.

## How closely the paper is reproduced

**Clean accuracy (Table 6).** 11 of the 12 accuracies (6 datasets, 2 models) are within 0.02 of the paper. The exception is
logistic regression on WineQuality-Red (0.666 against 0.722). That model is under-trained after 20 epochs and depends strongly
on the random seed: over 30 seeds its mean accuracy is 0.675, and only 1 seed in 30 reaches 0.722.

**Attack results (Table B.11).** 72 results (6 datasets x 2 models x 6 attacks). Our own tolerances for "close to the paper" are
ASR +-0.05, L2 +-15% (at least 0.05), outlier rate and sparsity +-0.10. With these, **56 of 72 results are close on all four metrics**.

| Metric | Correlation with the paper | Mean absolute error | Share of results within tolerance |
|---|---|---|---|
| Attack success rate | 0.911 | 0.040 | 86% |
| L2 distance | 0.988 | 0.032 | 92% |
| Outlier rate | 0.934 | 0.046 | 86% |
| Sparsity | 0.930 | 0.012 | 99% |

![Our numbers against the paper's numbers](results/figures/fig1_reproduction_parity.png)

The remaining differences are concentrated in logistic regression on phoneme, jm1 and house_16H. On these datasets the
LR model is almost a constant classifier (its accuracy equals the share of the majority class), so its decision boundary,
and therefore every attack result, depends on tiny differences in the weights. See also the seed study below.

The overall picture is the same as in the paper:

![Effectiveness against imperceptibility](results/figures/fig2_effectiveness_vs_imperceptibility.png)

* The L-infinity attacks (FGSM, PGD, BIM) almost always succeed but change the data a lot (mean L2 about 0.9 to 1.0, outlier rate above 0.9).
* DeepFool succeeds almost always (mean ASR 0.99) with a much smaller change (mean L2 0.28).
* The Gaussian noise rarely works (mean ASR 0.34, close to the error of the models without any attack).

## Additional experiments

### 1. Epsilon sweep (`run_sweep.py`)

Every attack is run for epsilon = 0, 0.01, 0.03, 0.05, 0.1, 0.3, 0.5, 1 on all 12 dataset and model combinations
(576 runs, `results/sweep_results.csv`).

![Success rate against epsilon](results/figures/fig4_success_rate_vs_epsilon.png)

* The curves of FGSM, PGD and BIM almost coincide.
* On four datasets the LR curves are steps, not slopes. For a linear model the output can move by at most `epsilon * ||w1 - w0||_1`,
  and when the models are nearly constant the distances to the decision boundary are all similar (10th to 90th percentile of
  distance/`||w1 - w0||_1`: 0.07 to 0.11 on jm1, against 0.01 to 0.15 on WineQuality-Red), so almost all rows flip at about the same epsilon.
* Cost of reaching 90% success (smallest epsilon of the grid at which the attack reaches it; median over the combinations that reach it):
  FGSM, PGD and BIM reach it in 12 of 12 combinations (median L2 0.81 to 0.89, outlier rate 1.00), DeepFool in 12 of 12
  (L2 0.26, outlier rate 0.71), C&W in 8 of 12 (L2 0.19, outlier rate 0.33), the Gaussian noise in none.

### 2. Seed study (`run_seed_study.py`, `make_seed_report.py`)

Models trained with five seeds (42, 1, 2, 3, 4) are attacked again (C&W only on BreastCancer and WineQuality-Red).

* The average standard deviation of the attack success rate over seeds is 0.108 for LR and 0.003 for MLP.
* For 97% to 98% of the compared numbers the paper's value lies inside the range of our five seeds widened by our tolerance.
  Inside the plain minimum-to-maximum range it is 44% (L2) to 81% (ASR), so small systematic differences remain, mostly in L2.
* Only 5 of 256 numbers stay outside: all four metrics of DeepFool on jm1/LR and the outlier rate of BIM on phoneme/MLP.

![Paper against the seed range](results/figures/fig6_seed_range_parity.png)

### 3. C&W budget ablation (`run_cw_ablation.py`)

In the authors' code C&W makes only 10 optimisation steps per binary-search step (Foolbox would default to 10 000), and on several
combinations it barely beats random noise. We re-ran C&W with 100 steps on the first 150 test rows (attack success rate; DeepFool for reference):

| Case | C&W, 10 steps (authors) | C&W, 100 steps | DeepFool |
|---|---|---|---|
| phoneme, LR | 0.407 | 0.927 | 0.933 |
| jm1, LR | 0.220 | 1.000 | 1.000 |
| jm1, MLP | 0.480 | 1.000 | 1.000 |
| house_16H, LR | 0.353 | 1.000 | 1.000 |
| BreastCancer, MLP | 0.939 | 0.982 | 0.947 |
| WineQuality-Red, MLP | 1.000 | 1.000 | 1.000 |

With 100 steps C&W succeeds almost everywhere. On the linear models its L2 distance matches DeepFool's (which is exact for linear models: 0.522 against 0.525
on phoneme, 0.394 against 0.388 on jm1, 0.391 against 0.388 on house_16H), and on the MLPs it is smaller than DeepFool's (0.327 against 0.426 on
BreastCancer, 0.120 against 0.167 on WineQuality-Red, 0.127 against 0.143 on jm1). So the weak C&W results of the benchmark come from its
settings, not from the robustness of the models. This is a small experiment (150 rows, six cases, one seed, one setting).

### 4. Adult and categorical features (`run_adult_experiment.py`)

The paper reports that on mixed data almost every attack leaves the categorical features untouched when it attacks the neural networks, and
it explains this with one-hot encoding. The authors' MLP, however, converts the one-hot columns with `.long()` before an embedding lookup,
which has no gradient. We tested three models on Adult (seed 42; the three seeds give the same picture):

| Model | Accuracy | Mean abs. gradient on categorical columns | FGSM: ASR / share of categorical features changed | PGD: ASR / share changed | DeepFool: L2 |
|---|---|---|---|---|---|
| LR | 0.834 | 0.000016 | 0.999 / 0.41 | 0.999 / 0.41 | 0.394 |
| MLP, authors' version (reproduced) | 0.836 | exactly 0 | 0.343 / 0.00 | 0.341 / 0.50 | 0.378 |
| MLP, plain (no embedding branch) | 0.856 | 0.000031 | 1.000 / 0.39 | 1.000 / 0.52 | 0.124 |

* For the authors' MLP the gradient on the categorical columns is exactly zero, so FGSM, BIM and DeepFool cannot change them, and the
  attacks only have the six numerical features to work with. This matches the paper's numbers (for example 0.298 against our 0.343 for
  the FGSM success rate, and 0.00 for the share of categorical features changed).
* PGD changes about 50% of the categorical columns even though their gradient is zero, because of its random start (noise on every feature,
  half of which is cut off at the range limits). BIM, which is PGD without the random start, changes 0%.
* A plain MLP, which can see the categorical columns, is broken by every attack (success rate 1.00), and DeepFool needs a change about three times smaller (L2 0.124 against 0.378).
* So the apparent robustness of the MLP on Adult, and the attacks' avoidance of categorical features, are mostly effects of the model
  implementation, not of one-hot encoding. We did not examine the transformer implementations.

## Differences between the paper and the authors' code

We follow the authors' code where it differs from the paper's text, because only the code explains the published numbers.

1. **Batch size.** The paper says 512 for every dataset. The authors' notebook uses 64 for BreastCancer and WineQuality-Red and 128 for WineQuality-White.
2. **Data split.** The paper says "stratified"; the code uses a plain random split (`random_state=42`).
3. **Scaling.** The min-max scaler is fitted on the whole dataset before splitting, so the test data influence the scaling.
4. **PGD and BIM.** The code uses the Foolbox defaults (PGD: 40 steps of size epsilon/30 from a random start; BIM: 10 steps of size 0.2 x epsilon),
   not the "step size = epsilon / iterations" of the paper's text.
5. **C&W.** 10 binary-search steps with 10 optimisation steps each (step size 0.1), not the library default. The authors ran it one row at a time, and so do we: Foolbox stops C&W early based on the whole batch, so its result depends on the batch size.
6. **Gaussian baseline.** It is Foolbox's L2 Gaussian-noise attack, not an L-infinity attack as stated in the paper.
7. **Attack success rate.** It also counts rows that the model already classifies wrongly without any attack, so it can never be lower than the model's error.
8. **Averages.** L2 distance, sparsity and outlier rate are averaged over the successful attacks only; the paper's definitions average over all rows.
9. **phoneme.** The dataset is missing from the authors' `data_config.py`; the orientation of its label is our choice (it does not change accuracy or ASR).
10. **Seed.** The code does not fix the PyTorch seed (the paper says 42).
11. **Categorical features.** The authors' MLP converts one-hot columns with `.long()` (see the Adult experiment).

## How to run

Tested with Python 3.11 on Windows 10 (CPU only) and Python 3.12 on Linux.

```bash
python -m venv venv
venv\Scripts\activate            # Windows. On Linux or macOS: source venv/bin/activate
pip install -r requirements.txt
python run_all.py --quick        # a few minutes: a small check of the whole pipeline, in the folder quick_check/
python run_all.py                # the full reproduction, about one hour on a laptop CPU
```

On Linux, install the CPU build of PyTorch first to avoid a very large download:
`pip install torch --index-url https://download.pytorch.org/whl/cpu`.

The data files are downloaded from the authors' repository by `download_data.py` (about 8 MB); they are not included here.
The results are deterministic; the numbers can differ in the last digits between machines.

The steps can also be run one by one:

| Step | Command | Produces | Time |
|---|---|---|---|
| Check the environment | `python env_check.py` | printed report | seconds |
| Download the data | `python download_data.py` | `data/raw/` | seconds |
| Check the datasets against Table 3 | `python check_data.py` | printed table | seconds |
| Train the models (Table 6) | `python train_models.py` | `results/models/`, `results/accuracy.csv` | 30 s |
| Attack the models (Table B.11) | `python run_attacks.py` | `results/attack_results.csv` | 18 min |
| Figures for the main results | `python make_figures.py` | `results/figures/fig1` to `fig3`, summary tables | 10 s |
| Epsilon sweep | `python run_sweep.py` | `results/sweep_results.csv` | 20 min |
| Figures for the sweep | `python make_sweep_figures.py` | `results/figures/fig4`, `fig5`, `results/sweep_summary.csv` | 10 s |
| Seed study | `python run_seed_study.py` | `results/seed_study.csv` | 3 min |
| Report on the seed study | `python make_seed_report.py` | `results/figures/fig6`, `results/seed_study_summary.csv` | 10 s |
| C&W budget ablation | `python run_cw_ablation.py` | `results/cw_ablation.csv` | 9 min |
| Adult experiment | `python run_adult_experiment.py` | `results/adult_results.csv` | 2 min |

Most scripts accept `--datasets`, `--models`, `--attacks` and `--seed`; see the first lines of each script.

## Repository structure

```
tabattack/
    data.py          loading and preprocessing of the datasets, exactly as in the authors' code
    models.py        LR, MLP and the authors' MLP with categorical embeddings; the training loop
    attacks.py       the six Foolbox attacks with the authors' settings; running them on a model
    metrics.py       ASR, L2 distance, sparsity and the Mahalanobis outlier rate
    reference.py     numbers copied from the paper (Table 6, Table B.11, part of Figure 7)
env_check.py, download_data.py, check_data.py       set-up and checks
train_models.py, run_attacks.py                     the main reproduction (Table 6, Table B.11)
run_sweep.py, run_seed_study.py, run_cw_ablation.py, run_adult_experiment.py     the additional experiments
make_figures.py, make_sweep_figures.py, make_seed_report.py                      figures and summary tables
run_all.py                                          runs everything in order
results/                                            result tables (csv) and figures (png)
```

## Limitations

* Only LR and MLP are reproduced, not the two transformer models of the paper.
* The tolerances used to call a number "close to the paper" are our own choice.
* The main tables use one seed (42, as in the paper); the seed study shows how much the results move with the seed.
* The C&W ablation uses 150 test rows and one seed. One result is still unexplained: C&W on phoneme/MLP succeeds on 99.9% of the rows here, against 46% in the paper.
* In the Adult experiment the plain MLP is a different model from the authors' MLP (it is also more accurate), and the attacks produce fractional
  one-hot values, which are not valid categories; the attacks are not constrained to valid records.

## Acknowledgements

* The paper and code of the TabAttackBench authors. Their repository has no licence file, so their data are downloaded at run time and not redistributed here.
* [Foolbox](https://github.com/bethgelab/foolbox) for the attacks.
* Parts of the code were written with the help of an AI assistant (Claude, Anthropic), as permitted by the course; the author reviewed the code and ran all experiments.
