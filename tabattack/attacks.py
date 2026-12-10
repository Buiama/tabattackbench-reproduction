"""Adversarial attacks used in the benchmark, configured exactly as in the authors' notebook.

All attacks come from the Foolbox library. Every attack gets the original test rows and their
TRUE labels, and tries to make the model predict anything else (untargeted misclassification).
"""
from typing import List, Tuple

import foolbox as fb
import numpy as np
import torch
import torch.nn as nn

ATTACK_NAMES = ["Gaussian", "FGSM", "PGD", "BIM", "C&W", "DeepFool"]

# Table 7 of the paper: the epsilon that is used for each attack in the main comparison.
# For the l_inf attacks epsilon is the largest allowed change of every single feature;
# for DeepFool, C&W and the Gaussian noise it is the largest allowed l2 length of the change.
REPRESENTATIVE_EPSILON = {
    "Gaussian": 1.0, "FGSM": 0.3, "PGD": 0.3, "BIM": 0.3, "C&W": 1.0, "DeepFool": 1.0,
}

# The epsilons swept by the authors in their notebook (the paper lists the same values without 0.0).
SWEEP_EPSILONS = [0.0, 0.01, 0.03, 0.05, 0.1, 0.3, 0.5, 1.0]


def make_attack(name: str):
    """Creates the Foolbox attack object.

    NOTE: apart from C&W, the authors use the library defaults, which differ from some statements in
    the paper: PGD makes 40 steps of size epsilon/30 from a random start, and BIM makes 10 steps of
    size 0.2 * epsilon. For C&W they run only 10 binary-search steps with 10 optimisation steps each
    (Foolbox would default to 10 000 steps), which makes it a weak and fast attack.
    "Gaussian" is the l2 Gaussian-noise attack (a random baseline that does not use gradients).
    """
    if name == "Gaussian":
        return fb.attacks.L2AdditiveGaussianNoiseAttack()
    if name == "FGSM":
        return fb.attacks.LinfFastGradientAttack()
    if name == "PGD":
        return fb.attacks.LinfProjectedGradientDescentAttack()
    if name == "BIM":
        return fb.attacks.LinfBasicIterativeAttack()
    if name == "C&W":
        return fb.attacks.L2CarliniWagnerAttack(binary_search_steps=10, steps=10, stepsize=0.1)
    if name == "DeepFool":
        return fb.attacks.L2DeepFoolAttack()
    raise ValueError(f"Unknown attack '{name}'. Available: {ATTACK_NAMES}")


def run_attack_sweep(model: nn.Module, attack_name: str, epsilons: List[float], X: np.ndarray, y: np.ndarray,
                     batch_size: int = 256, seed: int = 0, attack=None) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Attacks every row of X once for several epsilons; returns (adversarial examples, success flags) per epsilon.

    The returned adversarial examples are the "clipped" ones (Foolbox projects them onto the
    epsilon budget and onto the valid range [0, 1]). A row counts as a success when the model's
    prediction for its adversarial example differs from the true label. NOTE: this also counts
    rows that the model already misclassified before the attack, exactly as in the authors' code.

    The attacks are applied to the rows in batches for speed; the authors attacked one row at a
    time. For FGSM, BIM and DeepFool the result does not depend on the batch size. C&W does depend
    on it (Foolbox stops it early based on the whole batch), so run_attacks.py uses batch_size=1
    for C&W. The random attacks (PGD with its random start, Gaussian) use a fixed seed.
    """
    model.eval()
    fmodel = fb.PyTorchModel(model, bounds=(0, 1))
    if attack is None:
        attack = make_attack(attack_name)  # a ready-made attack object can be passed in for experiments
    X_t = torch.tensor(X, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.long)

    torch.manual_seed(seed)
    adversarials = [[] for _ in epsilons]
    successes = [[] for _ in epsilons]
    for start in range(0, len(X_t), batch_size):
        batch_X, batch_y = X_t[start:start + batch_size], y_t[start:start + batch_size]
        _raw, clipped, success = attack(fmodel, batch_X, batch_y, epsilons=list(epsilons))
        for i in range(len(epsilons)):
            adversarials[i].append(clipped[i].detach().cpu().numpy())
            successes[i].append(success[i].cpu().numpy())
    return [(np.concatenate(adversarials[i]), np.concatenate(successes[i]).astype(bool))
            for i in range(len(epsilons))]


def run_attack(model: nn.Module, attack_name: str, epsilon: float, X: np.ndarray, y: np.ndarray,
               batch_size: int = 256, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Attacks every row of X for ONE epsilon. See run_attack_sweep for the details."""
    return run_attack_sweep(model, attack_name, [epsilon], X, y, batch_size, seed)[0]
