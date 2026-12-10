"""Evaluation metrics: attack success rate, l2 proximity, sparsity and outlier rate.

NOTE: the paper averages proximity, sparsity and outlier rate over ALL adversarial examples,
but the authors' code averages them over the SUCCESSFUL attacks only. We follow the code, so
that our numbers can be compared with Table B.11.
"""
import warnings

import numpy as np
from scipy.stats import chi2


class OutlierDetector:
    """Flags points that lie far from the training data, using the Mahalanobis distance.

    The Mahalanobis distance measures how far a point is from the centre of the data while
    taking the correlations between features into account. A point is an outlier when its
    distance is larger than the square root of the 95% quantile of the chi-squared
    distribution with d degrees of freedom (d = number of numerical features).
    Only the numerical features are used, as in the authors' code.
    """

    def __init__(self, X_train_numerical: np.ndarray, alpha: float = 0.05):
        self.mean = X_train_numerical.mean(axis=0)
        covariance = np.atleast_2d(np.cov(X_train_numerical.T))
        try:
            self.inverse_covariance = np.linalg.inv(covariance)
        except np.linalg.LinAlgError:
            warnings.warn("The covariance matrix is singular; using the pseudo-inverse instead.")
            self.inverse_covariance = np.linalg.pinv(covariance)
        self.threshold = float(np.sqrt(chi2.ppf(1 - alpha, df=len(self.mean))))

    def distances(self, X_numerical: np.ndarray) -> np.ndarray:
        diff = X_numerical.astype(np.float64) - self.mean
        squared = np.einsum("ij,jk,ik->i", diff, self.inverse_covariance, diff)
        return np.sqrt(np.maximum(squared, 0.0))  # tiny negative values can appear from rounding

    def is_outlier(self, X_numerical: np.ndarray) -> np.ndarray:
        return self.distances(X_numerical) > self.threshold


def attack_metrics(X: np.ndarray, adversarial: np.ndarray, success: np.ndarray,
                   detector: OutlierDetector, n_numerical: int) -> dict:
    """Computes the metrics for one attack run.

    asr           - share of all rows whose adversarial example is misclassified
    l2            - mean Euclidean distance between original and adversarial row (successes only)
    sparsity      - mean share of features that were changed at all (successes only)
    outlier_rate  - share of adversarial examples flagged as outliers (successes only)
    """
    n_success = int(success.sum())
    result = dict(asr=n_success / len(X), n_success=n_success, l2=0.0, sparsity=0.0, outlier_rate=0.0)
    if n_success == 0:
        return result
    original = X[success]
    adv = adversarial[success]
    difference = adv - original
    result["l2"] = float(np.linalg.norm(difference, axis=1).mean())
    result["sparsity"] = float((difference != 0).mean(axis=1).mean())
    result["outlier_rate"] = float(detector.is_outlier(adv[:, :n_numerical]).mean())
    return result
