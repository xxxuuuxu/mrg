"""Inverse propensity weighting for disease labels."""

import numpy as np
from typing import Dict, List


def compute_ipw_weights(
    disease_counts: Dict[str, int],
    total_samples: int,
    max_weight: float = 10.0,
    smoothing: float = 1.0,
) -> Dict[str, float]:
    """
    Compute inverse propensity weights for each disease.

    IPW(c) = 1 / P(c), where P(c) is the smoothed prior probability.

    Args:
        disease_counts: Dict mapping disease name to count in training set.
        total_samples: Total number of training samples.
        max_weight: Maximum IPW weight (clip).
        smoothing: Additive smoothing pseudocount.

    Returns:
        Dict mapping disease name to IPW weight.
    """
    weights = {}
    for disease, count in disease_counts.items():
        p = (count + smoothing) / (total_samples + smoothing * len(disease_counts))
        ipw = min(1.0 / max(p, 1e-8), max_weight)
        weights[disease] = ipw
    return weights


def compute_ipw_vector(
    disease_list: List[str],
    ipw_dict: Dict[str, float],
) -> np.ndarray:
    """Convert IPW dict to a fixed-order numpy array."""
    return np.array([ipw_dict[d] for d in disease_list], dtype=np.float32)


def apply_ipw(
    disease_labels: np.ndarray,
    ipw_vector: np.ndarray,
) -> np.ndarray:
    """
    Apply inverse propensity weighting to disease labels.

    Args:
        disease_labels: [N, C] multi-hot binary matrix.
        ipw_vector: [C] IPW weights per disease class.

    Returns:
        [N] IPW-weighted sum per sample, normalized by num classes.
    """
    weighted = disease_labels * ipw_vector[np.newaxis, :]
    return weighted.sum(axis=-1) / disease_labels.shape[-1]
