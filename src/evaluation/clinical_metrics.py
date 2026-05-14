"""Clinical accuracy metrics using CheXbert label comparison."""

from typing import List, Dict
import numpy as np
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    classification_report,
)


def compute_clinical_metrics(
    ref_labels: np.ndarray,
    gen_labels: np.ndarray,
    disease_names: List[str],
) -> Dict:
    """
    Compute per-disease and macro-averaged clinical metrics.

    Args:
        ref_labels: [N, 14] binary labels from reference reports.
        gen_labels: [N, 14] binary labels from generated reports.
        disease_names: List of 14 disease names.

    Returns:
        Dict with per_disease, macro_precision, macro_recall, macro_f1.
    """
    N, C = ref_labels.shape

    per_disease = {}
    for c in range(C):
        ref_c = ref_labels[:, c]
        gen_c = gen_labels[:, c]

        # Handle edge cases where a disease never appears
        if ref_c.sum() == 0 and gen_c.sum() == 0:
            per_disease[disease_names[c]] = {
                "precision": 1.0, "recall": 1.0, "f1": 1.0
            }
        elif ref_c.sum() == 0:
            per_disease[disease_names[c]] = {
                "precision": 0.0, "recall": 0.0, "f1": 0.0
            }
        else:
            per_disease[disease_names[c]] = {
                "precision": float(precision_score(ref_c, gen_c, zero_division=0)),
                "recall": float(recall_score(ref_c, gen_c, zero_division=0)),
                "f1": float(f1_score(ref_c, gen_c, zero_division=0)),
            }

    # Macro averages
    macro_p = np.mean([v["precision"] for v in per_disease.values()])
    macro_r = np.mean([v["recall"] for v in per_disease.values()])
    macro_f1 = np.mean([v["f1"] for v in per_disease.values()])

    return {
        "per_disease": per_disease,
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
    }
