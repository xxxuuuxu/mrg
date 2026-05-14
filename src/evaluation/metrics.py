"""Natural language generation metrics: BLEU, ROUGE-L, METEOR."""

from typing import List, Dict
import numpy as np
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer


def compute_bleu(
    references: List[str],
    hypotheses: List[str],
) -> Dict[str, float]:
    """
    Compute BLEU-1, BLEU-2, BLEU-3, BLEU-4 scores.

    Args:
        references: List of reference report strings (one per sample).
        hypotheses: List of generated report strings.

    Returns:
        Dict with bleu_1 through bleu_4 scores.
    """
    smoother = SmoothingFunction().method1
    bleu_scores = {f"bleu_{i}": 0.0 for i in range(1, 5)}

    for ref, hyp in zip(references, hypotheses):
        ref_tokens = [ref.split()]
        hyp_tokens = hyp.split()

        if len(hyp_tokens) == 0:
            continue

        for n in range(1, 5):
            weights = [1.0 / n] * n + [0.0] * (4 - n)
            try:
                score = sentence_bleu(
                    ref_tokens, hyp_tokens, weights=weights,
                    smoothing_function=smoother,
                )
                bleu_scores[f"bleu_{n}"] += score
            except Exception:
                pass

    N = max(1, len(hypotheses))
    return {k: v / N for k, v in bleu_scores.items()}


def compute_rouge(
    references: List[str],
    hypotheses: List[str],
) -> Dict[str, float]:
    """
    Compute ROUGE-L scores.

    Args:
        references: List of reference report strings.
        hypotheses: List of generated report strings.

    Returns:
        Dict with rouge_l_precision, rouge_l_recall, rouge_l_f1.
    """
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)

    p_sum, r_sum, f1_sum = 0.0, 0.0, 0.0
    for ref, hyp in zip(references, hypotheses):
        if not hyp.strip():
            continue
        scores = scorer.score(ref, hyp)
        rouge_l = scores["rougeL"]
        p_sum += rouge_l.precision
        r_sum += rouge_l.recall
        f1_sum += rouge_l.fmeasure

    N = max(1, len(hypotheses))
    return {
        "rouge_l_precision": p_sum / N,
        "rouge_l_recall": r_sum / N,
        "rouge_l_f1": f1_sum / N,
    }


def compute_meteor(
    references: List[str],
    hypotheses: List[str],
) -> Dict[str, float]:
    """
    Compute METEOR score using NLTK.

    Args:
        references: List of reference report strings.
        hypotheses: List of generated report strings.

    Returns:
        Dict with meteor score.
    """
    try:
        from nltk.translate.meteor_score import meteor_score
    except ImportError:
        print("Warning: METEOR not available. Install NLTK data.")
        return {"meteor": 0.0}

    scores = []
    for ref, hyp in zip(references, hypotheses):
        if not hyp.strip():
            scores.append(0.0)
            continue
        try:
            score = meteor_score([ref.split()], hyp.split())
            scores.append(score)
        except Exception:
            scores.append(0.0)

    return {"meteor": np.mean(scores) if scores else 0.0}


def compute_all_metrics(
    references: List[str],
    hypotheses: List[str],
) -> Dict[str, float]:
    """Compute all NLG metrics."""
    metrics = {}
    metrics.update(compute_bleu(references, hypotheses))
    metrics.update(compute_rouge(references, hypotheses))
    metrics.update(compute_meteor(references, hypotheses))
    return metrics
