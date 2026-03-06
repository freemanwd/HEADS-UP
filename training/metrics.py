"""
Evaluation metrics for ICH classification.

Includes competition metrics (weighted log loss, per-class AUROC) and
clinical metrics (sensitivity, specificity, PPV, NPV).

Reference: SeuTao's tuils/tools.py
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

LABEL_NAMES = ["any", "epidural", "intraparenchymal", "intraventricular", "subarachnoid", "subdural"]


def compute_auroc(
    targets: np.ndarray, predictions: np.ndarray, num_classes: int = 6
) -> list[float]:
    """Compute per-class AUROC.

    Args:
        targets: Ground truth (N, num_classes) binary.
        predictions: Predicted probabilities (N, num_classes).
        num_classes: Number of classes.

    Returns:
        List of AUROC values per class.
    """
    aurocs = []
    for i in range(num_classes):
        try:
            auc = roc_auc_score(targets[:, i], predictions[:, i])
        except ValueError:
            auc = 0.5  # Only one class present
        aurocs.append(auc)
    return aurocs


def weighted_log_loss(
    predictions: np.ndarray,
    targets: np.ndarray,
    class_weights: list[float] | None = None,
    eps: float = 1e-7,
) -> tuple[list[float], float]:
    """Compute weighted log loss (RSNA competition metric).

    Args:
        predictions: Predicted probabilities (N, 6).
        targets: Ground truth binary labels (N, 6).
        class_weights: Per-class weights.
        eps: Epsilon for numerical stability.

    Returns:
        Tuple of (per-class losses, weighted sum).
    """
    if class_weights is None:
        class_weights = [2.0, 1.0, 1.0, 1.0, 1.0, 1.0]

    predictions = np.clip(predictions, eps, 1 - eps)
    per_class_losses = []

    for i in range(predictions.shape[1]):
        loss = -(
            targets[:, i] * np.log(predictions[:, i])
            + (1 - targets[:, i]) * np.log(1 - predictions[:, i])
        ).mean()
        per_class_losses.append(loss)

    # Weighted average
    total = sum(w * l for w, l in zip(class_weights, per_class_losses))
    total /= sum(class_weights)

    return per_class_losses, total


def compute_clinical_metrics(
    targets: np.ndarray,
    predictions: np.ndarray,
    thresholds: list[float] | float = 0.5,
) -> dict:
    """Compute clinical performance metrics at given thresholds.

    Args:
        targets: Ground truth (N, 6).
        predictions: Predicted probabilities (N, 6).
        thresholds: Per-class thresholds or single threshold.

    Returns:
        Dictionary with per-class sensitivity, specificity, PPV, NPV, F1.
    """
    num_classes = predictions.shape[1]
    if isinstance(thresholds, (int, float)):
        thresholds = [thresholds] * num_classes

    results = {}
    for i in range(num_classes):
        name = LABEL_NAMES[i] if i < len(LABEL_NAMES) else f"class_{i}"
        binary_preds = (predictions[:, i] >= thresholds[i]).astype(int)
        gt = targets[:, i].astype(int)

        tp = ((binary_preds == 1) & (gt == 1)).sum()
        tn = ((binary_preds == 0) & (gt == 0)).sum()
        fp = ((binary_preds == 1) & (gt == 0)).sum()
        fn = ((binary_preds == 0) & (gt == 1)).sum()

        sensitivity = tp / max(tp + fn, 1)
        specificity = tn / max(tn + fp, 1)
        ppv = tp / max(tp + fp, 1)
        npv = tn / max(tn + fn, 1)
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)

        results[name] = {
            "sensitivity": round(sensitivity, 4),
            "specificity": round(specificity, 4),
            "ppv": round(ppv, 4),
            "npv": round(npv, 4),
            "f1": round(f1, 4),
            "threshold": thresholds[i],
        }

    return results


def search_optimal_thresholds(
    targets: np.ndarray,
    predictions: np.ndarray,
    metric: str = "f1",
    steps: int = 100,
) -> list[float]:
    """Search for optimal classification thresholds per class.

    Args:
        targets: Ground truth (N, 6).
        predictions: Predicted probabilities (N, 6).
        metric: Metric to optimize ("f1", "sensitivity", "specificity").
        steps: Number of threshold candidates to evaluate.

    Returns:
        List of optimal thresholds per class.
    """
    num_classes = predictions.shape[1]
    optimal_thresholds = []

    for i in range(num_classes):
        best_score = -1
        best_thresh = 0.5

        for t in np.linspace(0.01, 0.99, steps):
            binary_preds = (predictions[:, i] >= t).astype(int)
            gt = targets[:, i].astype(int)

            if metric == "f1":
                if binary_preds.sum() == 0:
                    score = 0
                else:
                    score = f1_score(gt, binary_preds, zero_division=0)
            elif metric == "sensitivity":
                tp = ((binary_preds == 1) & (gt == 1)).sum()
                fn = ((binary_preds == 0) & (gt == 1)).sum()
                score = tp / max(tp + fn, 1)
            elif metric == "specificity":
                tn = ((binary_preds == 0) & (gt == 0)).sum()
                fp = ((binary_preds == 1) & (gt == 0)).sum()
                score = tn / max(tn + fp, 1)
            else:
                raise ValueError(f"Unknown metric: {metric}")

            if score > best_score:
                best_score = score
                best_thresh = t

        optimal_thresholds.append(round(best_thresh, 3))

    return optimal_thresholds


def format_metrics_report(
    aurocs: list[float],
    clinical: dict,
    log_loss: float,
) -> str:
    """Format metrics into a readable report string.

    Args:
        aurocs: Per-class AUROC values.
        clinical: Clinical metrics dictionary.
        log_loss: Weighted log loss value.

    Returns:
        Formatted string report.
    """
    lines = ["=" * 70]
    lines.append("ICH Classification Performance Report")
    lines.append("=" * 70)
    lines.append(f"Weighted Log Loss: {log_loss:.5f}")
    lines.append(f"Mean AUROC: {np.mean(aurocs):.4f}")
    lines.append("")
    lines.append(f"{'Class':<20} {'AUROC':>8} {'Sens':>8} {'Spec':>8} {'PPV':>8} {'NPV':>8} {'F1':>8}")
    lines.append("-" * 70)

    for i, name in enumerate(LABEL_NAMES):
        auc = aurocs[i] if i < len(aurocs) else 0
        cm = clinical.get(name, {})
        lines.append(
            f"{name:<20} {auc:>8.4f} "
            f"{cm.get('sensitivity', 0):>8.4f} "
            f"{cm.get('specificity', 0):>8.4f} "
            f"{cm.get('ppv', 0):>8.4f} "
            f"{cm.get('npv', 0):>8.4f} "
            f"{cm.get('f1', 0):>8.4f}"
        )

    lines.append("=" * 70)
    return "\n".join(lines)
