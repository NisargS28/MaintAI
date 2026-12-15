"""Metrics, threshold selection, and saved evaluation figures for binary classification."""

from pathlib import Path

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def select_threshold(target, probabilities) -> float:
    """Maximize validation F2, then prefer higher precision and a higher threshold."""
    precision, recall, thresholds = precision_recall_curve(target, probabilities)
    precision, recall = precision[:-1], recall[:-1]
    denominator = 4 * precision + recall
    f2 = np.divide(
        5 * precision * recall,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    best_index = np.lexsort((thresholds, precision, f2))[-1]
    return float(thresholds[best_index])


def operating_metrics(target, probabilities, threshold: float) -> dict:
    predicted = np.asarray(probabilities) >= threshold
    tn, fp, fn, tp = confusion_matrix(target, predicted, labels=[0, 1]).ravel()
    size = len(target)
    return {
        "threshold": threshold,
        "accuracy": float(accuracy_score(target, predicted)),
        "precision": float(precision_score(target, predicted, zero_division=0)),
        "recall": float(recall_score(target, predicted, zero_division=0)),
        "f1": float(f1_score(target, predicted, zero_division=0)),
        "f2": float(fbeta_score(target, predicted, beta=2, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "balanced_accuracy": float(balanced_accuracy_score(target, predicted)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "missed_failures_per_100": float(100 * fn / size),
        "flagged_inspections_per_100": float(100 * (tp + fp) / size),
        "unnecessary_inspections_per_100": float(100 * fp / size),
    }


def probability_metrics(target, probabilities, threshold: float) -> dict:
    return {
        **operating_metrics(target, probabilities, threshold),
        "roc_auc": float(roc_auc_score(target, probabilities)),
        "average_precision": float(average_precision_score(target, probabilities)),
        "brier_score": float(brier_score_loss(target, probabilities)),
    }


def probability_curves(target, probabilities) -> dict:
    fpr, tpr, _ = roc_curve(target, probabilities)
    precision, recall, _ = precision_recall_curve(target, probabilities)
    observed, predicted = calibration_curve(target, probabilities, n_bins=10, strategy="uniform")
    return {
        "roc": {"false_positive_rate": fpr.tolist(), "true_positive_rate": tpr.tolist()},
        "precision_recall": {"recall": recall.tolist(), "precision": precision.tolist()},
        "calibration": {"mean_probability": predicted.tolist(), "observed_rate": observed.tolist()},
    }


def save_figures(directory: Path, report: dict, comparison: list[dict]) -> None:
    import matplotlib.pyplot as plt

    variants = sorted(comparison, key=lambda row: row["cv_average_precision"])
    fig, ax = plt.subplots(figsize=(10, 7.5), layout="constrained")
    positions = np.arange(len(variants))
    ax.barh(positions - 0.17, [row["cv_average_precision"] for row in variants], 0.34, label="AP")
    ax.barh(positions + 0.17, [row["cv_f2"] for row in variants], 0.34, label="F2 (default rule)")
    ax.set(yticks=positions, yticklabels=[row["variant"] for row in variants], xlim=(0, 1))
    ax.set_title("Training cross-validation")
    ax.legend(loc="lower right")
    fig.savefig(directory / "model_comparison.png", dpi=150)
    plt.close(fig)

    test = report["test"]
    curves = test["curves"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    roc, pr, calibration, confusion, importance, costs = axes.flat
    roc.plot(curves["roc"]["false_positive_rate"], curves["roc"]["true_positive_rate"])
    roc.plot([0, 1], [0, 1], "--", color="0.65")
    roc.set(xlabel="False-positive rate", ylabel="True-positive rate", title="Test ROC")
    pr.plot(curves["precision_recall"]["recall"], curves["precision_recall"]["precision"])
    pr.axhline(test["failure_prevalence"], linestyle="--", color="0.65")
    pr.set(xlabel="Recall", ylabel="Precision", title="Test precision-recall")
    calibration.plot(
        curves["calibration"]["mean_probability"], curves["calibration"]["observed_rate"], "o-"
    )
    calibration.plot([0, 1], [0, 1], "--", color="0.65")
    calibration.set(
        xlabel="Predicted probability",
        ylabel="Observed rate",
        title="Test calibration",
    )

    matrix = test["metrics"]["confusion_matrix"]
    values = [[matrix["tn"], matrix["fp"]], [matrix["fn"], matrix["tp"]]]
    fig.colorbar(confusion.imshow(values, cmap="Blues"), ax=confusion, shrink=0.75)
    for row, column in np.ndindex(2, 2):
        value = values[row][column]
        color = "white" if value > max(matrix.values()) / 2 else "black"
        confusion.text(column, row, value, ha="center", va="center", color=color)
    confusion.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xlabel="Predicted class",
        ylabel="Published class",
        title="Test confusion matrix",
    )
    ordered = sorted(report["validation"]["permutation_importance"], key=lambda row: row["ap_drop"])
    importance.barh([row["input"] for row in ordered], [row["ap_drop"] for row in ordered])
    importance.set(xlabel="Mean AP decrease", title="Validation permutation importance")

    keys = (
        "missed_failures_per_100",
        "flagged_inspections_per_100",
        "unnecessary_inspections_per_100",
    )
    points = report["validation"]["operating_points"]
    for offset, (label, metrics) in zip((-0.17, 0.17), points.items(), strict=True):
        costs.bar(np.arange(3) + offset, [metrics[key] for key in keys], width=0.34, label=label)
    costs.set(
        xticks=np.arange(3),
        xticklabels=["Missed", "Flagged", "Unnecessary"],
        ylabel="Per 100 observations",
        title="Validation inspection burden",
    )
    costs.legend()
    fig.savefig(directory / "evaluation.png", dpi=150)
    plt.close(fig)
