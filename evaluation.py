"""
utils/evaluation.py
-------------------
Shared evaluation helpers: metrics, confusion matrix plot,
comparison table, and W&B logging utilities.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import wandb
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)


# ─────────────────────────────────────────
# Core Metrics
# ─────────────────────────────────────────

def compute_metrics(y_true, y_pred, prefix: str = "") -> dict:
    """Compute accuracy, precision, recall, F1 (macro & weighted)."""
    metrics = {
        f"{prefix}accuracy":           accuracy_score(y_true, y_pred),
        f"{prefix}precision_macro":    precision_score(y_true, y_pred, average="macro", zero_division=0),
        f"{prefix}recall_macro":       recall_score(y_true, y_pred, average="macro", zero_division=0),
        f"{prefix}f1_macro":           f1_score(y_true, y_pred, average="macro", zero_division=0),
        f"{prefix}f1_weighted":        f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }
    return metrics


def print_report(y_true, y_pred, target_names=None):
    """Print a full sklearn classification report."""
    print(classification_report(y_true, y_pred, target_names=target_names, zero_division=0))


# ─────────────────────────────────────────
# Confusion Matrix
# ─────────────────────────────────────────

def plot_confusion_matrix(y_true, y_pred,
                          class_names: list,
                          title: str = "Confusion Matrix",
                          save_path: str = None):
    """Plot and optionally save a styled confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names,
                linewidths=0.5, ax=ax)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    return fig


# ─────────────────────────────────────────
# Comparison Table
# ─────────────────────────────────────────

def comparison_table(results: dict):
    """
    Print a formatted comparison table.
    results = {
        "Logistic Regression": {"accuracy": 0.88, "f1_macro": 0.87, ...},
        "BERT": {"accuracy": 0.93, "f1_macro": 0.93, ...},
    }
    """
    import pandas as pd
    df = pd.DataFrame(results).T
    df = df[["accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted"]]
    df.columns = ["Accuracy", "Precision", "Recall", "F1 Macro", "F1 Weighted"]
    df = df.round(4)
    print("\n" + "=" * 60)
    print(df.to_string())
    print("=" * 60 + "\n")
    return df


# ─────────────────────────────────────────
# W&B Logging Helpers
# ─────────────────────────────────────────

def log_metrics_wandb(metrics: dict, step: int = None):
    """Log a metrics dict to W&B if a run is active."""
    if wandb.run:
        wandb.log(metrics, step=step)


def log_confusion_matrix_wandb(y_true, y_pred, class_names: list, title: str):
    """Log confusion matrix image to W&B."""
    if wandb.run:
        fig = plot_confusion_matrix(y_true, y_pred, class_names, title=title)
        wandb.log({title: wandb.Image(fig)})
        plt.close(fig)
