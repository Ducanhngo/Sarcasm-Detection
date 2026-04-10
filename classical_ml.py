"""
models/classical_ml.py
-----------------------
Baseline classical ML pipeline:
  - TF-IDF feature extraction
  - Logistic Regression, SVM, Naive Bayes
  - Grid search / cross-validation
  - W&B experiment logging
"""

import os
import pickle
import numpy as np
import wandb
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import cross_val_score

from utils.evaluation import (
    compute_metrics, print_report,
    plot_confusion_matrix, log_metrics_wandb,
    log_confusion_matrix_wandb
)


# ─────────────────────────────────────────
# Model Definitions
# ─────────────────────────────────────────

def get_pipelines() -> dict:
    """Return a dict of named sklearn Pipelines."""
    tfidf = lambda ngram: TfidfVectorizer(
        max_features=30_000,
        ngram_range=ngram,
        sublinear_tf=True,
        min_df=2,
    )
    return {
        "Logistic Regression": Pipeline([
            ("tfidf", tfidf((1, 2))),
            ("clf",   LogisticRegression(max_iter=1000, C=1.0,
                                         class_weight="balanced", random_state=42)),
        ]),
        "LinearSVC": Pipeline([
            ("tfidf", tfidf((1, 2))),
            ("clf",   LinearSVC(max_iter=2000, C=1.0,
                                class_weight="balanced", random_state=42)),
        ]),
        "Naive Bayes": Pipeline([
            ("tfidf", TfidfVectorizer(max_features=30_000, ngram_range=(1, 1),
                                      sublinear_tf=False, min_df=2)),
            ("clf",   MultinomialNB(alpha=0.5)),
        ]),
    }


# ─────────────────────────────────────────
# Training & Evaluation
# ─────────────────────────────────────────

def train_classical_models(
    X_train, y_train,
    X_val,   y_val,
    X_test,  y_test,
    task_name: str,
    class_names: list,
    save_dir: str = "outputs",
    use_wandb: bool = True,
):
    """
    Train all classical ML baselines, evaluate on val and test sets,
    log metrics and confusion matrices to W&B.

    Returns dict of {model_name: test_metrics}
    """
    os.makedirs(save_dir, exist_ok=True)
    pipelines = get_pipelines()
    all_results = {}

    for name, pipeline in pipelines.items():
        print(f"\n{'─'*50}")
        print(f"[{task_name}] Training: {name}")

        # ── W&B Run ──────────────────────────────────
        if use_wandb:
            run = wandb.init(
                project="skynet-nlp",
                name=f"{task_name}__{name.replace(' ', '_')}",
                group=task_name,
                config={
                    "model": name,
                    "task": task_name,
                    "tfidf_max_features": 30_000,
                },
                reinit=True,
            )

        # ── Train ────────────────────────────────────
        pipeline.fit(X_train, y_train)

        # ── Cross-validation on training set ─────────
        cv_scores = cross_val_score(pipeline, X_train, y_train,
                                    cv=5, scoring="f1_macro", n_jobs=-1)
        print(f"  CV F1 (macro): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

        # ── Val set ───────────────────────────────────
        val_pred = pipeline.predict(X_val)
        val_metrics = compute_metrics(y_val, val_pred, prefix="val_")
        print(f"  Val  F1 Macro: {val_metrics['val_f1_macro']:.4f}")

        # ── Test set ──────────────────────────────────
        test_pred = pipeline.predict(X_test)
        test_metrics = compute_metrics(y_test, test_pred, prefix="test_")
        print(f"  Test F1 Macro: {test_metrics['test_f1_macro']:.4f}")
        print_report(y_test, test_pred, target_names=class_names)

        # ── Confusion Matrix ──────────────────────────
        cm_path = os.path.join(save_dir, f"{task_name}_{name.replace(' ', '_')}_cm.png")
        plot_confusion_matrix(y_test, test_pred, class_names,
                              title=f"{task_name} | {name}",
                              save_path=cm_path)

        # ── Log to W&B ────────────────────────────────
        if use_wandb:
            wandb.log({
                **val_metrics,
                **test_metrics,
                "cv_f1_mean": cv_scores.mean(),
                "cv_f1_std":  cv_scores.std(),
            })
            log_confusion_matrix_wandb(y_test, test_pred, class_names,
                                       title=f"{task_name}_{name}_CM")
            run.finish()

        # ── Save model ────────────────────────────────
        model_path = os.path.join(save_dir,
                                  f"{task_name}_{name.replace(' ', '_')}.pkl")
        with open(model_path, "wb") as f:
            pickle.dump(pipeline, f)
        print(f"  Model saved → {model_path}")

        # Strip prefix for comparison table
        all_results[name] = {k.replace("test_", ""): v
                             for k, v in test_metrics.items()}

    return all_results


# ─────────────────────────────────────────
# Inference
# ─────────────────────────────────────────

def load_model(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)


def predict(pipeline, texts: list) -> np.ndarray:
    return pipeline.predict(texts)


def predict_proba(pipeline, texts: list) -> np.ndarray:
    """Only works for models that support predict_proba (LR, NB)."""
    return pipeline.predict_proba(texts)
