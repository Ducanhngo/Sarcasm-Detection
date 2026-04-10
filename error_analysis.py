"""
error_analysis.py
------------------
Analyze model failure cases:
  - False positives / false negatives samples
  - Text length distribution by error type
  - Common words in misclassified samples
  - Sarcasm-specific: contradiction between surface sentiment and label

Run after training:
    python error_analysis.py --task sarcasm --model lr
    python error_analysis.py --task sentiment --model bert
"""

import argparse
import pickle
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

import torch
from utils.preprocessing import (
    load_imdb_dataset, load_sarcasm_dataset, split_dataset
)
from models.bert_model import BERTTrainer, DEVICE

OUTPUT_DIR = "outputs"


# ─────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────

def load_classical_model(task: str, model_name: str) -> object:
    model_map = {
        "lr":  "Logistic_Regression",
        "svm": "LinearSVC",
        "nb":  "Naive_Bayes",
    }
    fname = f"{task}_{model_map[model_name]}.pkl"
    path  = os.path.join(OUTPUT_DIR, fname)
    with open(path, "rb") as f:
        return pickle.load(f)


def get_error_df(texts, y_true, y_pred, class_names: list) -> pd.DataFrame:
    df = pd.DataFrame({"text": texts, "true": y_true, "pred": y_pred})
    df["correct"]   = df["true"] == df["pred"]
    df["error_type"] = "correct"
    df.loc[(df["true"] == 0) & (df["pred"] == 1), "error_type"] = \
        f"FP (predicted {class_names[1]})"
    df.loc[(df["true"] == 1) & (df["pred"] == 0), "error_type"] = \
        f"FN (predicted {class_names[0]})"
    return df


# ─────────────────────────────────────────
# Analysis Functions
# ─────────────────────────────────────────

def show_examples(df: pd.DataFrame, error_type: str, n: int = 10):
    """Print n misclassified examples of a given error type."""
    subset = df[df["error_type"] == error_type].head(n)
    print(f"\n{'─'*60}")
    print(f"  {error_type}  ({len(df[df['error_type'] == error_type])} total)")
    print(f"{'─'*60}")
    for _, row in subset.iterrows():
        print(f"  [True={row['true']} | Pred={row['pred']}]  {row['text'][:120]}")


def plot_text_length_distribution(df: pd.DataFrame, save_path: str = None):
    df["text_len"] = df["text"].apply(lambda x: len(str(x).split()))
    fig, ax = plt.subplots(figsize=(8, 4))
    for etype, grp in df.groupby("error_type"):
        grp["text_len"].plot.kde(ax=ax, label=etype)
    ax.set_xlabel("Text Length (words)")
    ax.set_title("Text Length Distribution by Prediction Outcome")
    ax.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def top_words_in_errors(df: pd.DataFrame, error_type: str, top_n: int = 20):
    """Most common words in a specific error bucket."""
    subset = df[df["error_type"] == error_type]["text"]
    all_words = " ".join(subset.values).lower().split()
    counter = Counter(all_words)
    common = counter.most_common(top_n)

    words, counts = zip(*common) if common else ([], [])
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.barh(list(words)[::-1], list(counts)[::-1], color="tomato")
    ax.set_title(f"Top {top_n} Words in: {error_type}")
    ax.set_xlabel("Frequency")
    plt.tight_layout()
    plt.show()


def error_rate_by_length_bucket(df: pd.DataFrame, save_path: str = None):
    df["text_len"] = df["text"].apply(lambda x: len(str(x).split()))
    df["length_bucket"] = pd.cut(df["text_len"],
                                  bins=[0, 10, 20, 40, 80, 200, 9999],
                                  labels=["≤10", "11-20", "21-40", "41-80",
                                          "81-200", ">200"])
    summary = df.groupby("length_bucket")["correct"].agg(["mean", "count"])
    summary.columns = ["Accuracy", "Count"]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(summary.index.astype(str), summary["Accuracy"], color="steelblue")
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("Text Length Bucket (words)")
    ax.set_ylabel("Accuracy")
    ax.set_title("Model Accuracy by Text Length")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(summary.to_string())


# ─────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task",   default="sarcasm",
                        choices=["sentiment", "sarcasm"])
    parser.add_argument("--model",  default="lr",
                        choices=["lr", "svm", "nb", "bert"])
    parser.add_argument("--sample", type=int, default=5000)
    args = parser.parse_args()

    # ── Load Data ─────────────────────────────────────────────────
    if args.task == "sentiment":
        df = load_imdb_dataset("data/IMDB_Dataset.csv", sample_size=args.sample)
        class_names = ["Negative", "Positive"]
        task_label  = "Sentiment"
    else:
        df = load_sarcasm_dataset("data/Sarcasm_Headlines_Dataset.json",
                                   sample_size=args.sample)
        class_names = ["Not Sarcastic", "Sarcastic"]
        task_label  = "Sarcasm"

    _, _, X_test, _, _, y_test = split_dataset(df)

    # ── Get Predictions ───────────────────────────────────────────
    if args.model == "bert":
        trainer = BERTTrainer(task_name=task_label,
                              class_names=class_names,
                              use_wandb=False)
        model_path = os.path.join(OUTPUT_DIR, f"{task_label}_BERT_best.pt")
        trainer.model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        preds, _ = trainer.predict(list(X_test))
        y_pred   = np.array(preds)
    else:
        model  = load_classical_model(task_label, args.model)
        y_pred = model.predict(X_test)

    # ── Build Error DataFrame ─────────────────────────────────────
    error_df = get_error_df(X_test, y_test, y_pred, class_names)

    # ── Print Samples ─────────────────────────────────────────────
    fp_label = f"FP (predicted {class_names[1]})"
    fn_label = f"FN (predicted {class_names[0]})"
    show_examples(error_df, fp_label, n=5)
    show_examples(error_df, fn_label, n=5)

    # ── Plots ─────────────────────────────────────────────────────
    plot_text_length_distribution(error_df,
        save_path=os.path.join(OUTPUT_DIR, f"{task_label}_{args.model}_length_dist.png"))
    error_rate_by_length_bucket(error_df,
        save_path=os.path.join(OUTPUT_DIR, f"{task_label}_{args.model}_acc_by_len.png"))
    top_words_in_errors(error_df, fp_label)
    top_words_in_errors(error_df, fn_label)


if __name__ == "__main__":
    main()
