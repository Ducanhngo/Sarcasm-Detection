"""
train.py
--------
Main training script for the Skynet NLP project.
Trains classical ML baselines + BERT on both tasks:
  1. Sentiment Analysis  (IMDB)
  2. Sarcasm Detection   (News Headlines)

Usage:
    python train.py --task all          # Run both tasks
    python train.py --task sentiment    # Sentiment only
    python train.py --task sarcasm      # Sarcasm only
    python train.py --task all --no-bert        # Skip BERT (fast baseline check)
    python train.py --task all --no-wandb       # Disable W&B logging
    python train.py --task all --sample 5000    # Subsample for quick testing
"""

import argparse
import os

import wandb

from utils.preprocessing import (
    load_imdb_dataset,
    load_sarcasm_dataset,
    split_dataset,
)
from utils.evaluation import comparison_table
from models.classical_ml import train_classical_models
from models.bert_model import BERTTrainer

# ─────────────────────────────────────────
# Default Data Paths  (update as needed)
# ─────────────────────────────────────────
IMDB_CSV        = "data/IMDB_Dataset.csv"
SARCASM_JSON    = "data/Sarcasm_Headlines_Dataset.json"
OUTPUT_DIR      = "outputs"


# ─────────────────────────────────────────
# Task Runner
# ─────────────────────────────────────────

def run_task(task: str, use_bert: bool, use_wandb: bool, sample: int):
    """Run full ML pipeline for a single task."""

    print(f"\n{'═'*60}")
    print(f"  TASK: {task.upper()}")
    print(f"{'═'*60}")

    # ── Load dataset ──────────────────────────────────────────────
    if task == "sentiment":
        df = load_imdb_dataset(IMDB_CSV, sample_size=sample)
        text_col    = "clean_text"
        label_col   = "label"
        class_names = ["Negative", "Positive"]
        task_label  = "Sentiment"

    elif task == "sarcasm":
        df = load_sarcasm_dataset(SARCASM_JSON, sample_size=sample)
        text_col    = "clean_text"
        label_col   = "label"
        class_names = ["Not Sarcastic", "Sarcastic"]
        task_label  = "Sarcasm"

    else:
        raise ValueError(f"Unknown task: {task}")

    # ── Split ─────────────────────────────────────────────────────
    print(f"\n[{task_label}] Splitting dataset...")
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(
        df, text_col=text_col, label_col=label_col
    )

    all_results = {}

    # ── Classical ML ──────────────────────────────────────────────
    print(f"\n[{task_label}] Training classical baselines...")
    classical_results = train_classical_models(
        X_train, y_train,
        X_val,   y_val,
        X_test,  y_test,
        task_name   = task_label,
        class_names = class_names,
        save_dir    = OUTPUT_DIR,
        use_wandb   = use_wandb,
    )
    all_results.update(classical_results)

    # ── BERT ──────────────────────────────────────────────────────
    if use_bert:
        # Use raw (uncleaned) text for BERT — it handles tokenization itself
        raw_col = "review" if task == "sentiment" else "text"
        X_train_raw = df.loc[df[text_col].isin(X_train), raw_col].values
        X_val_raw   = df.loc[df[text_col].isin(X_val),   raw_col].values
        X_test_raw  = df.loc[df[text_col].isin(X_test),  raw_col].values

        # Fallback: if indexing fails (duplicate texts), use cleaned text
        if len(X_train_raw) != len(X_train):
            X_train_raw, X_val_raw, X_test_raw = X_train, X_val, X_test

        print(f"\n[{task_label}] Fine-tuning BERT...")
        trainer = BERTTrainer(
            task_name   = task_label,
            class_names = class_names,
            save_dir    = OUTPUT_DIR,
            use_wandb   = use_wandb,
        )
        best_model_path = trainer.train(X_train_raw, y_train, X_val_raw, y_val)
        bert_results    = trainer.test(X_test_raw, y_test, model_path=best_model_path)
        all_results["BERT"] = bert_results

    # ── Comparison Table ──────────────────────────────────────────
    print(f"\n[{task_label}] FINAL COMPARISON:")
    comparison_table(all_results)

    return all_results


# ─────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Skynet NLP Training Script")
    parser.add_argument("--task",     type=str, default="all",
                        choices=["all", "sentiment", "sarcasm"],
                        help="Which task to train (default: all)")
    parser.add_argument("--no-bert",  action="store_true",
                        help="Skip BERT fine-tuning (run only classical ML)")
    parser.add_argument("--no-wandb", action="store_true",
                        help="Disable Weights & Biases logging")
    parser.add_argument("--sample",   type=int, default=None,
                        help="Subsample N examples per dataset (for testing)")
    args = parser.parse_args()

    use_bert  = not args.no_bert
    use_wandb = not args.no_wandb
    sample    = args.sample

    # ── W&B Login ─────────────────────────────────────────────────
    if use_wandb:
        print("\n[W&B] Initializing... (set WANDB_API_KEY env var or run `wandb login`)")
        wandb.login()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    tasks_to_run = (
        ["sentiment", "sarcasm"] if args.task == "all"
        else [args.task]
    )

    full_summary = {}
    for task in tasks_to_run:
        results = run_task(task, use_bert=use_bert,
                           use_wandb=use_wandb, sample=sample)
        full_summary[task] = results

    # ── Cross-task Summary ────────────────────────────────────────
    print("\n" + "═" * 60)
    print("  CROSS-TASK SUMMARY (F1 Macro)")
    print("═" * 60)
    for task, results in full_summary.items():
        print(f"\n  {task.upper()}:")
        for model, metrics in results.items():
            f1 = metrics.get("f1_macro", 0)
            print(f"    {model:<30} F1 Macro = {f1:.4f}")


if __name__ == "__main__":
    main()
