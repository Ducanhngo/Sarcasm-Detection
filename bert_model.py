"""
models/bert_model.py
---------------------
BERT fine-tuning for binary text classification.
Supports both Sentiment Analysis and Sarcasm Detection tasks.
Uses HuggingFace Transformers + PyTorch + W&B logging.
"""

import os
import numpy as np
import torch
import wandb
from torch.utils.data import Dataset, DataLoader
from transformers import (
    BertTokenizerFast,
    BertForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from torch.optim import AdamW
from tqdm import tqdm

from utils.evaluation import (
    compute_metrics, print_report,
    plot_confusion_matrix, log_confusion_matrix_wandb
)

# ─────────────────────────────────────────
# Constants
# ─────────────────────────────────────────
MODEL_NAME   = "bert-base-uncased"
MAX_LENGTH   = 128
BATCH_SIZE   = 32
EPOCHS       = 4
LR           = 2e-5
WARMUP_RATIO = 0.1
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ─────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────

class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=MAX_LENGTH):
        self.encodings = tokenizer(
            list(texts),
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids":      self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "token_type_ids": self.encodings["token_type_ids"][idx],
            "labels":         self.labels[idx],
        }


# ─────────────────────────────────────────
# Trainer
# ─────────────────────────────────────────

class BERTTrainer:
    def __init__(self,
                 task_name: str,
                 class_names: list,
                 save_dir: str = "outputs",
                 use_wandb: bool = True,
                 epochs: int = EPOCHS,
                 batch_size: int = BATCH_SIZE,
                 lr: float = LR):

        self.task_name   = task_name
        self.class_names = class_names
        self.save_dir    = save_dir
        self.use_wandb   = use_wandb
        self.epochs      = epochs
        self.batch_size  = batch_size
        self.lr          = lr

        os.makedirs(save_dir, exist_ok=True)

        print(f"[BERT] Device: {DEVICE}")
        self.tokenizer = BertTokenizerFast.from_pretrained(MODEL_NAME)
        self.model     = BertForSequenceClassification.from_pretrained(
            MODEL_NAME, num_labels=2
        ).to(DEVICE)

    # ── Data Loaders ──────────────────────────────────────────────

    def _make_loader(self, texts, labels, shuffle: bool = False) -> DataLoader:
        ds = TextDataset(texts, labels, self.tokenizer)
        return DataLoader(ds, batch_size=self.batch_size, shuffle=shuffle,
                          num_workers=2, pin_memory=True)

    # ── Training Loop ─────────────────────────────────────────────

    def train(self, X_train, y_train, X_val, y_val):
        train_loader = self._make_loader(X_train, y_train, shuffle=True)
        val_loader   = self._make_loader(X_val,   y_val,   shuffle=False)

        optimizer = AdamW(self.model.parameters(), lr=self.lr, weight_decay=0.01)
        total_steps   = len(train_loader) * self.epochs
        warmup_steps  = int(total_steps * WARMUP_RATIO)
        scheduler     = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )

        if self.use_wandb:
            wandb.init(
                project="skynet-nlp",
                name=f"{self.task_name}__BERT",
                group=self.task_name,
                config={
                    "model": MODEL_NAME,
                    "task": self.task_name,
                    "epochs": self.epochs,
                    "batch_size": self.batch_size,
                    "lr": self.lr,
                    "max_length": MAX_LENGTH,
                },
                reinit=True,
            )

        best_val_f1  = 0.0
        best_model_path = os.path.join(self.save_dir, f"{self.task_name}_BERT_best.pt")
        global_step  = 0

        for epoch in range(1, self.epochs + 1):
            # ── Train epoch ────────────────────────
            self.model.train()
            train_loss = 0.0
            pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{self.epochs} [Train]")

            for batch in pbar:
                batch = {k: v.to(DEVICE) for k, v in batch.items()}
                outputs = self.model(**batch)
                loss    = outputs.loss

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()

                train_loss  += loss.item()
                global_step += 1
                pbar.set_postfix(loss=f"{loss.item():.4f}")

                if self.use_wandb:
                    wandb.log({"train_loss_step": loss.item(),
                               "lr": scheduler.get_last_lr()[0]},
                              step=global_step)

            avg_train_loss = train_loss / len(train_loader)

            # ── Validate ───────────────────────────
            val_metrics, val_preds = self.evaluate(val_loader)
            val_f1 = val_metrics["val_f1_macro"]

            print(f"\n  Epoch {epoch} | Train Loss: {avg_train_loss:.4f} "
                  f"| Val F1 Macro: {val_f1:.4f}")

            if self.use_wandb:
                wandb.log({"train_loss_epoch": avg_train_loss, **val_metrics},
                          step=global_step)

            # ── Save best model ────────────────────
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                torch.save(self.model.state_dict(), best_model_path)
                print(f"  ✓ Best model saved (val F1={best_val_f1:.4f})")

        print(f"\n[BERT] Training complete. Best Val F1: {best_val_f1:.4f}")
        return best_model_path

    # ── Evaluation ────────────────────────────────────────────────

    def evaluate(self, loader: DataLoader, prefix: str = "val") -> tuple:
        self.model.eval()
        all_preds, all_labels = [], []

        with torch.no_grad():
            for batch in loader:
                batch  = {k: v.to(DEVICE) for k, v in batch.items()}
                logits = self.model(**batch).logits
                preds  = torch.argmax(logits, dim=-1).cpu().numpy()
                labels = batch["labels"].cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(labels)

        metrics = compute_metrics(all_labels, all_preds, prefix=f"{prefix}_")
        return metrics, np.array(all_preds)

    # ── Test ──────────────────────────────────────────────────────

    def test(self, X_test, y_test, model_path: str = None):
        if model_path:
            self.model.load_state_dict(
                torch.load(model_path, map_location=DEVICE)
            )
        test_loader = self._make_loader(X_test, y_test, shuffle=False)
        test_metrics, test_preds = self.evaluate(test_loader, prefix="test")

        print(f"\n[BERT] Test Results for {self.task_name}:")
        print_report(y_test, test_preds, target_names=self.class_names)

        cm_path = os.path.join(self.save_dir, f"{self.task_name}_BERT_cm.png")
        plot_confusion_matrix(y_test, test_preds, self.class_names,
                              title=f"{self.task_name} | BERT",
                              save_path=cm_path)

        if self.use_wandb:
            wandb.log(test_metrics)
            log_confusion_matrix_wandb(y_test, test_preds,
                                       self.class_names,
                                       f"{self.task_name}_BERT_CM")
            wandb.finish()

        return {k.replace("test_", ""): v for k, v in test_metrics.items()}

    # ── Inference ─────────────────────────────────────────────────

    def predict(self, texts: list) -> list:
        """Predict labels for a list of raw (uncleaned) texts."""
        self.model.eval()
        encodings = self.tokenizer(
            texts, truncation=True, padding="max_length",
            max_length=MAX_LENGTH, return_tensors="pt"
        ).to(DEVICE)

        with torch.no_grad():
            logits = self.model(**encodings).logits
        preds = torch.argmax(logits, dim=-1).cpu().numpy()
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        return preds.tolist(), probs.tolist()
