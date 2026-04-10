"""
utils/preprocessing.py
-----------------------
Text cleaning, tokenization, and dataset loading utilities
for both Sentiment Analysis (IMDB) and Sarcasm Detection tasks.
"""

import re
import string
import pandas as pd
import numpy as np
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split

# Download required NLTK data
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("punkt", quiet=True)

STOPWORDS = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()


# ─────────────────────────────────────────
# Text Cleaning
# ─────────────────────────────────────────

def clean_text(text: str, remove_stopwords: bool = True) -> str:
    """
    Cleans raw text:
    - Lowercase
    - Remove URLs, HTML tags, special characters
    - Optionally remove stopwords
    - Lemmatize
    """
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)          # URLs
    text = re.sub(r"<.*?>", "", text)                    # HTML tags
    text = re.sub(r"[^a-z\s]", "", text)                 # Non-alpha
    text = re.sub(r"\s+", " ", text).strip()             # Extra whitespace

    tokens = text.split()
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    tokens = [lemmatizer.lemmatize(t) for t in tokens]

    return " ".join(tokens)


# ─────────────────────────────────────────
# Dataset Loaders
# ─────────────────────────────────────────

def load_imdb_dataset(csv_path: str, sample_size: int = None):
    """
    Load IMDB Movie Reviews dataset.
    Expected columns: 'review', 'sentiment'
    Label mapping: 'positive' -> 1, 'negative' -> 0
    """
    df = pd.read_csv(csv_path)
    df = df[["review", "sentiment"]].dropna()
    df["label"] = (df["sentiment"] == "positive").astype(int)
    df["clean_text"] = df["review"].apply(clean_text)

    if sample_size:
        df = df.sample(n=sample_size, random_state=42).reset_index(drop=True)

    print(f"[IMDB] Loaded {len(df)} samples | "
          f"Positive: {df['label'].sum()} | Negative: {(df['label'] == 0).sum()}")
    return df


def load_sarcasm_dataset(json_path: str, sample_size: int = None):
    """
    Load News Headlines Sarcasm Detection dataset.
    Expected fields: 'headline', 'is_sarcastic'
    """
    df = pd.read_json(json_path, lines=True)
    df = df[["headline", "is_sarcastic"]].dropna()
    df = df.rename(columns={"headline": "text", "is_sarcastic": "label"})
    df["clean_text"] = df["text"].apply(clean_text)

    if sample_size:
        df = df.sample(n=sample_size, random_state=42).reset_index(drop=True)

    print(f"[Sarcasm] Loaded {len(df)} samples | "
          f"Sarcastic: {df['label'].sum()} | Not: {(df['label'] == 0).sum()}")
    return df


# ─────────────────────────────────────────
# Train / Validation / Test Split
# ─────────────────────────────────────────

def split_dataset(df: pd.DataFrame, text_col: str = "clean_text",
                  label_col: str = "label",
                  test_size: float = 0.15,
                  val_size: float = 0.15,
                  random_state: int = 42):
    """
    Returns (X_train, X_val, X_test, y_train, y_val, y_test)
    """
    X = df[text_col].values
    y = df[label_col].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train,
        test_size=val_size / (1 - test_size),
        random_state=random_state, stratify=y_train
    )

    print(f"  Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")
    return X_train, X_val, X_test, y_train, y_val, y_test
