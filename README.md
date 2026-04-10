# Skynet NLP Project
**Comparing Classical ML and Deep Learning for Sentiment Analysis & Sarcasm Detection**

> Group Project | VGU | Mentor: Cuong Nguyen Tuan

---

## Project Structure

```
skynet_project/
├── data/                         ← Put your Kaggle datasets here
│   ├── IMDB_Dataset.csv
│   └── Sarcasm_Headlines_Dataset.json
├── models/
│   ├── classical_ml.py           ← LR, SVM, Naive Bayes pipelines
│   └── bert_model.py             ← BERT fine-tuning trainer
├── utils/
│   ├── preprocessing.py          ← Text cleaning, dataset loaders
│   └── evaluation.py             ← Metrics, confusion matrix, W&B helpers
├── outputs/                      ← Saved models, confusion matrices
├── train.py                      ← Main training entry point
├── error_analysis.py             ← Post-training error analysis
├── demo.py                       ← Gradio interactive demo
└── requirements.txt
```

---

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Download datasets from Kaggle
Place files in the `data/` folder:
- **Sentiment**: [IMDB Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)
  → Save as `data/IMDB_Dataset.csv`
- **Sarcasm**: [News Headlines Dataset for Sarcasm Detection](https://www.kaggle.com/datasets/rmisra/news-headlines-dataset-for-sarcasm-detection)
  → Save as `data/Sarcasm_Headlines_Dataset.json`

### 3. Login to Weights & Biases
```bash
wandb login
```
Get your API key at https://wandb.ai/authorize

---

## Training

```bash
# Train everything (classical ML + BERT, both tasks)
python train.py --task all

# Train sentiment analysis only
python train.py --task sentiment

# Train sarcasm detection only
python train.py --task sarcasm

# Skip BERT (fast test with classical ML only)
python train.py --task all --no-bert

# Disable W&B logging
python train.py --task all --no-wandb

# Quick test run with subsampled data
python train.py --task all --sample 2000 --no-bert
```

---

## Error Analysis

Run after training to inspect failure cases:

```bash
# Sarcasm errors for Logistic Regression
python error_analysis.py --task sarcasm --model lr

# Sentiment errors for BERT
python error_analysis.py --task sentiment --model bert

# Available models: lr, svm, nb, bert
```

---

## Demo

Launch the Gradio interactive demo:

```bash
python demo.py
```

Open http://localhost:7860 in your browser.
Use `share=True` flag (already enabled) for a public link.

---

## Team Roles → Files

| Team Member | Role | Files |
|-------------|------|-------|
| Dang Tran Vu Hai | Sentiment Modeling Lead | `train.py` (sentiment task), `models/bert_model.py` |
| Anh Ngo Duc | Sarcasm Modeling Lead | `train.py` (sarcasm task), `models/classical_ml.py` |
| Vinh Tran Nguyen Hien | Data & Evaluation Lead | `utils/preprocessing.py`, `utils/evaluation.py`, `error_analysis.py` |
| Trung Nguyen Pham Kien | Demo, Logging & Docs | `demo.py`, W&B config, README |

---

## Week-by-Week Plan

| Weeks | Task | Files |
|-------|------|-------|
| 1–3 | Setup, data loading, EDA | `utils/preprocessing.py` |
| 3–4 | Classical baselines + W&B setup | `models/classical_ml.py`, `train.py` |
| 5–6 | BERT on sentiment, comparison | `models/bert_model.py` |
| 7–8 | BERT on sarcasm, error analysis | `error_analysis.py` |
| 9–10 | Demo, report, presentation | `demo.py` |

---

## Expected Outputs

After training, `outputs/` will contain:
- `Sentiment_Logistic_Regression.pkl` — Saved classical model
- `Sentiment_BERT_best.pt` — Best BERT checkpoint
- `*_cm.png` — Confusion matrix images
- W&B dashboard with all run metrics

---

## Tips & Common Issues

**CUDA out of memory?**
Reduce batch size in `models/bert_model.py`:
```python
BATCH_SIZE = 16  # default is 32
```

**Class imbalance?**
Handled via `class_weight="balanced"` in LR/SVM and stratified splits.

**BERT too slow without GPU?**
Run on Google Colab with GPU runtime — upload the project folder and use:
```bash
!python train.py --task sarcasm --no-wandb
```

**W&B not logging?**
Use `--no-wandb` flag or check your API key with `wandb login`.
