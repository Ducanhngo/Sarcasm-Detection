"""
demo.py
-------
Gradio demo for the Skynet NLP project.
Allows users to enter text and get predictions from:
  - Logistic Regression (fast, classical baseline)
  - BERT (fine-tuned, best accuracy)

for both:
  - Sentiment Analysis
  - Sarcasm Detection

Usage:
    python demo.py
"""

import os
import pickle
import numpy as np
import torch
import gradio as gr
from transformers import BertTokenizerFast, BertForSequenceClassification

from utils.preprocessing import clean_text

OUTPUT_DIR = "outputs"
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_LENGTH = 128
MODEL_NAME = "bert-base-uncased"


# ─────────────────────────────────────────
# Load Models
# ─────────────────────────────────────────

def load_pkl(path):
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def load_bert(task_label: str):
    model_path = os.path.join(OUTPUT_DIR, f"{task_label}_BERT_best.pt")
    if not os.path.exists(model_path):
        return None, None

    tokenizer = BertTokenizerFast.from_pretrained(MODEL_NAME)
    model     = BertForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=2
    ).to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()
    return tokenizer, model


print("Loading models...")
lr_sentiment  = load_pkl(os.path.join(OUTPUT_DIR, "Sentiment_Logistic_Regression.pkl"))
lr_sarcasm    = load_pkl(os.path.join(OUTPUT_DIR, "Sarcasm_Logistic_Regression.pkl"))
bert_sent_tok, bert_sent_model = load_bert("Sentiment")
bert_sarc_tok, bert_sarc_model = load_bert("Sarcasm")
print("Models loaded.")


# ─────────────────────────────────────────
# Inference Helpers
# ─────────────────────────────────────────

def classical_predict(model, text: str, class_names: list) -> dict:
    if model is None:
        return {"Error": 1.0}
    cleaned = clean_text(text)
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba([cleaned])[0]
    else:
        pred  = model.predict([cleaned])[0]
        probs = [1.0 - pred, float(pred)]

    return {name: float(p) for name, p in zip(class_names, probs)}


def bert_predict(tokenizer, model, text: str, class_names: list) -> dict:
    if model is None:
        return {"Error": 1.0}
    encoding = tokenizer(
        text, truncation=True, padding="max_length",
        max_length=MAX_LENGTH, return_tensors="pt"
    ).to(DEVICE)

    with torch.no_grad():
        logits = model(**encoding).logits
    probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
    return {name: float(p) for name, p in zip(class_names, probs)}


# ─────────────────────────────────────────
# Gradio Prediction Functions
# ─────────────────────────────────────────

def predict_sentiment(text: str):
    if not text.strip():
        return {}, {}
    sent_classes = ["Negative 😠", "Positive 😊"]
    lr   = classical_predict(lr_sentiment,   text, sent_classes)
    bert = bert_predict(bert_sent_tok, bert_sent_model, text, sent_classes)
    return lr, bert


def predict_sarcasm(text: str):
    if not text.strip():
        return {}, {}
    sarc_classes = ["Genuine 😐", "Sarcastic 😏"]
    lr   = classical_predict(lr_sarcasm,     text, sarc_classes)
    bert = bert_predict(bert_sarc_tok, bert_sarc_model, text, sarc_classes)
    return lr, bert


def predict_both(text: str):
    sent_lr, sent_bert = predict_sentiment(text)
    sarc_lr, sarc_bert = predict_sarcasm(text)
    return sent_lr, sent_bert, sarc_lr, sarc_bert


# ─────────────────────────────────────────
# Gradio Interface
# ─────────────────────────────────────────

example_texts = [
    "Oh great, another Monday. Just what I needed.",
    "This movie was absolutely incredible. Highly recommend!",
    "Scientists discover water is actually wet.",
    "Worst customer service I have ever experienced in my life.",
    "Area man pleasantly surprised that plan worked exactly as intended.",
]

with gr.Blocks(title="Skynet NLP Demo", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # 🤖 Skynet NLP – Sentiment & Sarcasm Detection
    **Compare Classical ML (Logistic Regression) vs BERT** on two NLP tasks.
    Enter any text and see predictions with confidence scores.
    """)

    with gr.Row():
        text_input = gr.Textbox(
            label="Input Text",
            placeholder="Type or paste any sentence here...",
            lines=3,
        )

    with gr.Row():
        btn = gr.Button("Predict", variant="primary", scale=1)
        clear_btn = gr.ClearButton([text_input], scale=1)

    gr.Examples(examples=example_texts, inputs=text_input)

    gr.Markdown("---")
    gr.Markdown("### 💬 Sentiment Analysis")
    with gr.Row():
        with gr.Column():
            gr.Markdown("**Logistic Regression**")
            sent_lr_out = gr.Label(label="LR Confidence")
        with gr.Column():
            gr.Markdown("**BERT (Fine-tuned)**")
            sent_bert_out = gr.Label(label="BERT Confidence")

    gr.Markdown("---")
    gr.Markdown("### 😏 Sarcasm Detection")
    with gr.Row():
        with gr.Column():
            gr.Markdown("**Logistic Regression**")
            sarc_lr_out = gr.Label(label="LR Confidence")
        with gr.Column():
            gr.Markdown("**BERT (Fine-tuned)**")
            sarc_bert_out = gr.Label(label="BERT Confidence")

    btn.click(
        fn=predict_both,
        inputs=text_input,
        outputs=[sent_lr_out, sent_bert_out, sarc_lr_out, sarc_bert_out],
    )

    gr.Markdown("""
    ---
    *Project by Team Skynet | VGU | Mentor: Cuong Nguyen Tuan*
    """)


if __name__ == "__main__":
    demo.launch(share=True, server_port=7860)
