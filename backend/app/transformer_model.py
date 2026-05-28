
"""
Stage 2 (Transformer) – Fake News Detection using Fine-tuned DistilBERT.
 
FIXES APPLIED:
  1. Confidence thresholds aligned with LR model (model.py) for fair comparison
  2. is_transformer_ready() checks for essential files, not just directory
  3. max_length reads from training_meta.json saved during fine-tuning
  4. Graceful fallback if training_meta.json is missing
  5. Force id2label mapping after load — fixes "all Real" bug caused by
     missing id2label in config.json (HuggingFace defaults to LABEL_0/LABEL_1)
"""
 
from __future__ import annotations
 
import json
import logging
import os
from dataclasses import dataclass
 
import torch
 
from transformers import (
    DistilBertTokenizer,
    DistilBertForSequenceClassification,
)
 
from config.settings import MODEL_DIR
 
logger = logging.getLogger(__name__)
 
# ============================================================
# MODEL PATH
# ============================================================
 
_FINE_TUNED_MODEL_DIR = os.path.join(
    MODEL_DIR,
    "distilbert_fake_news"
)
 
# Files that must exist for the model to be considered ready
_REQUIRED_FILES = [
    "config.json",
    "tokenizer_config.json",
]
 
# ============================================================
# GLOBAL VARIABLES
# ============================================================
 
_fine_tuned_model     = None
_fine_tuned_tokenizer = None
_max_length           = 128   # default; overridden by training_meta.json
 
 
# ============================================================
# PREDICTION RESULT CLASS
# ============================================================
 
@dataclass
class TransformerPrediction:
    label      : str
    confidence : float
    model_name : str
 
 
# ============================================================
# FIX 2 — ROBUST READINESS CHECK
# Verifies essential files exist, not just the directory
# ============================================================
 
def is_transformer_ready() -> bool:
    """Return True only if the model directory AND essential files exist."""
    if not os.path.exists(_FINE_TUNED_MODEL_DIR):
        return False
    existing = os.listdir(_FINE_TUNED_MODEL_DIR)
    return all(f in existing for f in _REQUIRED_FILES)
 
 
# ============================================================
# LOAD MODEL
# ============================================================
 
def load_transformer_model() -> None:
    """Load fine-tuned DistilBERT tokenizer + model into memory."""
    global _fine_tuned_model, _fine_tuned_tokenizer, _max_length
 
    try:
        logger.info(
            "Loading transformer model from: %s",
            _FINE_TUNED_MODEL_DIR,
        )
        logger.info(
            "Files found: %s",
            os.listdir(_FINE_TUNED_MODEL_DIR),
        )
 
        # FIX 3 — read max_length saved during training
        meta_path = os.path.join(_FINE_TUNED_MODEL_DIR, "training_meta.json")
        if os.path.exists(meta_path):
            with open(meta_path, "r") as f:
                meta = json.load(f)
            _max_length = meta.get("max_length", 128)
            logger.info("Loaded training_meta.json — max_length=%d", _max_length)
        else:
            logger.warning(
                "training_meta.json not found — using default max_length=%d",
                _max_length,
            )
 
        _fine_tuned_tokenizer = DistilBertTokenizer.from_pretrained(
            _FINE_TUNED_MODEL_DIR
        )
 
        _fine_tuned_model = DistilBertForSequenceClassification.from_pretrained(
            _FINE_TUNED_MODEL_DIR
        )
 
        # FIX 5 — Force correct label mapping.
        # config.json saved by HuggingFace Trainer does not always include
        # id2label, defaulting to {"0": "LABEL_0", "1": "LABEL_1"}.
        # This causes all predictions to appear as "Real" because prob index
        # 0 and 1 have no named context. We enforce the correct mapping here.
        #   0 = FAKE  (matches fine_tune_transformer.py: y = (y_raw == "REAL").astype(int))
        #   1 = REAL
        _fine_tuned_model.config.id2label = {0: "FAKE", 1: "REAL"}
        _fine_tuned_model.config.label2id = {"FAKE": 0, "REAL": 1}
 
        _fine_tuned_model.eval()
 
        logger.info("Transformer model loaded successfully (max_length=%d)", _max_length)
        logger.info("Label mapping enforced → 0=FAKE | 1=REAL")
 
    except Exception as e:
        logger.error("Failed to load transformer model: %s", e)
        raise RuntimeError("Transformer model loading failed") from e
 
 
# ============================================================
# MAIN PREDICTION FUNCTION
# ============================================================
 
def predict_transformer(text: str) -> TransformerPrediction:
    """
    Classify a single piece of text using the fine-tuned DistilBERT model.
 
    Label mapping (identical to LR model in model.py for fair comparison):
    ─────────────────────────────────────────────────────────────────────
    prob_real >= 0.85  →  Real
    prob_real >= 0.78  →  Likely Real
    prob_real >= 0.55  →  Uncertain
    prob_real >= 0.20  →  Likely Fake   (i.e. prob_fake between 0.45-0.80)
    prob_real <  0.20  →  Fake          (i.e. prob_fake > 0.80)
 
    Index convention (matches fine_tune_transformer.py label encoding):
        0 = FAKE
        1 = REAL
    """
    global _fine_tuned_model, _fine_tuned_tokenizer
 
    try:
        # Auto-load model if not already in memory
        if _fine_tuned_model is None:
            load_transformer_model()
 
        # Tokenize using the same max_length used during training
        inputs = _fine_tuned_tokenizer(
            text,
            truncation=True,
            padding=True,
            max_length=_max_length,
            return_tensors="pt",
        )
 
        # Inference
        with torch.no_grad():
            outputs = _fine_tuned_model(**inputs)
            probs   = torch.softmax(outputs.logits, dim=1)[0]
 
        # ====================================================
        # RAW PROBABILITIES
        # index 0 = FAKE  |  index 1 = REAL
        # ====================================================
 
        prob_fake = probs[0].item()
        prob_real = probs[1].item()
 
        logger.info(
            "Transformer probs → REAL=%.4f | FAKE=%.4f",
            prob_real,
            prob_fake,
        )
 
        # ====================================================
        # FIX 1 — ALIGNED THRESHOLDS (matches model.py LR)
        # Same bucket boundaries = direct metric comparison.
        # ====================================================
 
        if prob_real >= 0.85:
            label      = "Real"
            confidence = prob_real
 
        elif prob_real >= 0.78:
            label      = "Likely Real"
            confidence = prob_real
 
        elif prob_real >= 0.55:
            label      = "Uncertain"
            confidence = max(prob_real, prob_fake)
 
        elif prob_real >= 0.20:
            label      = "Likely Fake"
            confidence = prob_fake
 
        else:
            label      = "Fake"
            confidence = prob_fake
 
        logger.info(
            "Prediction: %s (confidence=%.4f)",
            label,
            confidence,
        )
 
        return TransformerPrediction(
            label      = label,
            confidence = round(confidence, 4),
            model_name = "distilbert-fake-news",
        )
 
    except Exception as e:
        logger.error("Transformer prediction failed: %s", e)
 
        return TransformerPrediction(
            label      = "Uncertain",
            confidence = 0.5,
            model_name = "error",
        )
 
 
# ============================================================
# CLI TESTING
# ============================================================
 
if __name__ == "__main__":
 
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )
 
    test_cases = [
        # (text, expected_direction)
        ("Australia won the 2023 cricket world cup",             "Real"),
        ("RBI announces new banking regulations",                "Real"),
        ("Narendra Modi is dead",                               "Fake"),
        ("WhatsApp will charge Rs 500 per message",             "Fake"),
        ("NASA confirms dinosaurs living in Himalayas",         "Fake"),
        ("Government giving Rs 5 lakh through WhatsApp form",   "Fake"),
        ("ISRO successfully launches satellite into orbit",     "Real"),
        ("Government secretly installing surveillance chips in Aadhaar cards", "Fake"),
    ]
 
    print("\n=== TESTING TRANSFORMER MODEL ===\n")
 
    correct = 0
    for text, expected in test_cases:
        result = predict_transformer(text)
        match  = "OK" if expected.lower() in result.label.lower() else "FAIL"
        print(f"[{match}] [{expected:10}] -> {result.label} ({result.confidence:.2%})")
        print(f"      {text}")
        print("-" * 65)
        if expected.lower() in result.label.lower():
            correct += 1
 
    print(f"\nQuick-test accuracy: {correct}/{len(test_cases)}")