"""
Fine-tune DistilBERT for Fake News Detection
=============================================
Run this script in Google Colab with GPU enabled.

Upload your IFND.csv to Colab and run this script.
It will save the fine-tuned model for use in your backend.
"""

import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from transformers import (
    DistilBertTokenizer,
    DistilBertForSequenceClassification,
    Trainer,
    TrainingArguments,
)
from google.colab import files

# Check GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ============================================================
# 1. LOAD DATA
# ============================================================
print("\n" + "="*50)
print("LOADING DATA")
print("="*50)

# Upload dataset
print("Please upload IFND.csv")
files.upload()

# Load dataset
df = pd.read_csv('IFND.csv', encoding='latin-1')
df = df.dropna(subset=['Statement'])

X = df['Statement'].tolist()
y_raw = df['Label'].astype(str).str.strip().str.upper().map(
    {"TRUE": "REAL", "FAKE": "FAKE"}
)
mask = y_raw.notna()
X = [x for i, x in enumerate(X) if mask.iloc[i]]
y_raw = y_raw[mask]

# Convert to binary: FAKE=0, REAL=1
y = (y_raw == "REAL").astype(int).tolist()

print(f"Total samples: {len(X)}")
print(f"REAL: {sum(y)}, FAKE: {len(y) - sum(y)}")

# Split data
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.15, random_state=42, stratify=y,
)
print(f"Training: {len(X_train)}, Validation: {len(X_val)}")

# ============================================================
# 2. PREPARE DATASET
# ============================================================
print("\n" + "="*50)
print("PREPARING DATASET")
print("="*50)

tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")

class FakeNewsDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]

        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(),
            "attention_mask": encoding["attention_mask"].squeeze(),
            "labels": torch.tensor(label, dtype=torch.long),
        }

train_dataset = FakeNewsDataset(X_train, y_train, tokenizer)
val_dataset = FakeNewsDataset(X_val, y_val, tokenizer)

# ============================================================
# 3. LOAD MODEL
# ============================================================
print("\n" + "="*50)
print("LOADING MODEL")
print("="*50)

model = DistilBertForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=2,
)
model.to(device)

# ============================================================
# 4. TRAIN
# ============================================================
print("\n" + "="*50)
print("TRAINING")
print("="*50)

def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = predictions.argmax(axis=1)
    accuracy = accuracy_score(labels, predictions)
    return {"accuracy": accuracy}

training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=3,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    warmup_steps=100,
    weight_decay=0.01,
    logging_dir="./logs",
    logging_steps=100,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="eval_accuracy",
    greater_is_better=True,
    fp16=True,  # Use FP16 for faster training
    seed=42,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    compute_metrics=compute_metrics,
)

# Train
trainer.train()

# ============================================================
# 5. EVALUATE
# ============================================================
print("\n" + "="*50)
print("EVALUATION RESULTS")
print("="*50)

eval_results = trainer.evaluate()
print(f"Validation Accuracy: {eval_results['eval_accuracy']:.4f}")

# Get predictions for detailed report
predictions = trainer.predict(val_dataset)
y_pred = predictions.predictions.argmax(axis=1)

print("\nClassification Report:")
print(classification_report(y_val, y_pred, target_names=["FAKE", "REAL"]))

# ============================================================
# 6. SAVE MODEL
# ============================================================
print("\n" + "="*50)
print("SAVING MODEL")
print("="*50)

model.save_pretrained("distilbert_fake_news")
tokenizer.save_pretrained("distilbert_fake_news")

# Download the model
print("\nDownloading model files...")
!zip -r distilbert_fake_news.zip distilbert_fake_news
files.download("distilbert_fake_news.zip")

print("\n" + "="*50)
print("DONE!")
print("="*50)
print("""
Next steps:
1. Extract the zip file
2. Copy the 'distilbert_fake_news' folder to your backend/models/ folder
3. Update transformer_model.py to use the fine-tuned model
""")