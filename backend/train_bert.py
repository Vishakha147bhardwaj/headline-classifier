import os
import pandas as pd
import torch
from datasets import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

# 1. Load & standardize datasets
welfake = pd.read_csv("data/WELFake_Dataset.csv")[["title", "label"]].dropna()
welfake.columns = ["headline", "label"]
welfake["label"] = welfake["label"].map({0: "Fake", 1: "Reliable"})

clickbait = pd.read_csv("data/clickbait_data.csv")[["headline", "clickbait"]].dropna()
clickbait.columns = ["headline", "label"]
clickbait["label"] = clickbait["label"].map({1: "Clickbait", 0: "Reliable"})

df = pd.concat([welfake, clickbait], ignore_index=True)
df["headline"] = df["headline"].astype(str).str.strip()
df = df[df["headline"].str.len() > 10].drop_duplicates(subset=["headline"])

# Sample 4,000 per class (12,000 total) for fast local fine-tuning on Mac
df = df.groupby("label", group_keys=False).sample(n=4000, random_state=42)

label2id = {"Reliable": 0, "Clickbait": 1, "Fake": 2}
id2label = {0: "Reliable", 1: "Clickbait", 2: "Fake"}
df["label"] = df["label"].map(label2id)

# 2. Convert to Hugging Face Dataset & Tokenize
dataset = Dataset.from_pandas(df[["headline", "label"]]).train_test_split(test_size=0.15, seed=42)
model_name = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)

def tokenize(batch):
    return tokenizer(batch["headline"], truncation=True, padding="max_length", max_length=64)

tokenized_ds = dataset.map(tokenize, batched=True)

# 3. Load Model & Configure Training
model = AutoModelForSequenceClassification.from_pretrained(
    model_name, num_labels=3, id2label=id2label, label2id=label2id
)

training_args = TrainingArguments(
    output_dir="./results",
    eval_strategy="epoch",
    save_strategy="no",
    learning_rate=2e-5,
    per_device_train_batch_size=32,
    per_device_eval_batch_size=32,
    num_train_epochs=2,
    weight_decay=0.01,
    logging_steps=50,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_ds["train"],
    eval_dataset=tokenized_ds["test"],
)

print("Fine-tuning DistilBERT...")
trainer.train()

# 4. Save Fine-Tuned Model & Tokenizer
save_path = "model/bert_headline_model"
os.makedirs(save_path, exist_ok=True)
model.save_pretrained(save_path)
tokenizer.save_pretrained(save_path)
print(f"Fine-tuned model saved to {save_path}!")
