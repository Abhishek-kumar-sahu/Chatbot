import os
import json
import random
import unicodedata
from collections import defaultdict
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments
)

# -------------------
# Config
# -------------------
MODEL_NAME = "microsoft/DialoGPT-small"
OUTPUT_DIR = "./my_finetuned_chatbot"
MAX_LEN = 128
KEEP_NON_ASCII = False
MAX_SAMPLES_PER_CLASS = 200   # cap per unique response to avoid imbalance

# -------------------
# 1. Load Tokenizer First
# -------------------
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer.pad_token is None:
    tokenizer.add_special_tokens({"pad_token": "[PAD]"})
    tokenizer.pad_token = "[PAD]"

if tokenizer.eos_token is None:
    tokenizer.eos_token = tokenizer.pad_token

# -------------------
# 2. Data Cleaning
# -------------------
def clean_text(text):
    text = unicodedata.normalize("NFKC", text)
    if not KEEP_NON_ASCII:
        text = text.encode("ascii", "ignore").decode()
    return text.strip()

with open("chat_data.json", "r", encoding="utf-8") as f:
    raw_data = json.load(f)

# group by response → to balance later
grouped = defaultdict(list)

for item in raw_data:
    inp = clean_text(item.get("input", ""))
    resp = clean_text(item.get("response", ""))
    if not inp or not resp:
        continue
    if len(inp) < 2 or len(resp) < 2:
        continue
    grouped[resp].append(inp)

# balance dataset: limit samples per response
balanced_data = []
for resp, inputs in grouped.items():
    sampled_inputs = random.sample(inputs, min(len(inputs), MAX_SAMPLES_PER_CLASS))
    for inp in sampled_inputs:
        balanced_data.append({
            "text": f"User: {inp}{tokenizer.eos_token}Bot: {resp}{tokenizer.eos_token}"
        })

print(f"Original dataset: {len(raw_data)} examples")
print(f"Balanced dataset: {len(balanced_data)} examples")

dataset = Dataset.from_list(balanced_data)
if len(dataset) < 2:
    raise SystemExit("Not enough training examples after balancing.")

dataset = dataset.train_test_split(test_size=0.1, seed=42)

# -------------------
# 3. Load Model
# -------------------
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
model.resize_token_embeddings(len(tokenizer))

# -------------------
# 4. Tokenization
# -------------------
def tokenize(batch):
    texts = [t + tokenizer.eos_token for t in batch["text"]]
    encodings = tokenizer(
        texts,
        truncation=True,
        padding="max_length",
        max_length=MAX_LEN
    )
    labels = []
    for ids in encodings["input_ids"]:
        labels.append([id if id != tokenizer.pad_token_id else -100 for id in ids])
    encodings["labels"] = labels
    return encodings

tokenized_datasets = dataset.map(tokenize, batched=True, remove_columns=["text"])

# -------------------
# 5. Training
# -------------------
training_args = TrainingArguments(
    output_dir="./results",
    overwrite_output_dir=True,
    learning_rate=5e-5,
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    num_train_epochs=5,
    weight_decay=0.01,
    save_total_limit=2,
    logging_dir="./logs",
    logging_steps=50,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["test"],
    tokenizer=tokenizer
)

# -------------------
# 6. Train & Save
# -------------------
trainer.train()
os.makedirs(OUTPUT_DIR, exist_ok=True)
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print("✅ Training complete. Model saved in", OUTPUT_DIR)
