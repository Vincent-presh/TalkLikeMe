#!/usr/bin/env python3
"""
Step 3: Train Reward Model on collected human preferences.

This trains a reward model that scores responses based on human feedback.

Usage:
    python scripts/03_train_reward.py

Prerequisites:
    - Run app/chatbot.py and collect preferences in feedback/preferences.jsonl
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from datasets import load_dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from trl import RewardTrainer, RewardConfig
from peft import LoraConfig, TaskType

from src.utils import load_config, ensure_dir

CONFIG = load_config("configs/train_config.yaml")

MODEL_ID = CONFIG["model_id"]
FEEDBACK_FILE = "feedback/preferences.jsonl"
OUTPUT_DIR = CONFIG["output"]["reward_model"]


def preprocess_function(examples, tokenizer, max_length=512):
    """Preprocesses preference data for reward training."""
    new_examples = {
        "input_ids_chosen": [],
        "attention_mask_chosen": [],
        "input_ids_rejected": [],
        "attention_mask_rejected": [],
    }
    
    for prompt, chosen, rejected in zip(examples["prompt"], examples["chosen"], examples["rejected"]):
        # Tokenize chosen
        tokenized_chosen = tokenizer(
            f"User: {prompt}\nAssistant: {chosen}",
            truncation=True,
            max_length=max_length,
            padding="max_length"
        )
        # Tokenize rejected
        tokenized_rejected = tokenizer(
            f"User: {prompt}\nAssistant: {rejected}",
            truncation=True,
            max_length=max_length,
            padding="max_length"
        )
        
        new_examples["input_ids_chosen"].append(tokenized_chosen["input_ids"])
        new_examples["attention_mask_chosen"].append(tokenized_chosen["attention_mask"])
        new_examples["input_ids_rejected"].append(tokenized_rejected["input_ids"])
        new_examples["attention_mask_rejected"].append(tokenized_rejected["attention_mask"])
    
    return new_examples


def main():
    print("=" * 60)
    print("Step 3: Training Reward Model")
    print("=" * 60)
    
    # Check for feedback data
    if not Path(FEEDBACK_FILE).exists():
        print(f"❌ No feedback file found at {FEEDBACK_FILE}")
        print("   Run the chatbot (streamlit run app/chatbot.py) and collect preferences first!")
        return
    
    # Detect device
    if torch.backends.mps.is_available():
        DEVICE = "mps"
        print("✅ Using Apple MPS (Metal) GPU")
    elif torch.cuda.is_available():
        DEVICE = "cuda"
        print("✅ Using NVIDIA CUDA GPU")
    else:
        DEVICE = "cpu"
        print("⚠️ Using CPU (training will be slow)")
    
    # Load dataset
    print("Loading preference data...")
    dataset = load_dataset("json", data_files=FEEDBACK_FILE, split="train")
    print(f"Loaded {len(dataset)} preference pairs")
    
    if len(dataset) < 10:
        print("⚠️ Warning: Less than 10 preference pairs. Consider collecting more feedback.")
    
    # Load tokenizer
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Preprocess dataset
    print("Preprocessing data...")
    reward_config = CONFIG["reward"]
    processed_dataset = dataset.map(
        lambda x: preprocess_function(x, tokenizer, max_length=reward_config["max_length"]),
        batched=True,
        remove_columns=dataset.column_names
    )
    
    # Load model for sequence classification (reward scoring)
    # Use device-appropriate loading (BitsAndBytes only works on CUDA)
    print("Loading reward model...")
    
    if DEVICE == "cuda":
        # Use quantization on CUDA for memory efficiency
        from transformers import BitsAndBytesConfig
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_ID,
            num_labels=1,  # Single reward score
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True
        )
    else:
        # MPS/CPU: Load without quantization, use bfloat16 for efficiency
        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_ID,
            num_labels=1,  # Single reward score
            torch_dtype=torch.bfloat16,
            device_map={"": DEVICE},  # Force all layers to single device
            trust_remote_code=True
        )
    
    # LoRA config for reward model
    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.SEQ_CLS,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
    )
    
    # Training config
    ensure_dir(OUTPUT_DIR)
    training_args = RewardConfig(
        output_dir=OUTPUT_DIR,
        num_train_epochs=reward_config["num_epochs"],
        per_device_train_batch_size=reward_config["batch_size"],
        learning_rate=float(reward_config["learning_rate"]),  # Explicit cast
        logging_steps=10,
        save_strategy="epoch",
        report_to="none",
        remove_unused_columns=False,
        use_cpu=(DEVICE == "cpu"),
    )
    
    # Trainer - use processing_class instead of deprecated tokenizer
    trainer = RewardTrainer(
        model=model,
        args=training_args,
        processing_class=tokenizer,
        train_dataset=processed_dataset,
        peft_config=peft_config,
    )
    
    print("Starting reward model training...")
    trainer.train()
    
    print(f"Saving reward model to {OUTPUT_DIR}...")
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    
    print("=" * 60)
    print(f"✅ Reward Model trained and saved to: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
