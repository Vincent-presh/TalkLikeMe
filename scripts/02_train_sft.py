#!/usr/bin/env python3
"""
Step 2: Supervised Fine-Tuning (SFT).

Usage:
    python scripts/02_train_sft.py
"""
import sys
import os
from pathlib import Path

# Enable fast download (Rust-based) - must be set before transformers import
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig

from src.utils import load_config, ensure_dir

# Load configuration
CONFIG = load_config("configs/train_config.yaml")

MODEL_ID = CONFIG["model_id"]
TRAIN_PATH = CONFIG["data"]["train"]
VAL_PATH = CONFIG["data"]["validation"]
OUTPUT_DIR = CONFIG["output"]["sft_adapter"]


def main():
    print("=" * 60)
    print("Step 2: Supervised Fine-Tuning (SFT)")
    print(f"Model: {MODEL_ID}")
    print("=" * 60)
    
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
    
    # 1. Load Dataset
    print("Loading dataset...")
    dataset = load_dataset("json", data_files={
        "train": TRAIN_PATH,
        "validation": VAL_PATH
    })
    print(f"Train: {len(dataset['train'])}, Val: {len(dataset['validation'])}")

    # 2. Load Model & Tokenizer
    # Key fix: Use device_map={"": <device>} to force all layers onto one device.
    # This avoids the 'meta' device issue caused by automatic offloading.
    print(f"Loading model to {DEVICE}...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.padding_side = 'right'
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map={"": DEVICE},  # Force all layers to a single device (no offload)
        trust_remote_code=True
    )
    model.config.use_cache = False
    print("Model loaded successfully!")

    # 3. LoRA Configuration
    sft_config = CONFIG["sft"]
    peft_config = LoraConfig(
        lora_alpha=sft_config["lora_alpha"],
        lora_dropout=sft_config["lora_dropout"],
        r=sft_config["lora_r"],
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj"]
    )

    # 4. Training Arguments
    ensure_dir(OUTPUT_DIR)
    
    # NOTE: max_seq_length and packing go in SFTConfig (not SFTTrainer) in newer trl versions
    training_args = SFTConfig(
        output_dir=OUTPUT_DIR,
        num_train_epochs=sft_config["num_epochs"],
        per_device_train_batch_size=sft_config["batch_size"],
        per_device_eval_batch_size=sft_config["batch_size"],
        gradient_accumulation_steps=sft_config["gradient_accumulation_steps"],
        learning_rate=float(sft_config["learning_rate"]),  # Explicit cast to fix PyTorch TypeError
        weight_decay=0.001,
        logging_steps=25,
        save_strategy="steps",
        save_steps=100,
        eval_strategy="steps",
        eval_steps=100,
        report_to="none",
        max_length=sft_config["max_seq_length"], # Renamed from max_seq_length -> max_length in SFTConfig
        packing=False,
        use_cpu=(DEVICE == "cpu"),  # Important for CPU fallback
    )

    # 5. Trainer
    # NOTE: 'tokenizer' renamed to 'processing_class' in newer trl versions
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        peft_config=peft_config,
        processing_class=tokenizer,
    )

    print("Starting training...")
    trainer.train()

    print(f"Saving model to {OUTPUT_DIR}...")
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    
    print("=" * 60)
    print(f"✅ SFT Complete! Adapter saved to: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
