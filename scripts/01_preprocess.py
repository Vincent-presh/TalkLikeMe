#!/usr/bin/env python3
"""
Step 1: Preprocess raw WhatsApp chats into training-ready JSONL.

Usage:
    python scripts/01_preprocess.py
"""
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.preprocess import process_chat_folder

# Configuration
RAW_DATA_DIR = "data/raw"
OUTPUT_TRAIN = "data/processed/train.jsonl"
OUTPUT_VAL = "data/processed/validation.jsonl"

# Names that identify the target user (the person we want the model to mimic)
TARGET_NAMES = ["Vincentpresh", "Vincent Precious", "Vincent", "Me"]


def main():
    print("=" * 60)
    print("Step 1: Preprocessing WhatsApp Chats")
    print("=" * 60)
    
    train_count, val_count = process_chat_folder(
        input_folder=RAW_DATA_DIR,
        output_train=OUTPUT_TRAIN,
        output_val=OUTPUT_VAL,
        target_names=TARGET_NAMES,
        val_split=0.1,
        max_history=6,
        seed=42
    )
    
    print("=" * 60)
    print(f"✅ Done! Train: {train_count}, Validation: {val_count}")
    print("=" * 60)


if __name__ == "__main__":
    main()
