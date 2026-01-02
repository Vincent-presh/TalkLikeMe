#!/usr/bin/env python3
"""
Step 4: PPO Training to align model with human preferences.

This uses the trained reward model to fine-tune the SFT model via PPO.

Usage:
    python scripts/04_train_ppo.py

Prerequisites:
    - Run scripts/02_train_sft.py first
    - Run scripts/03_train_reward.py first
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSequenceClassification
from trl import PPOTrainer, PPOConfig, AutoModelForCausalLMWithValueHead
from peft import PeftModel

from src.utils import load_config, ensure_dir

CONFIG = load_config("configs/train_config.yaml")

MODEL_ID = CONFIG["model_id"]
SFT_ADAPTER_PATH = CONFIG["output"]["sft_adapter"]
REWARD_MODEL_PATH = CONFIG["output"]["reward_model"]
OUTPUT_DIR = CONFIG["output"]["ppo_adapter"]
TRAIN_DATA = CONFIG["data"]["train"]


def build_dataset(tokenizer, data_path):
    """Build dataset of prompts for PPO training."""
    dataset = load_dataset("json", data_files=data_path, split="train")
    
    def extract_and_tokenize(example):
        """Extract user prompts and tokenize them."""
        messages = example["messages"]
        # Find the last user message as the prompt
        for msg in reversed(messages):
            if msg["role"] == "user":
                query = msg["content"]
                # Tokenize for PPO
                tokens = tokenizer.encode(query, return_tensors="pt").squeeze()
                return {"query": query, "input_ids": tokens}
        return {"query": "", "input_ids": []}
    
    dataset = dataset.map(extract_and_tokenize)
    dataset = dataset.filter(lambda x: len(x["query"]) > 0)
    
    return dataset


def main():
    print("=" * 60)
    print("Step 4: PPO Alignment Training")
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
    
    # Verify prerequisites
    if not Path(SFT_ADAPTER_PATH).exists():
        print(f"❌ SFT adapter not found at {SFT_ADAPTER_PATH}")
        print("   Run scripts/02_train_sft.py first!")
        return
    
    if not Path(REWARD_MODEL_PATH).exists():
        print(f"❌ Reward model not found at {REWARD_MODEL_PATH}")
        print("   Run scripts/03_train_reward.py first!")
        return
    
    # Load tokenizer
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # Important for generation
    
    # Load base model first, then apply LoRA adapter
    print("Loading base model...")
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map={"": DEVICE},
        trust_remote_code=True
    )
    
    print("Applying SFT LoRA adapter...")
    # Load the LoRA adapter on top of base model
    sft_model = PeftModel.from_pretrained(base_model, SFT_ADAPTER_PATH)
    
    # Merge adapter weights for faster inference during PPO
    print("Merging adapter weights...")
    sft_model = sft_model.merge_and_unload()
    
    # Wrap with value head for PPO
    print("Adding value head for PPO...")
    model = AutoModelForCausalLMWithValueHead.from_pretrained(sft_model)
    
    # Load reference model (frozen copy for KL penalty)
    print("Loading reference model...")
    ref_base = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map={"": DEVICE},
        trust_remote_code=True
    )
    ref_model_with_adapter = PeftModel.from_pretrained(ref_base, SFT_ADAPTER_PATH)
    ref_model_merged = ref_model_with_adapter.merge_and_unload()
    ref_model = AutoModelForCausalLMWithValueHead.from_pretrained(ref_model_merged)
    
    # Freeze reference model
    for param in ref_model.parameters():
        param.requires_grad = False
    
    # Load reward model
    print("Loading reward model...")
    reward_model = AutoModelForSequenceClassification.from_pretrained(
        REWARD_MODEL_PATH,
        torch_dtype=torch.bfloat16,
        device_map={"": DEVICE},
        trust_remote_code=True
    )
    reward_model.eval()
    
    # Build dataset
    print("Loading training data...")
    dataset = build_dataset(tokenizer, TRAIN_DATA)
    print(f"Loaded {len(dataset)} training prompts")
    
    # PPO Config
    ppo_config = CONFIG["ppo"]
    ensure_dir(OUTPUT_DIR)
    
    config = PPOConfig(
        learning_rate=float(ppo_config["learning_rate"]),
        batch_size=ppo_config["batch_size"],
        mini_batch_size=1,
        gradient_accumulation_steps=4,
        ppo_epochs=4,
        log_with=None,
        project_kwargs={"logging_dir": OUTPUT_DIR},
    )
    
    # PPO Trainer
    ppo_trainer = PPOTrainer(
        config=config,
        model=model,
        ref_model=ref_model,
        processing_class=tokenizer,
    )
    
    print("Starting PPO training...")
    
    # Generation kwargs
    generation_kwargs = {
        "max_new_tokens": 100,
        "do_sample": True,
        "top_p": 0.9,
        "temperature": 0.7,
        "pad_token_id": tokenizer.pad_token_id,
    }
    
    # Training loop
    num_epochs = ppo_config.get("num_train_epochs", 1)
    
    for epoch in range(num_epochs):
        print(f"\n--- Epoch {epoch + 1}/{num_epochs} ---")
        
        # Process in batches
        batch_size = ppo_config["batch_size"]
        num_batches = len(dataset) // batch_size
        
        for batch_idx in range(num_batches):
            start_idx = batch_idx * batch_size
            end_idx = start_idx + batch_size
            batch = dataset[start_idx:end_idx]
            
            queries = batch["query"]
            query_tensors = []
            
            # Tokenize queries
            for query in queries:
                tokens = tokenizer.encode(query, return_tensors="pt").squeeze().to(DEVICE)
                query_tensors.append(tokens)
            
            # Generate responses
            response_tensors = []
            for query_tensor in query_tensors:
                response = ppo_trainer.generate(
                    query_tensor.unsqueeze(0),
                    **generation_kwargs
                )
                # Extract only the new tokens (response)
                response_tensor = response.squeeze()[len(query_tensor):]
                response_tensors.append(response_tensor)
            
            # Compute rewards
            rewards = []
            for query, response_tensor in zip(queries, response_tensors):
                response_text = tokenizer.decode(response_tensor, skip_special_tokens=True)
                
                # Get reward score
                reward_input = tokenizer(
                    f"User: {query}\nAssistant: {response_text}",
                    return_tensors="pt",
                    truncation=True,
                    max_length=512,
                    padding=True
                ).to(DEVICE)
                
                with torch.no_grad():
                    reward_output = reward_model(**reward_input)
                    reward_score = reward_output.logits.squeeze().float()
                
                rewards.append(reward_score)
            
            # PPO step
            try:
                stats = ppo_trainer.step(query_tensors, response_tensors, rewards)
                
                if batch_idx % 10 == 0:
                    avg_reward = sum(r.item() for r in rewards) / len(rewards)
                    print(f"  Batch {batch_idx}/{num_batches}: reward={avg_reward:.4f}")
            except Exception as e:
                print(f"  Batch {batch_idx} failed: {e}")
                continue
    
    # Save the aligned model
    print(f"\nSaving PPO-aligned model to {OUTPUT_DIR}...")
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    
    print("=" * 60)
    print(f"✅ PPO Training Complete! Model saved to: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
