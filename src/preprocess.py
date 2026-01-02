"""
Preprocessing module for WhatsApp chat data.
Converts raw WhatsApp exports into training-ready JSONL format.
"""
import os
import re
import json
import random
from typing import List, Dict, Tuple
from pathlib import Path

# WhatsApp message regex pattern
WHATSAPP_PATTERN = re.compile(r"^\[(\d{2}/\d{2}/\d{4}), (\d{2}:\d{2}:\d{2})\] (.*?): (.*)")

SYSTEM_MESSAGES = [
    "messages and calls are end-to-end encrypted", "created this group",
    "added", "removed", "left", "changed the group", "omitted", "joined using", 
    "video omitted", "audio omitted", "deleted this message", 
    "default timer for disappearing messages", "updated the message timer", 
    "Missed voice call", "This message was edited", "Voice call",
    "sticker omitted", "image omitted", "document omitted", "location:",
    "You turned off disappearing messages", "Tap to change"
]


def is_system_message(message: str) -> bool:
    """Check if a message is a WhatsApp system message."""
    message_lower = message.lower()
    return any(sys_msg in message_lower for sys_msg in SYSTEM_MESSAGES)


def is_target_user(sender: str, target_names: List[str]) -> bool:
    """Check if the sender is the target user (the one we want to mimic)."""
    return any(name.lower() in sender.lower() for name in target_names)


def parse_chat_file(file_path: str) -> List[Dict]:
    """
    Parses a single WhatsApp chat file into a list of messages.
    
    Returns:
        List of dicts with keys: role, original_sender, content
    """
    with open(file_path, "r", encoding="utf-8") as file:
        lines = file.readlines()

    messages = []
    
    for line in lines:
        match = WHATSAPP_PATTERN.match(line)
        if match:
            date, time, sender, message = match.groups()
            if is_system_message(message):
                continue
            
            messages.append({
                "original_sender": sender.strip(),
                "content": message.strip(),
                "date": date,
                "time": time
            })
        else:
            # Handle multi-line messages
            if messages and line.strip():
                messages[-1]["content"] += "\n" + line.strip()
    
    return messages


def assign_roles(messages: List[Dict], target_names: List[str]) -> List[Dict]:
    """Assigns 'user' or 'assistant' role based on target_names."""
    for msg in messages:
        msg["role"] = "assistant" if is_target_user(msg["original_sender"], target_names) else "user"
    return messages


def merge_consecutive_messages(messages: List[Dict]) -> List[Dict]:
    """Merges consecutive messages from the same role."""
    if not messages:
        return []

    merged = []
    current_msg = messages[0].copy()
    
    for next_msg in messages[1:]:
        if next_msg["role"] == current_msg["role"]:
            current_msg["content"] += "\n" + next_msg["content"]
        else:
            merged.append({"role": current_msg["role"], "content": current_msg["content"]})
            current_msg = next_msg.copy()
    merged.append({"role": current_msg["role"], "content": current_msg["content"]})
    
    return merged


def create_training_examples(messages: List[Dict], max_history: int = 6) -> List[Dict]:
    """
    Creates training examples from merged messages.
    Each example is a conversation ending with an assistant response.
    """
    examples = []
    
    for i in range(len(messages)):
        if messages[i]["role"] == "assistant":
            # Ensure previous message is from user (which it should be due to merging, but good to check)
            if i > 0 and messages[i-1]["role"] == "user":
                start_index = max(0, i - max_history)
                
                # IMPORTANT: Ensure conversation starts with USER
                # If start_index points to an assistant message, skip it
                if messages[start_index]["role"] == "assistant":
                    start_index += 1
                
                context = messages[start_index : i+1]
                
                # Double check to prevent empty or invalid contexts
                if not context or context[0]["role"] != "user":
                    continue
                    
                # Clean context to only include role and content
                clean_context = [{"role": m["role"], "content": m["content"]} for m in context]
                examples.append({"messages": clean_context})
    
    return examples


def process_chat_folder(
    input_folder: str,
    output_train: str,
    output_val: str,
    target_names: List[str],
    val_split: float = 0.1,
    max_history: int = 6,
    seed: int = 42
) -> Tuple[int, int]:
    """
    Processes all chat files in a folder and outputs train/validation JSONL files.
    
    Args:
        input_folder: Path to folder containing .txt chat exports.
        output_train: Path for training JSONL output.
        output_val: Path for validation JSONL output.
        target_names: List of names for the user to mimic (e.g., ["Vincent", "Me"]).
        val_split: Fraction of data for validation.
        max_history: Max context messages to include.
        seed: Random seed for shuffling.
    
    Returns:
        Tuple of (train_count, val_count).
    """
    random.seed(seed)
    all_examples = []
    
    input_path = Path(input_folder)
    files = list(input_path.glob("*.txt"))
    print(f"Found {len(files)} chat files in {input_folder}")

    for file_path in files:
        raw_messages = parse_chat_file(str(file_path))
        messages_with_roles = assign_roles(raw_messages, target_names)
        merged = merge_consecutive_messages(messages_with_roles)
        examples = create_training_examples(merged, max_history=max_history)
        all_examples.extend(examples)

    print(f"Total extracted conversations: {len(all_examples)}")
    
    # Shuffle and split
    random.shuffle(all_examples)
    split_idx = int(len(all_examples) * (1 - val_split))
    train_data = all_examples[:split_idx]
    val_data = all_examples[split_idx:]

    # Ensure output directories exist
    Path(output_train).parent.mkdir(parents=True, exist_ok=True)
    Path(output_val).parent.mkdir(parents=True, exist_ok=True)

    # Save
    with open(output_train, "w", encoding="utf-8") as f:
        for ex in train_data:
            f.write(json.dumps(ex) + "\n")
            
    with open(output_val, "w", encoding="utf-8") as f:
        for ex in val_data:
            f.write(json.dumps(ex) + "\n")

    print(f"Training samples: {len(train_data)} -> {output_train}")
    print(f"Validation samples: {len(val_data)} -> {output_val}")
    
    return len(train_data), len(val_data)
