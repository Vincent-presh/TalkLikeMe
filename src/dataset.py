"""
Dataset classes for training.
"""
from datasets import load_dataset


def load_chat_dataset(train_path: str, val_path: str = None):
    """
    Loads chat datasets from JSONL files.
    
    Args:
        train_path: Path to training JSONL.
        val_path: Optional path to validation JSONL.
    
    Returns:
        DatasetDict with 'train' and optionally 'validation' splits.
    """
    data_files = {"train": train_path}
    if val_path:
        data_files["validation"] = val_path
    
    return load_dataset("json", data_files=data_files)
