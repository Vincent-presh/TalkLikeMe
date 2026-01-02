#!/usr/bin/env python3
"""
Prepare project files for Google Colab upload.

This script creates a zip file containing all necessary files
to run training on Google Colab with GPU support.

Usage:
    python scripts/prepare_for_colab.py
"""
import os
import zipfile
from pathlib import Path


def zip_project():
    """Zips the necessary files for Google Colab."""
    project_root = Path(__file__).parent.parent
    zip_path = project_root / "textlikeme_colab.zip"
    
    files_to_include = [
        "src",
        "configs",
        "data/processed",
        "scripts/01_preprocess.py",
        "scripts/02_train_sft.py",
        "scripts/03_train_reward.py",
        "scripts/04_train_ppo.py",
        "requirements.txt"
    ]
    
    print(f"Creating {zip_path}...")
    
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
        for item in files_to_include:
            path = project_root / item
            if path.is_dir():
                for root, _, files in os.walk(path):
                    for file in files:
                        file_path = Path(root) / file
                        # Don't include pycache or .DS_Store
                        if "__pycache__" in str(file_path) or ".DS_Store" in str(file_path):
                            continue
                        arcname = file_path.relative_to(project_root)
                        zipf.write(file_path, arcname)
                        print(f"  Added: {arcname}")
            else:
                if path.exists():
                    arcname = path.relative_to(project_root)
                    zipf.write(path, arcname)
                    print(f"  Added: {arcname}")
                else:
                    print(f"⚠️ Warning: {item} not found")

    print(f"\n✅ Created 'textlikeme_colab.zip'. Upload this to Google Colab Files!")
    print("\nIn Colab, run:")
    print("  !unzip textlikeme_colab.zip")
    print("  !pip install -r requirements.txt")
    print("  !python scripts/02_train_sft.py")


if __name__ == "__main__":
    zip_project()
