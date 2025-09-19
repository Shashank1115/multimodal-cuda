"""
dataset.py

Downloads a small subset of BDD100K images (via Hugging Face datasets)
and prepares them for the multimodal search demo.

- Saves images in dataset/drive_subset/
- Saves captions.txt (1 caption per image)

Usage (from project root):
    python src\dataset.py
"""

import os
from pathlib import Path

def prepare_drive_subset(n_samples=20):
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError("Please install datasets first: pip install datasets")

    print(f"[INFO] Downloading {n_samples} samples from BDD100K...")
    ds = load_dataset("bdd100k", split=f"train[:{n_samples}]")

    out_dir = Path("dataset") / "drive_subset"
    out_dir.mkdir(parents=True, exist_ok=True)

    captions = []
    for i, example in enumerate(ds):
        img = example["image"]  # PIL Image
        img_path = out_dir / f"{i}.jpg"
        img.save(img_path)

        # Use metadata if available, else fallback caption
        cap = example.get("scene", "traffic scene")
        captions.append(cap)

    # Save captions
    cap_file = out_dir / "captions.txt"
    with open(cap_file, "w", encoding="utf8") as f:
        for c in captions:
            f.write(c + "\n")

    print(f"✅ Saved {len(captions)} images to {out_dir}")
    print(f"✅ Captions saved to {cap_file}")

if __name__ == "__main__":
    prepare_drive_subset(n_samples=20)
