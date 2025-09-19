"""
build_embeddings.py

Creates real embeddings for a small demo dataset (text captions + images).
Saves:
 - embeddings/text.npy   -> (N, D_text)
 - embeddings/images.npy -> (N, D_img)
 - embeddings/metadata.json -> list of dicts: {"idx": i, "caption": "...", "image": "dataset/drive_subset/0.jpg"}

Usage (from project root):
    python src\build_embeddings.py

Notes:
 - Runs on CPU (device='cpu'). For bigger datasets, run on a GPU machine.
 - If dataset/drive_subset exists and has images + captions.txt, it will use them.
 - Otherwise it uses a small builtin demo of sample captions and tries to download a couple of images.
"""

import os
import json
from pathlib import Path
from PIL import Image
import numpy as np
import torch
from tqdm import tqdm
from pathlib import Path

# ---- User settings ----
DATA_DIR = Path("dataset") / "drive_subset"   # expected folder with images
CAPTIONS_FILE = DATA_DIR / "captions.txt"   # optional: one caption per line, same order as images
OUT_DIR = Path("embeddings")
TEXT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
MAX_ITEMS = 200   # how many items to encode (limit)
BATCH_SIZE_TEXT = 32
BATCH_SIZE_IM = 8

# ---- Helpers ----
def gather_images_and_captions():
    """
    Returns lists: image_paths (list of Path) and captions (list of str).
    If dataset exists and captions file exists, use them. Otherwise use fallback demo.
    """
    img_paths = []
    captions = []

    if DATA_DIR.exists() and DATA_DIR.is_dir():
        # collect image files sorted
        files = sorted([p for p in DATA_DIR.iterdir() if p.suffix.lower() in [".jpg", ".jpeg", ".png"]])
        if files:
            img_paths = files[:MAX_ITEMS]
            # If captions file exists, read lines
            if CAPTIONS_FILE.exists():
                with open(CAPTIONS_FILE, "r", encoding="utf8") as f:
                    caps = [line.strip() for line in f if line.strip()]
                # If caption count matches images, pair them; else generate placeholder captions
                if len(caps) >= len(img_paths):
                    captions = caps[:len(img_paths)]
                else:
                    captions = [f"Image {p.name}" for p in img_paths]
            else:
                # Simple automatic captions: file names to readable text
                captions = [p.stem.replace("_", " ").replace("-", " ") for p in img_paths]
            return img_paths, captions

    # Fallback demo (small built-in examples). We'll try to download a couple of images
    print("[INFO] dataset/drive_subset missing or empty — using built-in demo examples.")
    fallback_captions = [
        "A person riding a bicycle on the street",
        "A dog playing with a ball in the park",
        "A red sports car parked by the road",
        "A group of people sitting at a restaurant table",
        "A cat sleeping on a couch"
    ]
    # try to find any existing images in repo (else just use captions and leave image paths empty)
    sample_imgs = []
    for p in Path(".").rglob("*"):
        if p.suffix.lower() in [".jpg", ".jpeg", ".png"] and "drive_subset" not in str(p):
            sample_imgs.append(p)
        if len(sample_imgs) >= len(fallback_captions):
            break

    if sample_imgs:
        img_paths = sample_imgs[:len(fallback_captions)]
    else:
        img_paths = [None] * len(fallback_captions)  # no images; UI will fallback to caption-only

    return img_paths, fallback_captions

# ---- Main ----
def main():
    device = "cpu"
    # load models
    print(f"[INFO] Loading text model {TEXT_MODEL_NAME} (CPU)...")
    from sentence_transformers import SentenceTransformer
    text_model = SentenceTransformer(TEXT_MODEL_NAME, device=device)

    print(f"[INFO] Loading CLIP model {CLIP_MODEL_NAME} (CPU)...")
    from transformers import CLIPProcessor, CLIPModel
    clip_model = CLIPModel.from_pretrained(CLIP_MODEL_NAME).to(device)
    clip_proc = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)

    # gather data
    img_paths, captions = gather_images_and_captions()
    N = min(len(captions), MAX_ITEMS)
    img_paths = img_paths[:N]
    captions = captions[:N]
    print(f"[INFO] Preparing {N} items for embedding.")

    # create output dir
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # encode texts in batches
    print("[INFO] Encoding text captions...")
    all_text_embs = []
    for i in range(0, N, BATCH_SIZE_TEXT):
        batch = captions[i : i + BATCH_SIZE_TEXT]
        with torch.no_grad():
            emb = text_model.encode(batch, batch_size=len(batch), convert_to_numpy=True, show_progress_bar=False, normalize_embeddings=True)
        all_text_embs.append(emb.astype("float32"))
    text_embs = np.vstack(all_text_embs)
    print(f"[INFO] text embeddings shape: {text_embs.shape}")

    # encode images (skip None paths)
    print("[INFO] Encoding images (CLIP)...")
    all_img_embs = []
    valid_img_paths = []
    for i in range(0, N, BATCH_SIZE_IM):
        batch_paths = img_paths[i : i + BATCH_SIZE_IM]
        batch_imgs = []
        batch_idxs = []
        for j, p in enumerate(batch_paths):
            if p is None:
                continue
            try:
                im = Image.open(p).convert("RGB")
                batch_imgs.append(im)
                batch_idxs.append(p)
            except Exception as e:
                print(f"[WARN] Could not open image {p}: {e}")
        if not batch_imgs:
            continue
        inputs = clip_proc(images=batch_imgs, return_tensors="pt", padding=True)
        with torch.no_grad():
            feats = clip_model.get_image_features(**inputs)
            # normalize on torch
            feats = feats / feats.norm(p=2, dim=-1, keepdim=True)
            all_img_embs.append(feats.cpu().numpy().astype("float32"))
        valid_img_paths.extend(batch_idxs)

    if all_img_embs:
        image_embs = np.vstack(all_img_embs)
    else:
        # no images found: create dummy zero embeddings so sizes match text_embs
        image_embs = np.zeros_like(text_embs)
    print(f"[INFO] image embeddings shape: {image_embs.shape}")

    # If image_embs has fewer entries than text_embs (because some paths were None), pad with zeros
    if image_embs.shape[0] < text_embs.shape[0]:
        pad_count = text_embs.shape[0] - image_embs.shape[0]
        pad = np.zeros((pad_count, image_embs.shape[1]), dtype="float32")
        image_embs = np.vstack([image_embs, pad])

    # Save arrays
    np.save(OUT_DIR / "text.npy", text_embs)
    np.save(OUT_DIR / "images.npy", image_embs)
    print(f"[INFO] Saved embeddings to {OUT_DIR}/text.npy and {OUT_DIR}/images.npy")

    # Save metadata (index -> caption, image path)
    metadata = []
    for idx in range(N):
        mp = str(valid_img_paths[idx]) if idx < len(valid_img_paths) else None
        metadata.append({"idx": idx, "caption": captions[idx], "image": mp})
    with open(OUT_DIR / "metadata.json", "w", encoding="utf8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    print(f"[INFO] Saved metadata ({len(metadata)} items) to {OUT_DIR}/metadata.json")
    print("[DONE] build_embeddings finished.")

if __name__ == "__main__":
    main()
