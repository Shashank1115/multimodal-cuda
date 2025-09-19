# src/utils.py
import numpy as np
import os
from PIL import Image

def load_embeddings(kind="text"):
    path = os.path.join("embeddings", f"{kind}.npy")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Please put embeddings at embeddings/{kind}.npy")
    return np.load(path).astype("float32")



def top_k_from_scores(scores_row, k=10):
    if k >= scores_row.shape[0]:
        idx = np.argsort(-scores_row)
        return idx, scores_row[idx]
    cut = np.argpartition(-scores_row, k)[:k]
    topk_sorted = cut[np.argsort(-scores_row[cut])]
    return topk_sorted, scores_row[topk_sorted]

def image_path_for_index(idx, coco_dir="dataset/coco_subset"):
    for ext in ["jpg", "jpeg", "png"]:
        p = os.path.join(coco_dir, f"{idx}.{ext}")
        if os.path.exists(p):
            return p
    try:
        files = sorted(os.listdir(coco_dir))
        if idx < len(files):
            return os.path.join(coco_dir, files[idx])
    except Exception:
        pass
    return None
