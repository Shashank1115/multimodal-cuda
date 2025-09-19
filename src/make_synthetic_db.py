# src/make_synthetic_db.py
"""
Make a larger synthetic embedding DB by using your real image embeddings as seed.
Saves:
 - embeddings/images_large.npy
 - embeddings/metadata_large.json
Usage:
    python -m src.make_synthetic_db
"""

import numpy as np
import json, os, sys
from pathlib import Path

# settings (change if you want)
OUT_DIR = Path("embeddings")
REAL_EMB_PATH = OUT_DIR / "images.npy"      # your real image embeddings (must exist)
OUT_EMB_PATH = OUT_DIR / "images_large.npy"
OUT_META_PATH = OUT_DIR / "metadata_large.json"
N_TARGET = 10000      # total desired database size (real + synthetic)
NOISE_SCALE = 0.05    # amplitude of noise added to real embeddings

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not REAL_EMB_PATH.exists():
        raise SystemExit(f"Real embeddings not found at {REAL_EMB_PATH}. Run build_embeddings.py first.")

    real = np.load(REAL_EMB_PATH).astype("float32")
    N_real, D = real.shape
    if N_real >= N_TARGET:
        print(f"[info] real embeddings already >= N_TARGET ({N_real} >= {N_TARGET}). Copying to images_large.npy.")
        np.save(OUT_EMB_PATH, real[:N_TARGET])
        meta = [{"idx": int(i), "caption": None, "image": None} for i in range(N_target)]
        with open(OUT_META_PATH, "w", encoding="utf8") as f:
            json.dump(meta, f)
        return

    n_synth = N_TARGET - N_real
    rng = np.random.RandomState(12345)

    # Create synthetic by sampling from normal and mixing with small copies of real ones
    # This produces embeddings with similar distribution to the real ones.
    synth = rng.randn(n_synth, D).astype("float32")
    # Mix with random real vectors scaled down and add small noise for realism
    idx = rng.randint(0, N_real, size=n_synth)
    synth = synth * NOISE_SCALE + real[idx] * (1.0 - NOISE_SCALE)

    all_embs = np.vstack([real, synth])
    # L2-normalize
    norms = np.linalg.norm(all_embs, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    all_embs = (all_embs / norms).astype("float32")

    np.save(OUT_EMB_PATH, all_embs)
    print(f"[done] Saved synthetic DB {OUT_EMB_PATH} shape={all_embs.shape}")

    # create simple metadata (image path None for synthetic items)
    meta = []
    for i in range(all_embs.shape[0]):
        if i < N_real:
            meta.append({"idx": int(i), "caption": None, "image": None})
        else:
            meta.append({"idx": int(i), "caption": f"synthetic_{i}", "image": None})
    with open(OUT_META_PATH, "w", encoding="utf8") as f:
        json.dump(meta, f)
    print(f"[done] Saved metadata {OUT_META_PATH} with {len(meta)} entries")

if __name__ == "__main__":
    main()
