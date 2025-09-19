# src/synth_db.py
import numpy as np, os
def make_synth(N=10000, D=512, out="embeddings/images_synth.npy"):
    rng = np.random.RandomState(42)
    embs = rng.normal(size=(N,D)).astype("float32")
    embs = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-12)
    os.makedirs("embeddings", exist_ok=True)
    np.save(out, embs)
    print(f"Saved {out} shape {embs.shape}")

if __name__=="__main__":
    make_synth(10000,512,"embeddings/images_synth_10k.npy")
    make_synth(50000,512,"embeddings/images_synth_50k.npy")
