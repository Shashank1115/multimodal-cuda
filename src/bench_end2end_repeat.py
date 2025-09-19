# src/bench_end2end_repeat.py
import time, csv, numpy as np, os
from src.encode import encode_images_pil, encode_texts_clip
from src.faiss_search import build_or_load, faiss_search
from PIL import Image
import glob
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--runs", type=int, default=10)
parser.add_argument("--topk", type=int, default=5)
parser.add_argument("--q", type=int, default=50)
args = parser.parse_args()

# Load DB and index
db = np.load("embeddings/images.npy")
db = db / np.linalg.norm(db, axis=1, keepdims=True)
index = build_or_load(db, index_path="embeddings/faiss_index.ivf", nlist=None, force_rebuild=False)

# prepare Q images (use random DB images)
rng = np.random.RandomState(1234)
N = db.shape[0]
indices = rng.choice(N, size=args.q, replace=True)
paths = sorted(glob.glob("dataset/drive_subset/*"))
sel_paths = [paths[i % len(paths)] for i in indices]

# run
rows = []
for r in range(args.runs):
    imgs = [Image.open(p).convert("RGB") for p in sel_paths]
    t0 = time.perf_counter()
    embs = encode_images_pil(imgs, batch_size=8)
    t1 = time.perf_counter()
    ids, scores = faiss_search(index, embs, top_k=args.topk)
    t2 = time.perf_counter()
    rows.append({"run": r, "encode_s": t1-t0, "search_s": t2-t1, "end2end_s": t2-t0, "q": args.q})
    print(f"run {r}: encode {t1-t0:.4f}s search {t2-t1:.4f}s end2end {t2-t0:.4f}s")

out = "results/end2end_bench.csv"
os.makedirs("results", exist_ok=True)
with open(out, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
print("Saved", out)
