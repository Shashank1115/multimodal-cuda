# src/bench_end2end.py
import time, numpy as np
from src.encode import encode_images_pil, encode_texts_clip
from src.faiss_search import build_or_load, faiss_search
from PIL import Image
import glob

# load DB
db = np.load("embeddings/images.npy")
db = db / np.linalg.norm(db, axis=1, keepdims=True)
index = build_or_load(db, index_path="embeddings/faiss_index.ivf", nlist=None)

# prepare Q image set (re-use some DB images)
paths = sorted(glob.glob("dataset/drive_subset/*.jpg"))[:100]
imgs = [Image.open(p).convert("RGB") for p in paths]
# time encode
t0 = time.perf_counter()
embs = encode_images_pil(imgs, batch_size=8)
t1 = time.perf_counter()
# time search
t2 = time.perf_counter()
ids, scores = faiss_search(index, embs, top_k=5)
t3 = time.perf_counter()
print(f"encode_total_s={(t1-t0):.4f}, search_total_s={(t3-t2):.4f}, end2end={(t3-t0):.4f}")
