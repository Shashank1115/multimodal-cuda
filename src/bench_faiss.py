# src/bench_faiss.py
import time
import numpy as np
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.faiss_search import build_or_load, faiss_search

# load DB embeddings
db = np.load("embeddings/images.npy")
# normalize
db = db / np.linalg.norm(db, axis=1, keepdims=True)

index = build_or_load(db, index_path="embeddings/faiss_index.ivf", nlist=100)


# sample queries
Q_desired = 100
N = db.shape[0]
if Q_desired <= N:
    replace = False
    Q = Q_desired
else:
    replace = True
    Q = Q_desired
rng = np.random.RandomState(1234)
qs = db[rng.choice(N, size=Q, replace=replace)]

# numpy vectorized
t0 = time.perf_counter()
scores = qs @ db.T
topk = np.argsort(-scores, axis=1)[:, :10]
t1 = time.perf_counter()
print("numpy vectorized total:", t1 - t0)

# faiss cpu
t0 = time.perf_counter()
ids, sc = faiss_search(index, qs, top_k=10)
t1 = time.perf_counter()
print("faiss cpu total:", t1 - t0)

print(f"N={N} Q={Q} (replace={replace}) topk=10")
