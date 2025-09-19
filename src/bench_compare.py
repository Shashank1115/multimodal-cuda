# src/bench_compare.py
import time
import numpy as np
import sys, os
import argparse

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.faiss_search import build_or_load, faiss_search

# --- argparse for flexibility ---
parser = argparse.ArgumentParser()
parser.add_argument("--db", type=str, default="embeddings/images.npy", help="Path to embeddings .npy file")
parser.add_argument("--topk", type=int, default=5, help="Top-k results")
parser.add_argument("--q", type=int, default=100, help="Number of queries")
parser.add_argument("--runs", type=int, default=5, help="Number of runs for benchmarking")
args = parser.parse_args()

# load DB embeddings
db = np.load(args.db)
db = db / np.linalg.norm(db, axis=1, keepdims=True)  # normalize

index = build_or_load(db, index_path=None, nlist=100)

# sample queries
Q_desired = args.q
N = db.shape[0]
replace = Q_desired > N
rng = np.random.RandomState(1234)
qs = db[rng.choice(N, size=Q_desired, replace=replace)]

def bench_numpy():
    t0 = time.perf_counter()
    scores = qs @ db.T
    topk = np.argsort(-scores, axis=1)[:, :args.topk]
    t1 = time.perf_counter()
    return t1 - t0

def bench_faiss():
    t0 = time.perf_counter()
    ids, sc = faiss_search(index, qs, top_k=args.topk)
    t1 = time.perf_counter()
    return t1 - t0

# run benchmarks
print(f"[INFO] Running benchmarks on DB={args.db}, N={N}, Q={Q_desired}, runs={args.runs}")

times_numpy, times_faiss = [], []
for _ in range(args.runs):
    times_numpy.append(bench_numpy())
    times_faiss.append(bench_faiss())

print("numpy vectorized:", {
    "runs": args.runs,
    "min": min(times_numpy)/Q_desired,
    "p50": np.median(times_numpy)/Q_desired,
    "p95": np.percentile(times_numpy,95)/Q_desired
})
print("faiss:", {
    "runs": args.runs,
    "min": min(times_faiss)/Q_desired,
    "p50": np.median(times_faiss)/Q_desired,
    "p95": np.percentile(times_faiss,95)/Q_desired
})
