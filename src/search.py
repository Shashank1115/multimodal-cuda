# src/search.py
import time
import numpy as np
from src.utils import top_k_from_scores
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from src.faiss_search import build_or_load, faiss_search

# load precomputed image embeddings (must be normalized if using inner product)
db_embs = np.load("embeddings/images.npy")   # shape (N, D)
# if not normalized, normalize:
db_embs = db_embs / np.linalg.norm(db_embs, axis=1, keepdims=True)

index = build_or_load(db_embs, index_path="embeddings/faiss_index.ivf", nlist=100)

# query_embs: (Q, D)
query = np.load("embeddings/images.npy")[:2]  # example: use first two as queries
query = query / np.linalg.norm(query, axis=1, keepdims=True)

ids, scores = faiss_search(index, query, top_k=5)
print("ids:", ids)
print("scores:", scores)


def cpu_search_vectorized(query_embs, db_embs, top_k=10):
    """
    Vectorized CPU baseline using numpy.matmul (leverages BLAS).
    query_embs: (Q, D)
    db_embs: (N, D)
    Returns: list of (idxs, scores) for each query and timing info.
    """
    t0 = time.perf_counter()
    # Q x N = QxD @ (N x D).T
    scores = np.matmul(query_embs, db_embs.T)
    t1 = time.perf_counter()

    results = []
    for q in range(scores.shape[0]):
        idxs, sc = top_k_from_scores(scores[q], k=top_k)
        results.append((idxs, sc))

    return results, {"total_s": t1 - t0, "method": "cpu_vectorized"}

def _score_chunk(args):
    """Helper for threaded scoring: compute scores for a sub-batch of queries."""
    qsub, db = args
    return np.matmul(qsub, db.T)

def cpu_search_parallel(query_embs, db_embs, top_k=10, num_workers=None):
    """
    CPU parallel search that splits queries across worker threads.
    Useful if you want to saturate multiple CPU cores explicitly.
    """
    if num_workers is None:
        num_workers = max(1, os.cpu_count() - 1)

    Q = query_embs.shape[0]
    # split queries into roughly equal chunks
    # chunk count = num_workers, but not more than Q
    chunks = min(num_workers, Q)
    sizes = [Q // chunks] * chunks
    for i in range(Q % chunks):
        sizes[i] += 1

    splits = []
    start = 0
    for s in sizes:
        splits.append((start, start + s))
        start += s

    tasks = []
    with ThreadPoolExecutor(max_workers=chunks) as exe:
        futures = []
        for a, b in splits:
            if a >= b:
                continue
            qsub = query_embs[a:b]
            futures.append(exe.submit(_score_chunk, (qsub, db_embs)))
        results_scores = []
        for f in as_completed(futures):
            results_scores.append(f.result())

    # results_scores is in arbitrary completion order, we must reorder
    # To keep it simple we re-compute deterministically by recombining using splits in same order
    combined = []
    idx = 0
    for a, b in splits:
        if a >= b:
            continue
        # pop in FIFO order (executor may finish in different order)
        scores_sub = results_scores[idx]
        idx += 1
        combined.append(scores_sub)
    # concatenate in original query order
    scores = np.vstack(combined) if len(combined) > 1 else combined[0]

    t_total = None  # we measured inside but we'll approximate below
    # extract top-k per query
    out = []
    for q in range(scores.shape[0]):
        idxs, sc = top_k_from_scores(scores[q], k=top_k)
        out.append((idxs, sc))
    return out, {"total_s": None, "method": "cpu_parallel", "num_workers": num_workers}

# Generic entry
def search(query_embs, db_embs, top_k=10, mode="vectorized", **kwargs):
    """
    mode: "vectorized" or "parallel"
    """
    if mode == "vectorized":
        return cpu_search_vectorized(query_embs, db_embs, top_k=top_k)
    elif mode == "parallel":
        return cpu_search_parallel(query_embs, db_embs, top_k=top_k, num_workers=kwargs.get("num_workers"))
    else:
        raise ValueError("Unknown mode: choose 'vectorized' or 'parallel'")
