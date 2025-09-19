# src/faiss_search.py
import os
import faiss
import numpy as np

INDEX_PATH = "embeddings/faiss_index.ivf"

def _choose_nlist(N):
    # conservative choice for nlist
    return max(4, int(np.sqrt(max(1, N))))

def build_faiss_index(embs: np.ndarray, index_path: str = None, nlist: int = None):
    """
    Builds a FAISS index on normalized embeddings.
    Falls back to IndexFlatIP if dataset is too small for IVF.
    """
    N, D = embs.shape
    embs = embs.astype("float32")

    # pick nlist if not provided
    if nlist is None:
        nlist = _choose_nlist(N)

    # If dataset too small compared to nlist, use flat
    if N < max(100, nlist):
        print(f"[faiss] using IndexFlatIP (N={N} < recommended nlist={nlist})")
        index = faiss.IndexFlatIP(D)
        index.add(embs)
        if index_path:
            faiss.write_index(index, index_path)
        return index

    quantizer = faiss.IndexFlatIP(D)
    index = faiss.IndexIVFFlat(quantizer, D, nlist, faiss.METRIC_INNER_PRODUCT)

    if not index.is_trained:
        train_n = min(N, max(1000, N // 10))
        train_n = min(train_n, N)
        index.train(embs[:train_n])
    index.add(embs)

    if index_path:
        faiss.write_index(index, index_path)
    return index

def load_faiss_index(index_path: str):
    if not os.path.exists(index_path):
        raise FileNotFoundError(index_path)
    return faiss.read_index(index_path)

def faiss_search(index, query_embs: np.ndarray, top_k: int = 10):
    """
    query_embs: (Q, D) float32 (should be normalized)
    returns: (ids, scores)
    """
    q = query_embs.astype("float32")
    # check index dim if available
    idx_d = getattr(index, "d", None)
    if idx_d is not None and q.shape[1] != idx_d:
        raise ValueError(f"FAISS dimension mismatch: query_dim={q.shape[1]} vs index_dim={idx_d}")

    if isinstance(index, faiss.IndexIVF):
        index.nprobe = max(1, min(16, getattr(index, "nprobe", 8)))
    distances, ids = index.search(q, top_k)
    return ids, distances

def build_or_load(embs: np.ndarray, index_path: str = INDEX_PATH, nlist: int = None, force_rebuild: bool = False):
    if index_path and os.path.exists(index_path) and not force_rebuild:
        try:
            idx = load_faiss_index(index_path)
            print(f"[faiss] loaded index from {index_path}")
            # sanity check dims
            idx_d = getattr(idx, "d", None)
            if idx_d is not None and idx_d != embs.shape[1]:
                print("[faiss] index dimension mismatch with DB, will rebuild index")
                idx = None
            if idx is not None:
                return idx
        except Exception:
            print("[faiss] failed to load index, rebuilding...")

    idx = build_faiss_index(embs, index_path=index_path, nlist=nlist)
    print(f"[faiss] built index (n={embs.shape[0]}, d={embs.shape[1]})")
    return idx
def index_to_gpu(index, gpu_id=0):
    """
    Move a FAISS CPU index to GPU. Returns (gpu_index, gpu_res) where gpu_res is a Faiss StandardGpuResources
    or (index, None) on failure.
    """
    try:
        # lazy import to avoid hard dependency when user only has faiss-cpu
        res = faiss.StandardGpuResources()
        gpu_index = faiss.index_cpu_to_gpu(res, gpu_id, index)
        print(f"[faiss] moved index to GPU {gpu_id}")
        return gpu_index, res
    except Exception as e:
        print(f"[faiss] index_to_gpu failed: {e}")
        return index, None