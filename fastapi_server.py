# fastapi_server.py
from fastapi import FastAPI, UploadFile, File, HTTPException, Request, Response
from pydantic import BaseModel
import numpy as np
import os
import time
from prometheus_client import Histogram, Counter, generate_latest, CONTENT_TYPE_LATEST

app = FastAPI(title="multimodal-cpu-search")

# Prometheus metrics
REQUEST_LATENCY = Histogram("http_request_duration_seconds", "Request latency", ["path", "method"])
REQUEST_COUNT = Counter("http_requests_total", "Total HTTP requests", ["path", "method", "status"])

@app.middleware("http")
async def metrics_middleware(request: Request, call_next):
    start = time.time()
    resp = await call_next(request)
    latency = time.time() - start
    REQUEST_LATENCY.labels(path=request.url.path, method=request.method).observe(latency)
    REQUEST_COUNT.labels(path=request.url.path, method=request.method, status=str(resp.status_code)).inc()
    return resp

@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

# Try to import your modules (adapt names if different)
try:
    import encode      # your encode.py
except Exception:
    encode = None

try:
    import faiss_search  # your faiss_search.py (build/search helpers)
except Exception:
    faiss_search = None

# fallback implementations if your modules are absent
DIM = 512
_index = None
_embeddings = None

def safe_encode_text(text: str):
    if encode and hasattr(encode, "encode_text"):
        return encode.encode_text(text)
    # fallback: random vector but deterministic
    v = np.frombuffer(text.encode("utf-8"), dtype=np.uint8).astype('float32')
    if v.size < DIM:
        v = np.pad(v, (0, DIM - v.size))
    return (v[:DIM] / (np.linalg.norm(v[:DIM]) + 1e-9)).astype('float32')

def safe_encode_image_bytes(b: bytes):
    if encode and hasattr(encode, "encode_image_bytes"):
        return encode.encode_image_bytes(b)
    # fallback: random seeded by content
    import numpy as np, hashlib
    h = hashlib.md5(b).digest()
    rng = np.random.RandomState(int.from_bytes(h[:4], 'little'))
    v = rng.randn(DIM).astype('float32')
    v /= (np.linalg.norm(v) + 1e-9)
    return v

@app.post("/encode_text")
async def rest_encode_text(payload: dict):
    if 'text' not in payload:
        raise HTTPException(status_code=400, detail="text missing")
    vec = safe_encode_text(payload['text'])
    return {"embedding": vec.tolist()}

@app.post("/encode_image")
async def rest_encode_image(file: UploadFile = File(...)):
    content = await file.read()
    vec = safe_encode_image_bytes(content)
    return {"embedding": vec.tolist()}

class SearchRequest(BaseModel):
    embedding: list
    top_k: int = 10

@app.post("/search")
async def search(req: SearchRequest):
    global _index, _embeddings
    if _index is None:
        raise HTTPException(status_code=500, detail="index not loaded")
    query = np.array(req.embedding, dtype='float32').reshape(1, -1)
    D, I = _index.search(query, req.top_k)
    return {"ids": I[0].tolist(), "dists": D[0].tolist()}

@app.post("/load_index")
async def load_index(payload: dict):
    """
    payload e.g. {"npy_path":"./embeddings/synthetic_10k.npy", "index_path": null}
    This will load a numpy embeddings file and create a cpu FAISS index in memory.
    """
    global _index, _embeddings
    npy_path = payload.get("npy_path")
    if not npy_path or not os.path.exists(npy_path):
        raise HTTPException(status_code=400, detail="npy_path invalid or missing")
    _embeddings = np.load(npy_path).astype('float32')
    # L2-normalize if not already
    norms = np.linalg.norm(_embeddings, axis=1, keepdims=True) + 1e-9
    _embeddings = _embeddings / norms
    import faiss
    dim = _embeddings.shape[1]
    _index = faiss.IndexFlatL2(dim)
    _index.add(_embeddings)
    return {"n": _embeddings.shape[0], "dim": dim}
