# src/benchmark.py
import numpy as np
import time

import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.utils import load_embeddings
from src.search import cpu_search_vectorized, cpu_search_parallel

def run_small_benchmark(kind="text", n_queries=4, top_k=10):
    embs = load_embeddings(kind)
    N, D = embs.shape
    print(f"Benchmark: kind={kind} N={N} D={D} queries={n_queries}")

    # sample queries from db
    qidx = np.random.choice(N, size=n_queries, replace=False)
    query_embs = embs[qidx]

    # Vectorized (numpy.matmul)
    t0 = time.perf_counter()
    cpu_res_v, cpu_time_v = cpu_search_vectorized(query_embs, embs, top_k=top_k)
    t1 = time.perf_counter()
    vec_total = t1 - t0
    print(f"CPU vectorized (numpy.matmul): total_s={vec_total:.6f}")

    # Parallel (thread-based) - measure start->end
    t0 = time.perf_counter()
    cpu_res_p, cpu_time_p = cpu_search_parallel(query_embs, embs, top_k=top_k, num_workers=None)
    t1 = time.perf_counter()
    par_total = t1 - t0
    print(f"CPU parallel (threads): total_s={par_total:.6f}")

    # print summary
    print("SUMMARY,kind,N,D,queries,mode,total_s")
    print(f"summary,{kind},{N},{D},{n_queries},vectorized,{vec_total:.6f}")
    print(f"summary,{kind},{N},{D},{n_queries},parallel,{par_total:.6f}")

if __name__ == "__main__":
    # run quick benchmarks for text and images if available
    run_small_benchmark(kind="text", n_queries=2, top_k=5)
    run_small_benchmark(kind="images", n_queries=2, top_k=5)
