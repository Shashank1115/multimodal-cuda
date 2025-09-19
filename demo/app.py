# demo/app.py
import sys
import os
import json
import time
import traceback
import streamlit as st
import numpy as np
from PIL import Image
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from io import BytesIO

# ensure project root is on path so "src" imports work when run from streamlit
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

# local project imports
from src.encode import encode_texts, encode_images_pil, encode_texts_clip
from src.utils import load_embeddings, image_path_for_index
from src.search import search  # existing CPU search wrappers
from src.faiss_search import build_or_load, faiss_search, index_to_gpu, load_faiss_index

st.set_page_config(layout="wide", page_title="Multimodal Search — Demo + Bench")
st.title("Multimodal Search — CPU / FAISS (GPU toggle) Prototype")

# Sidebar controls
EMB_KIND = st.sidebar.selectbox("Embeddings kind", ["text", "images"])
MODE = st.sidebar.selectbox(
    "Search mode",
    ["vectorized (numpy.matmul)", "parallel (threaded)", "faiss (cpu)", "faiss (gpu)"]
)
TOP_K = st.sidebar.slider("Top k", 1, 20, 5)

if st.sidebar.button("🔄 Clear cache & reload embeddings"):
    try:
        st.cache_data.clear()
    except Exception:
        pass
    st.experimental_rerun()

# load DB embeddings (cached)
@st.cache_data(show_spinner=False)
def load_db(kind):
    return load_embeddings(kind)

try:
    db_embs = load_db(EMB_KIND)
except Exception as e:
    st.error(f"Could not load embeddings for kind='{EMB_KIND}': {e}")
    st.stop()

# show DB info in sidebar
try:
    db_np = np.asarray(db_embs)
    db_N, db_D = db_np.shape
    st.sidebar.markdown("### DB info")
    st.sidebar.write(f"N = **{db_N}**")
    st.sidebar.write(f"D = **{db_D}**")
    # if there's an images_large.npy show hint
    if EMB_KIND == "images" and os.path.exists("embeddings/images_large.npy"):
        st.sidebar.info("Large image DB available: embeddings/images_large.npy")
except Exception:
    st.sidebar.write("DB info unavailable")

# load metadata if present
METADATA = None
meta_path = os.path.join("embeddings", "metadata.json")
if os.path.exists(meta_path):
    try:
        with open(meta_path, "r", encoding="utf8") as f:
            METADATA = json.load(f)
    except Exception:
        METADATA = None

st.markdown("### Query")
qtype = st.radio("Query type", ("Text", "Image"))

# session state
if "query_emb" not in st.session_state:
    st.session_state["query_emb"] = None
if "query_text" not in st.session_state:
    st.session_state["query_text"] = ""

# UI: text or image encoding
query_emb = None
if qtype == "Text":
    qtxt = st.text_area("Enter text query", value=st.session_state.get("query_text", "A person riding a bike"))
    st.session_state["query_text"] = qtxt
    if st.button("Encode text"):
        t0 = time.perf_counter()
        try:
            txt_emb = encode_texts([qtxt])
            txt_emb = txt_emb.astype("float32")
            txt_emb = txt_emb / np.linalg.norm(txt_emb, axis=1, keepdims=True)
            query_emb = txt_emb
            st.session_state["query_emb"] = query_emb
            t1 = time.perf_counter()
            st.success(f"Text encoded in {(t1-t0):.3f}s — shape {query_emb.shape}")
        except Exception as e:
            st.error(f"Text encoding failed: {e}")
            traceback.print_exc()
else:
    uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    if uploaded is not None:
        try:
            img = Image.open(uploaded).convert("RGB")
            st.image(img, width=300)
        except Exception as e:
            st.error(f"Failed to load image: {e}")
            img = None
        if img is not None and st.button("Encode image"):
            t0 = time.perf_counter()
            try:
                img_emb = encode_images_pil([img])
                img_emb = img_emb.astype("float32")
                st.session_state["query_emb"] = img_emb
                t1 = time.perf_counter()
                st.success(f"Image encoded in {(t1-t0):.3f}s — shape {img_emb.shape}")
            except Exception as e:
                st.error(f"Image encoding failed: {e}")
                traceback.print_exc()

st.markdown("---")

# Tabs: Search / Benchmarks
tab_search, tab_bench = st.tabs(["Search", "Benchmarks"])

with tab_search:
    if st.button("Run search"):
        if st.session_state.get("query_emb") is None:
            st.error("No query embedding present. Encode a text or image query first.")
        else:
            query_emb = st.session_state["query_emb"].astype("float32")
            chosen_mode = "vectorized" if MODE.startswith("vectorized") else ("parallel" if MODE.startswith("parallel") else "faiss")
            t0_all = time.perf_counter()
            results = None
            perf = {}
            try:
                if chosen_mode == "faiss":
                    # pick DB array
                    use_large_images = (EMB_KIND == "images") and os.path.exists("embeddings/images_large.npy")
                    if use_large_images:
                        db = np.load("embeddings/images_large.npy")
                        st.info(f"Using large DB (N={db.shape[0]}, D={db.shape[1]}) for FAISS search")
                    else:
                        db = np.asarray(db_embs)

                    # If DB is images (CLIP) and query is Text/MiniLM, convert text->CLIP-text embeddings
                    qdim = int(query_emb.shape[1])
                    ddim = int(db.shape[1])
                    if EMB_KIND == "images" and qdim != ddim:
                        try:
                            q_clip = encode_texts_clip([st.session_state.get("query_text", "")])
                            q_clip = q_clip.astype("float32")
                            q_clip = q_clip / np.linalg.norm(q_clip, axis=1, keepdims=True)
                            query_emb = q_clip
                            st.session_state["query_emb"] = query_emb
                            qdim = int(query_emb.shape[1])
                            st.info("Converted query to CLIP text embedding to match image DB.")
                        except Exception as e:
                            st.error(f"Failed to produce CLIP text embedding for image DB search: {e}")
                            traceback.print_exc()
                            raise

                    # final dims check
                    qdim = int(query_emb.shape[1])
                    ddim = int(db.shape[1])
                    if qdim != ddim:
                        raise ValueError(f"Dimension mismatch: query dim={qdim} vs db dim={ddim}. Ensure Embeddings kind and encoder match.")

                    # normalize DB & query
                    db_norm = db / np.linalg.norm(db, axis=1, keepdims=True)
                    q_norm = query_emb / np.linalg.norm(query_emb, axis=1, keepdims=True)

                    # build/load FAISS index
                    nlist = max(4, int(np.sqrt(db_norm.shape[0])))
                    index = build_or_load(db_norm, index_path="embeddings/faiss_index.ivf", nlist=nlist)

                    # GPU toggle: if MODE == 'faiss (gpu)'
                    use_gpu = MODE.lower().endswith("gpu")
                    gpu_res = None
                    if use_gpu:
                        try:
                            index, gpu_res = index_to_gpu(index, gpu_id=0)
                            st.success("Moved FAISS index to GPU")
                        except Exception as e:
                            st.warning(f"Failed to move FAISS index to GPU: {e}. Falling back to CPU index.")

                    ids, scores = faiss_search(index, q_norm, top_k=TOP_K)
                    results = [(ids[0].tolist(), scores[0].tolist())]
                    perf = {
                        "method": "faiss_gpu" if (use_gpu and gpu_res is not None) else "faiss_cpu",
                        "nlist": getattr(index, "nlist", None),
                        "nprobe": getattr(index, "nprobe", None),
                        "db_N": db_norm.shape[0],
                        "db_D": db_norm.shape[1],
                    }

                else:
                    # CPU vectorized / parallel search
                    chosen = "vectorized" if chosen_mode == "vectorized" else "parallel"
                    db = np.asarray(db_embs)
                    # if dims mismatch when DB is images and query is text, convert to CLIP text emb
                    if db.shape[1] != query_emb.shape[1]:
                        if EMB_KIND == "images" and qtype == "Text":
                            try:
                                q_clip = encode_texts_clip([st.session_state.get("query_text", "")])
                                q_clip = q_clip.astype("float32")
                                q_clip = q_clip / np.linalg.norm(q_clip, axis=1, keepdims=True)
                                query_emb = q_clip
                                st.session_state["query_emb"] = query_emb
                                st.info("Converted query to CLIP text embedding to match image DB (CPU search).")
                            except Exception as e:
                                st.error(f"Failed to convert text to CLIP text embedding: {e}")
                                traceback.print_exc()
                                raise
                        else:
                            raise ValueError(f"Dimension mismatch for CPU search: db dim={db.shape[1]} vs query dim={query_emb.shape[1]}")

                    # normalize
                    db = db / np.linalg.norm(db, axis=1, keepdims=True)
                    qn = query_emb / np.linalg.norm(query_emb, axis=1, keepdims=True)
                    results, perf = search(qn, db, top_k=TOP_K, mode=chosen)

            except Exception as e:
                traceback.print_exc()
                st.error(f"Search error: {e}")
                results = None
                perf = {}

            t1_all = time.perf_counter()
            elapsed = t1_all - t0_all

            if results is None:
                st.warning("No results returned (see errors above).")
            else:
                st.subheader("⚡ Timings")
                st.json({
                    "end_to_end_s": elapsed,
                    "search_method": perf.get("method", chosen_mode),
                    "extra_info": {k: v for k, v in perf.items() if k != "method"}
                })

                st.subheader("🔎 Top results (from dataset)")
                ids, scores = results[0]
                cols = st.columns(min(5, TOP_K))
                for i, idx in enumerate(ids[:TOP_K]):
                    c = cols[i % len(cols)]

                    # metadata handling
                    meta = None
                    if METADATA:
                        if isinstance(METADATA, dict):
                            meta = METADATA.get(str(int(idx)))
                        elif isinstance(METADATA, list) and int(idx) < len(METADATA):
                            meta = METADATA[int(idx)]

                    if meta:
                        img_path = meta.get("image")
                        caption = meta.get("caption", f"id={idx}")
                    else:
                        img_path = image_path_for_index(int(idx))
                        caption = f"id={idx}"

                    if img_path and os.path.exists(img_path):
                        try:
                            c.image(img_path, use_container_width=True)
                        except Exception:
                            c.write("[image not displayable]")
                    else:
                        c.write("No image available")

                    c.caption(f"{caption} — score={scores[i]:.4f}")

with tab_bench:
    st.header("Benchmarks (run here)")
    st.write("Run end-to-end (encode + search) and backend compare directly from this page. Results and charts are saved to `results/`.")

    # Ensure results dir exists
    os.makedirs("results", exist_ok=True)

    # Helper: end-to-end bench function
    def run_end2end_bench(runs=6, q=50, topk=5, batch_size_im=8):
        results = []
        # load db & index
        db = np.load("embeddings/images.npy")
        db = db / (np.linalg.norm(db, axis=1, keepdims=True) + 1e-12)
        index = build_or_load(db, index_path="embeddings/faiss_index.ivf", nlist=None, force_rebuild=False)
        # choose q images (use available dataset images to encode)
        img_paths = sorted([str(p) for p in Path("dataset/drive_subset").glob("*") if p.suffix.lower() in (".jpg",".jpeg",".png")])
        if len(img_paths) == 0:
            st.error("No images found in dataset/drive_subset/. Run downloader or place images there.")
            return None
        import random
        rng = random.Random(1234)
        for run in range(runs):
            sel = [img_paths[i % len(img_paths)] for i in rng.sample(range(len(img_paths)), min(q, len(img_paths)))]
            imgs = [Image.open(p).convert("RGB") for p in sel]
            t0 = time.perf_counter()
            embs = encode_images_pil(imgs, batch_size=batch_size_im)
            t1 = time.perf_counter()
            ids, scores = faiss_search(index, embs, top_k=topk)
            t2 = time.perf_counter()
            results.append({"run": run, "encode_s": t1-t0, "search_s": t2-t1, "end2end_s": t2-t0, "q": len(sel)})
            st.write(f"run {run}: encode {t1-t0:.4f}s, search {t2-t1:.4f}s, end2end {t2-t0:.4f}s")
        df = pd.DataFrame(results)
        df.to_csv("results/end2end_bench.csv", index=False)

        # create and save boxplot figure
        df["encode_ms_per_q"] = df["encode_s"]*1000/df["q"]
        df["search_ms_per_q"] = df["search_s"]*1000/df["q"]
        df["end2end_ms_per_q"] = df["end2end_s"]*1000/df["q"]
        fig, ax = plt.subplots(figsize=(6,4))
        ax.boxplot([df["encode_ms_per_q"], df["search_ms_per_q"], df["end2end_ms_per_q"]],
                   labels=["encode (ms/q)", "search (ms/q)", "end2end (ms/q)"])
        ax.set_ylabel("ms per query")
        ax.set_title("End-to-end Latency per Query")
        fig.tight_layout()
        fig_path = Path("results") / "end2end_box.png"
        fig.savefig(fig_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return df, fig_path

    # Helper: backend compare function
    def run_backend_compare(topk=5, q=100, runs=5):
        db = np.load("embeddings/images.npy")
        db = db / (np.linalg.norm(db, axis=1, keepdims=True) + 1e-12)
        N = db.shape[0]
        rng = np.random.RandomState(1234)
        qs = db[rng.choice(N, size=q, replace=True)]

        def time_fn(fn, runs=5):
            times=[]
            for _ in range(runs):
                t0=time.perf_counter()
                fn()
                t1=time.perf_counter()
                times.append(t1-t0)
            times.sort()
            return {"runs": runs, "min": times[0], "p50": times[len(times)//2], "p95": times[int(len(times)*0.95)-1] if len(times)>1 else times[-1]}

        # vectorized
        def run_vec():
            _scores = qs @ db.T
            _ = np.argsort(-_scores, axis=1)[:, :topk]
        vec_stats = time_fn(run_vec, runs=runs)

        # parallel (use your wrapper)
        def run_par():
            _, _ = search(qs, db, top_k=topk, mode="parallel")
        par_stats = time_fn(run_par, runs=runs)

        # faiss
        index = build_or_load(db, index_path=None, nlist=None)
        def run_faiss():
            ids, sc = faiss_search(index, qs, top_k=topk)
        faiss_stats = time_fn(run_faiss, runs=runs)

        stats = {"vectorized": vec_stats, "parallel": par_stats, "faiss": faiss_stats, "Q": q, "N": N}
        # save human-readable file
        with open("results/compare_report.txt","w",encoding="utf8") as f:
            f.write(str(stats))
        # create bar chart figure for p50 per-query ms
        p50s = [stats["vectorized"]["p50"], stats["parallel"]["p50"], stats["faiss"]["p50"]]
        per_q_ms = [ (x*1000.0)/max(1, q) for x in p50s ]
        fig2, ax2 = plt.subplots(figsize=(6,4))
        ax2.bar(["vectorized","parallel","faiss"], per_q_ms)
        ax2.set_ylabel("ms per query (p50)")
        ax2.set_title("Backend compare (p50 per-query ms)")
        fig2.tight_layout()
        fig2_path = Path("results") / "compare_bar.png"
        fig2.savefig(fig2_path, dpi=150, bbox_inches="tight")
        plt.close(fig2)
        return stats, fig2_path

    colA, colB = st.columns(2)
    with colA:
        if st.button("Run end-to-end bench"):
            with st.spinner("Running end-to-end bench..."):
                df, fig_path = run_end2end_bench(runs=6, q=50, topk=TOP_K, batch_size_im=8)
                if df is not None:
                    st.success("End-to-end bench finished and saved to results/end2end_bench.csv")
                    st.dataframe(df)
                    st.image(str(fig_path))
                    # download CSV
                    with open("results/end2end_bench.csv","rb") as f:
                        st.download_button("Download end2end CSV", data=f.read(), file_name="end2end_bench.csv")
                    # download PNG
                    with open(str(fig_path), "rb") as f:
                        st.download_button("Download end2end chart PNG", data=f.read(), file_name="end2end_box.png")
    with colB:
        if st.button("Run backend compare"):
            with st.spinner("Running backend compare..."):
                stats, fig2_path = run_backend_compare(topk=TOP_K, q=100, runs=5)
                st.success("Backend compare finished and saved to results/compare_report.txt")
                st.json(stats)
                st.image(str(fig2_path))
                with open("results/compare_report.txt","rb") as f:
                    st.download_button("Download compare report", data=f.read(), file_name="compare_report.txt")
                with open(str(fig2_path), "rb") as f:
                    st.download_button("Download compare chart PNG", data=f.read(), file_name="compare_bar.png")

    st.markdown("---")
    st.write("Tip: for presentations, pre-run the benches locally and use the generated charts/CSVs from the `results/` folder.")

# end of file
