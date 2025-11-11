# # src/realtime_demo_fullscreen_pause.py
# import cv2
# import numpy as np
# import torch
# from transformers import CLIPProcessor, CLIPModel
# import os
# import sys
# import json
# import time

# # allow relative import of your src package when running script from project root
# sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# from src.faiss_search import build_or_load, faiss_search

# # ----------------- user config -----------------
# MATCH_THRESHOLD = 0.35        # show match only if top score >= threshold (cosine / inner-product)
# MATCH_DISPLAY_SECONDS = 5.0   # how long to auto-unpause after showing matched image (seconds)
# PAUSE_ON_MATCH = True         # if True, pause live stream when a match is found until key press or timeout
# WEBCAM_ID = 0                 # camera id (0 default)
# TOP_K = 1                     # top-1 for match display
# CLIP_MODEL = "openai/clip-vit-base-patch32"
# # ------------------------------------------------

# device = "cuda" if torch.cuda.is_available() else "cpu"
# print(f"[INFO] Using device: {device}")

# # load CLIP
# print("[INFO] Loading CLIP model...")
# clip_model = CLIPModel.from_pretrained(CLIP_MODEL).to(device)
# clip_proc = CLIPProcessor.from_pretrained(CLIP_MODEL)

# # load DB embeddings
# db_path = "embeddings/images.npy"
# meta_path = "embeddings/metadata.json"

# if not os.path.exists(db_path):
#     raise SystemExit(f"DB embeddings not found at {db_path}. Run build_embeddings.py first.")

# db = np.load(db_path)
# db = db.astype("float32")
# db = db / (np.linalg.norm(db, axis=1, keepdims=True) + 1e-12)
# print(f"[INFO] Loaded DB embeddings: N={db.shape[0]} D={db.shape[1]}")

# # build/load FAISS index
# index = build_or_load(db, index_path="embeddings/faiss_index.ivf", nlist=max(4, int(np.sqrt(db.shape[0]))))

# # load metadata mapping index->caption,image
# metadata = None
# if os.path.exists(meta_path):
#     try:
#         with open(meta_path, "r", encoding="utf8") as f:
#             metadata = json.load(f)
#     except Exception:
#         metadata = None

# # webcam
# cap = cv2.VideoCapture(WEBCAM_ID)
# if not cap.isOpened():
#     raise SystemExit("Could not open webcam (id=%s)." % WEBCAM_ID)

# # create fullscreen window
# WIN_NAME = "Real-time Search Demo (press q to quit)"
# cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
# cv2.setWindowProperty(WIN_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

# # state
# last_match_info = None  # tuple (idx, score, caption, image_path)
# paused = False
# pause_until = 0.0

# try:
#     while True:
#         if not paused:
#             ret, frame = cap.read()
#             if not ret:
#                 print("[WARN] no frame from webcam, exiting.")
#                 break

#             # Resize input frame for display & CLIP
#             display_h = 720
#             h, w = frame.shape[:2]
#             scale = display_h / float(h)
#             display_w = int(w * scale)
#             frame_resized = cv2.resize(frame, (display_w, display_h), interpolation=cv2.INTER_LINEAR)

#             # CLIP input
#             rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
#             inputs = clip_proc(images=[rgb], return_tensors="pt").to(device)

#             with torch.no_grad():
#                 feats = clip_model.get_image_features(**inputs)
#                 feats = feats / feats.norm(dim=-1, keepdim=True)
#                 query = feats.cpu().numpy().astype("float32")

#             # search
#             t0 = time.perf_counter()
#             try:
#                 ids, scores = faiss_search(index, query, top_k=TOP_K)
#             except Exception as e:
#                 print("[ERROR] faiss_search failed:", e)
#                 ids, scores = np.array([[ -1 ]], dtype=np.int64), np.array([[0.0]], dtype=np.float32)
#             t1 = time.perf_counter()
#             search_latency = (t1 - t0) * 1000.0  # ms

#             top_idx = int(ids[0][0])
#             top_score = float(scores[0][0]) if scores is not None else 0.0

#             caption = None
#             img_path = None
#             if metadata:
#                 try:
#                     if isinstance(metadata, list) and top_idx < len(metadata):
#                         entry = metadata[top_idx]
#                     elif isinstance(metadata, dict):
#                         entry = metadata.get(str(top_idx), None)
#                     else:
#                         entry = None
#                     if entry:
#                         caption = entry.get("caption")
#                         img_path = entry.get("image")
#                 except Exception:
#                     caption = None
#                     img_path = None

#             now = time.time()
#             # If good match, set pause state
#             if top_idx >= 0 and top_score >= MATCH_THRESHOLD and img_path:
#                 last_match_info = (top_idx, top_score, caption, img_path)
#                 if PAUSE_ON_MATCH:
#                     paused = True
#                     pause_until = now + MATCH_DISPLAY_SECONDS
#                 else:
#                     # set a soft display but continue streaming (handled below)
#                     pause_until = now + MATCH_DISPLAY_SECONDS

#             # Draw live canvas with overlay (no match freeze)
#             placeholder_w = int(display_w * 0.4)
#             black = np.zeros((display_h, placeholder_w, 3), dtype=np.uint8)
#             canvas = np.zeros((display_h, display_w + placeholder_w, 3), dtype=np.uint8)
#             canvas[:, :display_w] = frame_resized
#             canvas[:, display_w:] = black
#             cv2.putText(canvas, f"live | search {search_latency:.1f} ms | top_score {top_score:.3f}", (10, 30),
#                         cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
#             if caption:
#                 cap_short = (caption[:200] + '...') if len(caption) > 200 else caption
#                 cv2.putText(canvas, cap_short, (10, 60),
#                             cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)

#             cv2.imshow(WIN_NAME, canvas)

#         else:
#             # paused: show matched image full-screen (or placeholder if missing)
#             now = time.time()
#             if last_match_info:
#                 m_idx, m_score, m_caption, m_img_path = last_match_info
#                 if m_img_path and os.path.exists(m_img_path):
#                     m_img = cv2.imread(m_img_path)
#                     if m_img is None:
#                         m_img = np.zeros((720, 1280, 3), dtype=np.uint8)
#                         cv2.putText(m_img, "matched image unreadable", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,255), 2)
#                 else:
#                     m_img = np.zeros((720, 1280, 3), dtype=np.uint8)
#                     cv2.putText(m_img, "matched image missing", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,255), 2)

#                 # scale matched image to screen height
#                 mh, mw = m_img.shape[:2]
#                 scale = 720 / float(mh)
#                 new_w = int(mw * scale)
#                 matched_display = cv2.resize(m_img, (new_w, 720), interpolation=cv2.INTER_AREA)

#                 # prepare canvas: center matched image on black background
#                 screen_w = 1280 + 400  # approx width including margins; adjust as needed
#                 canvas = np.zeros((720, screen_w, 3), dtype=np.uint8)
#                 start_x = (screen_w - matched_display.shape[1]) // 2
#                 canvas[:, start_x:start_x + matched_display.shape[1]] = matched_display

#                 # overlays
#                 cv2.putText(canvas, f"MATCH idx={m_idx} score={m_score:.3f}", (50, 40),
#                             cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,0), 2)
#                 if m_caption:
#                     lines = [m_caption[i:i+80] for i in range(0, len(m_caption), 80)]
#                     for i, ln in enumerate(lines[:4]):
#                         cv2.putText(canvas, ln, (50, 80 + i*30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 1)

#                 cv2.putText(canvas, "Press any key to continue or wait for timeout", (50, 700-20),
#                             cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)
#                 cv2.imshow(WIN_NAME, canvas)
#             else:
#                 # no match info — display blank and unpause
#                 paused = False

#             # wait for key or timeout
#             # waitKey returns -1 if no key; we poll in small chunks to allow timeout
#             waited = 0.0
#             interval = 0.1
#             while True:
#                 k = cv2.waitKey(int(interval*1000)) & 0xFF
#                 if k != 255 and k != 0:
#                     # any key pressed
#                     paused = False
#                     last_match_info = None
#                     break
#                 waited += interval
#                 if time.time() >= pause_until:
#                     paused = False
#                     last_match_info = None
#                     break

#         # global keys outside pause handling
#         key = cv2.waitKey(1) & 0xFF
#         if key == ord('q'):
#             break

# except KeyboardInterrupt:
#     print("[INFO] Interrupted by user.")

# finally:
#     cap.release()
#     cv2.destroyAllWindows()
#     print("[INFO] demo exited cleanly.")
# src/realtime_demo_pause_side_by_side.py
import cv2
import numpy as np
import torch
from transformers import CLIPProcessor, CLIPModel
import os, sys, json

# allow relative import of your src package when running script from project root
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.faiss_search import build_or_load, faiss_search

# ----------------- config -----------------
MATCH_THRESHOLD = 0.25
WEBCAM_ID = 0
TOP_K = 1
CLIP_MODEL = "openai/clip-vit-base-patch32"
# ------------------------------------------

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[INFO] Using device: {device}")

# load CLIP
clip_model = CLIPModel.from_pretrained(CLIP_MODEL).to(device)
clip_proc = CLIPProcessor.from_pretrained(CLIP_MODEL)

# load DB
db_path = "embeddings/images.npy"
meta_path = "embeddings/metadata.json"
if not os.path.exists(db_path):
    raise SystemExit("Embeddings not found. Run build_embeddings.py first.")
db = np.load(db_path).astype("float32")
db = db / (np.linalg.norm(db, axis=1, keepdims=True) + 1e-12)
print(f"[INFO] Loaded DB: N={db.shape[0]} D={db.shape[1]}")
index = build_or_load(db, index_path=None, nlist=max(4, int(np.sqrt(db.shape[0]))))

metadata = None
if os.path.exists(meta_path):
    with open(meta_path, "r", encoding="utf8") as f:
        metadata = json.load(f)

cap = cv2.VideoCapture(WEBCAM_ID)
if not cap.isOpened():
    raise SystemExit("Could not open webcam.")

WIN_NAME = "Realtime Search (press n to move, q to quit)"
cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)

try:
    while True:
        # read frame
        ret, frame = cap.read()
        if not ret:
            print("[WARN] No frame.")
            break

        # resize webcam
        display_h = 480
        h, w = frame.shape[:2]
        scale = display_h / float(h)
        display_w = int(w * scale)
        frame_resized = cv2.resize(frame, (display_w, display_h))

        # CLIP embedding
        rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
        inputs = clip_proc(images=[rgb], return_tensors="pt").to(device)
        with torch.no_grad():
            feats = clip_model.get_image_features(**inputs)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            query = feats.cpu().numpy().astype("float32")

        # search
        ids, scores = faiss_search(index, query, top_k=TOP_K)
        top_idx, top_score = int(ids[0][0]), float(scores[0][0])
        caption, img_path = None, None
        if metadata and 0 <= top_idx < len(metadata):
            entry = metadata[top_idx]
            caption, img_path = entry.get("caption"), entry.get("image")

        # load matched image
        if img_path and os.path.exists(img_path):
            match_img = cv2.imread(img_path)
            mh, mw = match_img.shape[:2]
            scale = display_h / float(mh)
            match_display = cv2.resize(match_img, (int(mw * scale), display_h))
        else:
            match_display = np.zeros_like(frame_resized)

        # make canvas side-by-side
        canvas = np.hstack([frame_resized, match_display])

        # overlay info
        cv2.putText(canvas, "Webcam Feed", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
        cv2.putText(canvas, f"Match (score={top_score:.3f})", 
                    (frame_resized.shape[1]+10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
        if caption:
            cv2.putText(canvas, caption[:60], 
                        (frame_resized.shape[1]+10, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)

        # show canvas
        cv2.imshow(WIN_NAME, canvas)

        # --- PAUSE UNTIL USER KEY ---
        while True:
            key = cv2.waitKey(0) & 0xFF
            if key == ord('n'):   # move to next
                break
            elif key == ord('q'): # quit
                raise KeyboardInterrupt

except KeyboardInterrupt:
    print("[INFO] Exiting demo.")
finally:
    cap.release()
    cv2.destroyAllWindows()

