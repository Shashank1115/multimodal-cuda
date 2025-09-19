# src/encode.py
import numpy as np
import torch
from PIL import Image
from sentence_transformers import SentenceTransformer
from transformers import CLIPProcessor, CLIPModel

# Device selection
device = "cuda" if torch.cuda.is_available() else "cpu"

# Globals for caching models
_text_model = None
_clip_model = None
_clip_processor = None

def get_text_model(name="sentence-transformers/all-MiniLM-L6-v2"):
    global _text_model
    if _text_model is None:
        # For stability in demo keep text model on CPU by default; change if you want GPU
        _text_model = SentenceTransformer(name, device="cpu")
    return _text_model

def encode_texts_clip(texts, clip_name="openai/clip-vit-base-patch32", batch_size=16):
    device_local = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(clip_name).to(device_local)
    processor = CLIPProcessor.from_pretrained(clip_name)

    all_embs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        inputs = processor(text=batch, return_tensors="pt", padding=True).to(device_local)
        with torch.no_grad():
            feats = model.get_text_features(**inputs)            # (B,512)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            all_embs.append(feats.cpu().numpy().astype("float32"))
    embs = np.vstack(all_embs)
    return embs

def get_clip_model(name=None):
    global _clip_model, _clip_processor
    if name is None:
        name = "openai/clip-vit-base-patch32"
    if _clip_model is None:
        _clip_model = CLIPModel.from_pretrained(name).to(device)
        _clip_processor = CLIPProcessor.from_pretrained(name)
    return _clip_model, _clip_processor

def l2_normalize_np(x, eps=1e-12):
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.maximum(norms, eps)
    return x / norms

def encode_texts(texts, model_name=None, batch_size=32):
    model_name = model_name or "sentence-transformers/all-MiniLM-L6-v2"
    model = get_text_model(model_name)
    embs = model.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        show_progress_bar=False,
        normalize_embeddings=True,
    )
    return embs.astype("float32")

def encode_images_pil(image_pil_list, clip_name=None, batch_size=8):
    if clip_name is None:
        clip_name = "openai/clip-vit-base-patch32"
    model, processor = get_clip_model(clip_name)

    all_embs = []
    for i in range(0, len(image_pil_list), batch_size):
        batch = image_pil_list[i:i + batch_size]
        inputs = processor(images=batch, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            outputs = model.get_image_features(**inputs)  # (B, D)
            outputs = outputs / outputs.norm(dim=-1, keepdim=True)
            emb = outputs.cpu().numpy()
            all_embs.append(emb.astype(np.float32))

    embs = np.vstack(all_embs)
    return l2_normalize_np(embs)
