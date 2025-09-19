# src/generate_captions_blip.py
"""
Generate captions for images in dataset/drive_subset using BLIP.
Saves captions to dataset/drive_subset/captions.txt (one line per image, sorted by filename).
Usage (from project root):
    python src\generate_captions_blip.py
Notes:
 - Runs on CPU by default. If you have a CUDA-enabled machine, set device="cuda" below.
 - After running this, run src/build_embeddings.py to rebuild embeddings with the new captions.
"""

from pathlib import Path
from PIL import Image
import torch
from transformers import BlipProcessor, BlipForConditionalGeneration

DATA_DIR = Path("dataset") / "drive_subset"
OUT_FILE = DATA_DIR / "captions.txt"
MODEL_NAME = "Salesforce/blip-image-captioning-base"
DEVICE = "cpu"  # change to "cuda" if you have a GPU and CUDA-installed PyTorch

def main(device=DEVICE):
    if not DATA_DIR.exists():
        raise SystemExit(f"{DATA_DIR} not found. Put your images there (0.jpg,1.jpg,...).")

    images = sorted([p for p in DATA_DIR.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")])
    if len(images) == 0:
        raise SystemExit(f"No images found in {DATA_DIR}.")

    print(f"[INFO] Loading BLIP model '{MODEL_NAME}' on device={device} ...")
    processor = BlipProcessor.from_pretrained(MODEL_NAME)
    model = BlipForConditionalGeneration.from_pretrained(MODEL_NAME).to(device)

    captions = []
    for p in images:
        try:
            img = Image.open(p).convert("RGB")
            inputs = processor(images=img, return_tensors="pt").to(device)
            with torch.no_grad():
                out = model.generate(**inputs, max_length=40, num_beams=3)
            caption = processor.decode(out[0], skip_special_tokens=True)
        except Exception as e:
            caption = "Could not generate caption"
            print(f"[WARN] Failed for {p.name}: {e}")
        captions.append(caption)
        print(f"[OK] {p.name} → {caption}")

    # write captions (one per line)
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_FILE, "w", encoding="utf8") as f:
        for c in captions:
            f.write(c.strip() + "\n")

    print(f"[DONE] Saved {len(captions)} captions to {OUT_FILE}")

if __name__ == "__main__":
    main()
