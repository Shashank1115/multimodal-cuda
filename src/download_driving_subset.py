# src/download_driving_subset.py
import os
import random
import shutil
import sys
from pathlib import Path
from urllib.parse import urlparse
import requests
from tqdm import tqdm
import zipfile

OUT_DIR = Path("dataset") / "drive_subset"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Primary and fallback URLs
BDD_URL = "http://dl.yf.io/bdd-data/bdd100k/images/100k/train.zip"   # sometimes unstable
COCO_VAL_URL = "http://images.cocodataset.org/zips/val2017.zip"      # fallback (~780MB)
TARGET_COUNT = 200   # how many images to extract
TMP_DIR = Path("tmp_downloads")
TMP_DIR.mkdir(parents=True, exist_ok=True)

def download_with_progress(url: str, out_path: Path, chunk_size=8192):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # support resume
    mode = "ab" if out_path.exists() else "wb"
    resume_header = {}
    if out_path.exists():
        resume_header = {"Range": f"bytes={out_path.stat().st_size}-"}
    with requests.get(url, stream=True, headers=resume_header) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0))
        # if resuming, adjust total
        if mode == "ab":
            existing = out_path.stat().st_size
            total = total + existing
        with open(out_path, mode) as f, tqdm(unit="B", unit_scale=True, unit_divisor=1024,
                                                 desc=f"Downloading {out_path.name}", total=total) as bar:
            for chunk in r.iter_content(chunk_size=chunk_size):
                if not chunk:
                    break
                f.write(chunk)
                bar.update(len(chunk))
    return out_path

def try_bdd_then_coco(target_count=TARGET_COUNT):
    # Try BDD first
    zip_path = TMP_DIR / "bdd_train.zip"
    try:
        print("[INFO] Attempting to download BDD100K train.zip (may be large)...")
        download_with_progress(BDD_URL, zip_path)
        print("[INFO] Extracting random subset from BDD...")
        extract_random_from_zip(zip_path, target_count)
        return
    except Exception as e:
        print(f"[WARN] BDD download/extract failed: {e}")

    # Fallback to COCO val2017
    zip_path = TMP_DIR / "coco_val2017.zip"
    try:
        print("[INFO] Falling back to COCO val2017 (will download ~780MB if not present)...")
        download_with_progress(COCO_VAL_URL, zip_path)
        print("[INFO] Extracting random subset from COCO...")
        extract_random_from_zip(zip_path, target_count)
        return
    except Exception as e:
        print(f"[ERROR] COCO fallback failed: {e}")
        raise RuntimeError("Both BDD and COCO downloads failed. Please check network or manually place images into dataset/drive_subset/")

def extract_random_from_zip(zip_path: Path, target_count: int):
    with zipfile.ZipFile(zip_path, 'r') as z:
        # list of image file names in the archive
        all_files = [n for n in z.namelist() if n.lower().endswith((".jpg", ".jpeg", ".png"))]
        if not all_files:
            raise RuntimeError(f"No image files found inside {zip_path}")
        # If tar/zip contains subfolders, pick random files from whole list
        sample = random.sample(all_files, min(target_count, len(all_files)))
        print(f"[INFO] Extracting {len(sample)} images to {OUT_DIR} ...")
        # extract and rename to 0.jpg..N-1.jpg
        for i, member in enumerate(tqdm(sample, desc="Extracting")):
            # some zip entries include folder path; extract to temporary then rename
            try:
                extracted_path = z.extract(member, TMP_DIR)
                ext = Path(member).suffix or ".jpg"
                dst = OUT_DIR / f"{i}{ext}"
                shutil.move(extracted_path, dst)
            except Exception as ex:
                print(f"[WARN] Failed to extract {member}: {ex}")
        print(f"[DONE] Extracted {len(list(OUT_DIR.iterdir()))} files into {OUT_DIR}")

if __name__ == "__main__":
    # allow overriding target count from CLI
    if len(sys.argv) > 1:
        try:
            TARGET_COUNT = int(sys.argv[1])
        except:
            pass
    try:
        try_bdd_then_coco(TARGET_COUNT)
        print("[SUCCESS] dataset ready in dataset/drive_subset/. Run generate_captions_blip.py next.")
    except Exception as e:
        print(f"[FATAL] Could not prepare dataset: {e}")
        print("Options: (1) check network, (2) manually download a small dataset into dataset/drive_subset/")
    