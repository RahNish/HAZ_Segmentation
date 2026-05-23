"""
01_split_data.py
----------------
Splits raw micrograph images into train, validation, and test sets.

Split ratio: Train 74% (20) | Val 15% (4) | Test 11% (3)
Random seed: 42 (for reproducibility)
"""

import os
import shutil
import random
from pathlib import Path

# ── Configuration ──────────────────────────────────────────
SEED       = 42
BASE_DIR   = Path(__file__).resolve().parent.parent
SRC_DIR    = BASE_DIR / "raw_images"
DATA_DIR   = BASE_DIR / "data"

SPLITS = {
    "train": (0,  20),
    "val":   (20, 24),
    "test":  (24, None),
}

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif"}

# ── Main ───────────────────────────────────────────────────
def main():
    # Collect images
    images = sorted([
        f for f in os.listdir(SRC_DIR)
        if Path(f).suffix.lower() in VALID_EXTENSIONS
    ])
    print(f"Found {len(images)} images.")

    # Shuffle with fixed seed
    random.seed(SEED)
    random.shuffle(images)

    # Copy to split folders
    for split, (start, end) in SPLITS.items():
        dest = DATA_DIR / split / "images"
        dest.mkdir(parents=True, exist_ok=True)
        subset = images[start:end]
        for f in subset:
            shutil.copy(SRC_DIR / f, dest / f)
        print(f"{split}: {len(subset)} images copied.")

    print("Dataset split complete.")


if __name__ == "__main__":
    main()