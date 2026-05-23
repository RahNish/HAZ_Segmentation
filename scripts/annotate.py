"""
annotate.py
-----------
Interactive launcher for LabelMe annotation tool.
Allows selection of train, validation, or test split for annotation.

Labels are loaded from labels.txt in the project root.
Annotations are saved as JSON files in the corresponding masks folder.

Usage:
    python scripts/annotate.py
"""

import os
import sys
import subprocess
from pathlib import Path

# ── Configuration ──────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
LABELS   = BASE_DIR / "labels.txt"

SETS = {
    "1": {
        "name"  : "Training Set (20 images)",
        "images": BASE_DIR / "data" / "train" / "images",
        "masks" : BASE_DIR / "data" / "train" / "masks",
    },
    "2": {
        "name"  : "Validation Set (4 images)",
        "images": BASE_DIR / "data" / "val" / "images",
        "masks" : BASE_DIR / "data" / "val" / "masks",
    },
    "3": {
        "name"  : "Test Set (3 images)",
        "images": BASE_DIR / "data" / "test" / "images",
        "masks" : BASE_DIR / "data" / "test" / "masks",
    },
}


# ── Launcher ───────────────────────────────────────────────
def main():
    print("\nHAZ Segmentation — LabelMe Annotation Launcher")
    print("-" * 48)
    print("\nSelect the split to annotate:\n")
    print("  1 - Training Set   (20 images)")
    print("  2 - Validation Set  (4 images)")
    print("  3 - Test Set        (3 images)")
    print("  q - Quit\n")

    choice = input("Enter choice (1/2/3/q): ").strip().lower()

    if choice == "q":
        print("Exiting.")
        sys.exit(0)

    if choice not in SETS:
        print("Invalid choice. Please enter 1, 2, 3 or q.")
        sys.exit(1)

    selected = SETS[choice]
    print(f"\nOpening LabelMe for: {selected['name']}")
    print(f"Images : {selected['images']}")
    print(f"Masks  : {selected['masks']}")
    print("\nShortcuts: P = polygon | D = next | A = previous | Ctrl+scroll = zoom\n")

    cmd = [
        "labelme",
        str(selected["images"]),
        "--labels", str(LABELS),
        "--nodata",
        "--autosave",
        "--output", str(selected["masks"]),
    ]
    subprocess.run(cmd)


if __name__ == "__main__":
    main()