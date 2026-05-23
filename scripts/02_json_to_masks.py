"""
02_json_to_masks.py
-------------------
Converts LabelMe JSON annotation files to PNG segmentation masks.
Each polygon is drawn with its corresponding pixel value as defined
in LABEL_MAP. Processes train, validation, and test splits.

Output masks are saved as single-channel PNG files with pixel values:
    0 = background
    1 = white_layer
    2 = dark_HAZ_layer
    3 = base_metal
"""

import json
import os
import numpy as np
from PIL import Image, ImageDraw
from pathlib import Path

# ── Configuration ──────────────────────────────────────────
BASE_DIR  = Path(__file__).resolve().parent.parent

LABEL_MAP = {
    "_background_" : 0,
    "white_layer"  : 1,
    "dark_HAZ_layer": 2,
    "base_metal"   : 3,
}

SPLITS = ["train", "val", "test"]

# ── Functions ──────────────────────────────────────────────
def json_to_mask(json_path, output_path, img_width, img_height):
    """Convert a single LabelMe JSON file to a PNG segmentation mask."""
    with open(json_path, 'r') as f:
        data = json.load(f)

    mask = Image.fromarray(
        np.zeros((img_height, img_width), dtype=np.uint8)
    )
    draw = ImageDraw.Draw(mask)

    for shape in data['shapes']:
        label       = shape['label']
        points      = [(int(p[0]), int(p[1])) for p in shape['points']]
        pixel_value = LABEL_MAP.get(label, 0)
        draw.polygon(points, fill=pixel_value)

    mask.save(output_path)


def process_folder(images_dir, masks_dir, output_dir):
    """Process all JSON annotations in a folder and save PNG masks."""
    os.makedirs(output_dir, exist_ok=True)

    json_files = [f for f in os.listdir(masks_dir) if f.endswith('.json')]

    if not json_files:
        print(f"No JSON files found in {masks_dir}")
        return

    for json_file in json_files:
        json_path = os.path.join(masks_dir, json_file)

        # Try .jpg first then .png
        img_name = json_file.replace('.json', '.jpg')
        img_path = os.path.join(images_dir, img_name)
        if not os.path.exists(img_path):
            img_name = json_file.replace('.json', '.png')
            img_path = os.path.join(images_dir, img_name)

        img = Image.open(img_path)
        img_width, img_height = img.size

        output_name = json_file.replace('.json', '.png')
        output_path = os.path.join(output_dir, output_name)

        json_to_mask(json_path, output_path, img_width, img_height)
        print(f"Saved: {output_name}")

    print(f"{len(json_files)} masks saved to {output_dir}")


# ── Main ───────────────────────────────────────────────────
def main():
    for split in SPLITS:
        print(f"\nProcessing {split} split...")
        process_folder(
            images_dir = str(BASE_DIR / "data" / split / "images"),
            masks_dir  = str(BASE_DIR / "data" / split / "masks"),
            output_dir = str(BASE_DIR / "data" / split / "masks_png"),
        )
    print("\nAll masks generated successfully.")


if __name__ == "__main__":
    main()