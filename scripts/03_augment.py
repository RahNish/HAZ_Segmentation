"""
03_augment.py
-------------
Applies data augmentation to training images and their corresponding
segmentation masks. Each training image is augmented 20 times using
a combination of geometric and photometric transformations.

Output:
    augmented/images/  - augmented image files
    augmented/masks/   - corresponding augmented mask files

Augmentation parameters are constrained to physically plausible ranges
for metallographic micrographs:
    - Rotation limited to 15 degrees to preserve layer orientation
    - Brightness/contrast bounded to 20% to simulate illumination variation
    - Elastic deformation kept mild to simulate specimen preparation artefacts
"""

import os
import cv2
import numpy as np
import albumentations as A
from PIL import Image
from pathlib import Path

# ── Configuration ──────────────────────────────────────────
BASE_DIR      = Path(__file__).resolve().parent.parent
TRAIN_IMAGES  = BASE_DIR / "data" / "train" / "images"
TRAIN_MASKS   = BASE_DIR / "data" / "train" / "masks_png"
AUG_IMAGES    = BASE_DIR / "augmented" / "images"
AUG_MASKS     = BASE_DIR / "augmented" / "masks"
AUG_PER_IMAGE = 20
VALID_EXT     = {'.jpg', '.jpeg', '.png'}

# ── Augmentation Pipeline ──────────────────────────────────
transform = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.3),
    A.RandomRotate90(p=0.5),
    A.ShiftScaleRotate(
        shift_limit=0.05,
        scale_limit=0.1,
        rotate_limit=15,
        p=0.5
    ),
    A.RandomCrop(height=1024, width=1024, p=0.5),
    A.RandomBrightnessContrast(
        brightness_limit=0.2,
        contrast_limit=0.2,
        p=0.5
    ),
    A.GaussNoise(var_limit=(10, 50), p=0.3),
    A.ElasticTransform(alpha=50, sigma=5, p=0.3),
])

# ── Main ───────────────────────────────────────────────────
def main():
    AUG_IMAGES.mkdir(parents=True, exist_ok=True)
    AUG_MASKS.mkdir(parents=True, exist_ok=True)

    images = sorted([
        f for f in os.listdir(TRAIN_IMAGES)
        if Path(f).suffix.lower() in VALID_EXT
    ])

    print(f"Found {len(images)} training images.")
    print(f"Generating {AUG_PER_IMAGE} augmentations per image.")
    print(f"Total augmented samples: {len(images) * AUG_PER_IMAGE}\n")

    total = 0

    for img_file in images:
        img_name  = Path(img_file).stem
        img_path  = TRAIN_IMAGES / img_file
        mask_path = TRAIN_MASKS  / f"{img_name}.png"

        if not mask_path.exists():
            print(f"Mask not found for {img_file}, skipping.")
            continue

        # Load image and mask
        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask  = np.array(Image.open(mask_path))

        # Save original
        cv2.imwrite(
            str(AUG_IMAGES / f"{img_name}_orig.png"),
            cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        )
        Image.fromarray(mask).save(AUG_MASKS / f"{img_name}_orig.png")

        # Generate augmentations
        for i in range(AUG_PER_IMAGE):
            augmented = transform(image=image, mask=mask)
            aug_img   = augmented['image']
            aug_mask  = augmented['mask']
            out_name  = f"{img_name}_aug{i:02d}.png"

            cv2.imwrite(
                str(AUG_IMAGES / out_name),
                cv2.cvtColor(aug_img, cv2.COLOR_RGB2BGR)
            )
            Image.fromarray(aug_mask).save(AUG_MASKS / out_name)
            total += 1

        print(f"Augmented: {img_file}")

    print(f"\nAugmentation complete.")
    print(f"Augmented samples generated : {total}")
    print(f"Total samples with originals: {total + len(images)}")


if __name__ == "__main__":
    main()