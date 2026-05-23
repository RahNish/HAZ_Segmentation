"""
05_evaluate.py
--------------
Evaluates trained segmentation models on the held-out test set.
Computes per-class IoU, Precision, Recall, and Dice scores.
Saves visual prediction overlays and a JSON metrics file per model.

Usage:
    python scripts/05_evaluate.py --model unet
    python scripts/05_evaluate.py --model unetplusplus
    python scripts/05_evaluate.py --model deeplabv3plus
    python scripts/05_evaluate.py --model all
"""

import os
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from PIL import Image

import torch
import torchvision.transforms.functional as TF
import segmentation_models_pytorch as smp

# ── Argument Parser ────────────────────────────────────────
parser = argparse.ArgumentParser(description="Evaluate HAZ segmentation model")
parser.add_argument(
    '--model', type=str, default='unet',
    choices=['unet', 'unetplusplus', 'deeplabv3plus', 'all'],
    help='Model to evaluate (use "all" to evaluate all three models)'
)
args = parser.parse_args()

# ── Configuration ──────────────────────────────────────────
BASE_DIR    = Path(__file__).resolve().parent.parent
DEVICE      = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
NUM_CLASSES = 4
IMG_SIZE    = (512, 512)

LABELS = {
    0: 'background',
    1: 'white_layer',
    2: 'dark_HAZ_layer',
    3: 'base_metal'
}
COLORS = {
    0: [0,   0,   0  ],
    1: [255, 255, 0  ],
    2: [255, 0,   0  ],
    3: [0,   200, 0  ],
}

MODELS_TO_RUN = (
    ['unet', 'unetplusplus', 'deeplabv3plus']
    if args.model == 'all' else [args.model]
)


# ── Model Builder ──────────────────────────────────────────
def build_model(name):
    """Build segmentation model with EfficientNet-B0 encoder."""
    kwargs = dict(
        encoder_name    = "efficientnet-b0",
        encoder_weights = None,
        in_channels     = 3,
        classes         = NUM_CLASSES,
    )
    if name == 'unet':
        return smp.Unet(**kwargs)
    elif name == 'unetplusplus':
        return smp.UnetPlusPlus(**kwargs)
    elif name == 'deeplabv3plus':
        return smp.DeepLabV3Plus(**kwargs)


# ── Metrics ────────────────────────────────────────────────
def compute_metrics(preds, masks):
    """Compute IoU, Precision, Recall and Dice for each foreground class."""
    results = {}
    preds   = preds.cpu().numpy()
    masks   = masks.cpu().numpy()

    for cls in range(1, NUM_CLASSES):
        pred_cls = (preds == cls)
        mask_cls = (masks == cls)
        tp       = (pred_cls & mask_cls).sum()
        fp       = pred_cls.sum() - tp
        fn       = mask_cls.sum() - tp
        union    = (pred_cls | mask_cls).sum()

        results[LABELS[cls]] = {
            'IoU'      : float(tp / union        if union        > 0 else 0),
            'Precision': float(tp / (tp + fp)    if (tp + fp)   > 0 else 0),
            'Recall'   : float(tp / (tp + fn)    if (tp + fn)   > 0 else 0),
            'Dice'     : float(2*tp / (2*tp+fp+fn) if (2*tp+fp+fn) > 0 else 0),
        }
    return results


def make_overlay(image, mask, alpha=0.5):
    """Blend segmentation mask colours onto the original image."""
    overlay = image.copy()
    for cls, color in COLORS.items():
        if cls == 0:
            continue
        region = mask == cls
        overlay[region] = (
            alpha * np.array(color) + (1 - alpha) * image[region]
        ).astype(np.uint8)
    return overlay


# ── Evaluation Loop ────────────────────────────────────────
all_model_results = {}

for MODEL_NAME in MODELS_TO_RUN:

    print(f"\nEvaluating: {MODEL_NAME.upper()}")
    print("-" * 40)

    BEST_MODEL  = BASE_DIR / "models" / MODEL_NAME / "best_model.pth"
    RESULTS_DIR = BASE_DIR / "results" / MODEL_NAME / "test_predictions"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if not BEST_MODEL.exists():
        print(f"No trained model found for {MODEL_NAME}, skipping.")
        continue

    # Load model
    model = build_model(MODEL_NAME)
    model.load_state_dict(
        torch.load(BEST_MODEL, map_location=DEVICE, weights_only=False)
    )
    model = model.to(DEVICE)
    model.eval()
    print(f"Model loaded successfully.")

    # Test set paths
    test_images_dir = BASE_DIR / "data" / "test" / "images"
    test_masks_dir  = BASE_DIR / "data" / "test" / "masks_png"

    image_files = sorted([
        f for f in os.listdir(test_images_dir)
        if f.lower().endswith(('.jpg', '.jpeg', '.png'))
    ])

    all_preds_flat = []
    all_gts_flat   = []

    for img_file in image_files:
        base_name = Path(img_file).stem
        img_path  = test_images_dir / img_file
        mask_path = test_masks_dir  / f"{base_name}.png"

        orig     = Image.open(img_path).convert("RGB")
        gt       = np.array(Image.open(mask_path))
        orig_arr = np.array(orig)

        # Preprocess
        tensor = orig.resize(IMG_SIZE, Image.BILINEAR)
        tensor = TF.to_tensor(tensor)
        tensor = TF.normalize(
            tensor,
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
        tensor = tensor.unsqueeze(0).to(DEVICE)

        # Predict
        with torch.no_grad():
            out  = model(tensor)
            pred = torch.argmax(out, dim=1)[0].cpu().numpy()

        # Upsample to original resolution
        h, w = orig_arr.shape[:2]
        pred = np.array(
            Image.fromarray(pred.astype(np.uint8)).resize((w, h), Image.NEAREST)
        )
        gt = np.array(
            Image.fromarray(gt).resize((w, h), Image.NEAREST)
        )

        all_preds_flat.append(pred.flatten())
        all_gts_flat.append(gt.flatten())

        # Per-image metrics
        pred_t  = torch.tensor(pred).unsqueeze(0)
        gt_t    = torch.tensor(gt).unsqueeze(0)
        metrics = compute_metrics(pred_t, gt_t)

        print(f"\nImage: {img_file}")
        print(f"{'Class':<18} {'IoU':>6} {'Precision':>10} {'Recall':>8} {'Dice':>6}")
        print("-" * 52)
        for cls_name, m in metrics.items():
            print(
                f"{cls_name:<18} {m['IoU']:>6.4f} "
                f"{m['Precision']:>10.4f} {m['Recall']:>8.4f} "
                f"{m['Dice']:>6.4f}"
            )

        # Save visual overlay
        gt_ov   = make_overlay(orig_arr, gt)
        pred_ov = make_overlay(orig_arr, pred)

        fig, axes = plt.subplots(1, 3, figsize=(21, 6))
        fig.suptitle(f"{MODEL_NAME.upper()} — {img_file}", fontsize=14)

        for ax, img, title in zip(
            axes,
            [orig_arr, gt_ov, pred_ov],
            ["Original", "Ground Truth", "Prediction"]
        ):
            ax.imshow(img)
            ax.set_title(title)
            ax.axis('off')

        patches = [
            mpatches.Patch(color=np.array(COLORS[i]) / 255, label=LABELS[i])
            for i in range(1, 4)
        ]
        fig.legend(
            handles=patches, loc='lower center',
            ncol=3, fontsize=11, bbox_to_anchor=(0.5, -0.02)
        )
        plt.tight_layout()
        plt.savefig(
            RESULTS_DIR / f"{base_name}_result.png",
            dpi=150, bbox_inches='tight'
        )
        plt.close()
        print(f"Saved: {base_name}_result.png")

    # Overall metrics across all test images
    all_preds_flat = np.concatenate(all_preds_flat)
    all_gts_flat   = np.concatenate(all_gts_flat)
    pred_t         = torch.tensor(all_preds_flat).unsqueeze(0)
    gt_t           = torch.tensor(all_gts_flat).unsqueeze(0)
    overall        = compute_metrics(pred_t, gt_t)

    print(f"\nFinal Results — {MODEL_NAME.upper()}")
    print(f"{'Class':<18} {'IoU':>6} {'Precision':>10} {'Recall':>8} {'Dice':>6}")
    print("-" * 52)
    mean_iou = []
    for cls_name, m in overall.items():
        print(
            f"{cls_name:<18} {m['IoU']:>6.4f} "
            f"{m['Precision']:>10.4f} {m['Recall']:>8.4f} "
            f"{m['Dice']:>6.4f}"
        )
        mean_iou.append(m['IoU'])
    print(f"{'Mean IoU':<18} {np.mean(mean_iou):>6.4f}")

    all_model_results[MODEL_NAME] = overall

    # Save metrics to JSON
    metrics_path = BASE_DIR / "results" / MODEL_NAME / "metrics.json"
    with open(metrics_path, 'w') as f:
        json.dump(overall, f, indent=2)
    print(f"Metrics saved to: {metrics_path}")


# ── Comparison Table ───────────────────────────────────────
if args.model == 'all' and len(all_model_results) > 1:

    print(f"\nModel Comparison")
    print(f"{'Model':<18} {'White IoU':>10} {'HAZ IoU':>8} {'Base IoU':>9} {'mIoU':>6}")
    print("-" * 55)

    for model_name, results in all_model_results.items():
        w = results['white_layer']['IoU']
        h = results['dark_HAZ_layer']['IoU']
        b = results['base_metal']['IoU']
        m = np.mean([w, h, b])
        print(f"{model_name:<18} {w:>10.4f} {h:>8.4f} {b:>9.4f} {m:>6.4f}")

    # Save comparison JSON
    comp_path = BASE_DIR / "results" / "comparison_metrics.json"
    with open(comp_path, 'w') as f:
        json.dump(all_model_results, f, indent=2)
    print(f"\nComparison metrics saved to: {comp_path}")