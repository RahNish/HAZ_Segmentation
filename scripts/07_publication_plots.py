"""
07_publication_plots.py
-----------------------
Generates publication-quality plots for individual models and
cross-model comparisons on the test set.

Per-model outputs (results/{model_name}/publication_plots/):
    01_training_loss.png
    02_validation_miou.png
    03_combined_training_curves.png
    04_per_class_metrics_bar.png
    05_confusion_matrix.png
    06_radar_chart.png
    07_qualitative_results.png
    08_class_distribution.png
    09_metrics_table.png

Comparison outputs (results/comparison/):
    01_model_comparison_metrics.png
    02_training_curves_comparison.png
    03_comparison_table.png
    04_qualitative_comparison.png
    05_training_curves_combined.png

Usage:
    python scripts/07_publication_plots.py --model unet
    python scripts/07_publication_plots.py --model all
"""

import os
import argparse
import itertools
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import matplotlib.ticker as ticker
from pathlib import Path
from PIL import Image

import torch
import torchvision.transforms.functional as TF
import segmentation_models_pytorch as smp
from sklearn.metrics import confusion_matrix

# ── Argument Parser ────────────────────────────────────────
parser = argparse.ArgumentParser(
    description="Generate publication plots for HAZ segmentation models"
)
parser.add_argument(
    '--model', type=str, default='unet',
    choices=['unet', 'unetplusplus', 'deeplabv3plus', 'all'],
    help='Model to plot (use "all" for all three models)'
)
args = parser.parse_args()

# ── Configuration ──────────────────────────────────────────
BASE_DIR    = Path(__file__).resolve().parent.parent
DEVICE      = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
NUM_CLASSES = 4
IMG_SIZE    = (512, 512)
CLASSES     = ['background', 'white_layer', 'dark_HAZ_layer', 'base_metal']

COLORS_PLOT = {
    0: [0,   0,   0  ],
    1: [255, 255, 0  ],
    2: [255, 0,   0  ],
    3: [0,   200, 0  ],
}

DISPLAY_NAMES = {
    'unet'         : 'U-Net',
    'unetplusplus' : 'U-Net++',
    'deeplabv3plus': 'DeepLabV3+',
}

MARKERS = {
    'unet'         : 'o',
    'unetplusplus' : 's',
    'deeplabv3plus': '^',
}

MODELS_TO_RUN = (
    ['unet', 'unetplusplus', 'deeplabv3plus']
    if args.model == 'all' else [args.model]
)

plt.rcParams.update({
    'font.family'      : 'Arial',
    'font.size'        : 12,
    'axes.titlesize'   : 14,
    'axes.labelsize'   : 13,
    'xtick.labelsize'  : 11,
    'ytick.labelsize'  : 11,
    'legend.fontsize'  : 11,
    'figure.dpi'       : 150,
    'savefig.dpi'      : 300,
    'savefig.bbox'     : 'tight',
    'axes.spines.top'  : False,
    'axes.spines.right': False,
})


# ── Helper Functions ───────────────────────────────────────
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


def make_overlay(image, mask, alpha=0.5):
    """Blend segmentation mask colours onto the original image."""
    overlay = image.copy()
    for cls, color in COLORS_PLOT.items():
        if cls == 0:
            continue
        region = mask == cls
        overlay[region] = (
            alpha * np.array(color) + (1 - alpha) * image[region]
        ).astype(np.uint8)
    return overlay


def compute_all_metrics(preds, gts):
    """Compute IoU, Precision, Recall and Dice for each foreground class."""
    results = {}
    for cls in range(1, NUM_CLASSES):
        pc    = (preds == cls)
        gc    = (gts   == cls)
        tp    = (pc & gc).sum()
        fp    = pc.sum() - tp
        fn    = gc.sum() - tp
        union = (pc | gc).sum()
        results[CLASSES[cls]] = {
            'IoU'      : float(tp / union          if union          > 0 else 0),
            'Precision': float(tp / (tp + fp)      if (tp + fp)     > 0 else 0),
            'Recall'   : float(tp / (tp + fn)      if (tp + fn)     > 0 else 0),
            'Dice'     : float(2*tp / (2*tp+fp+fn) if (2*tp+fp+fn) > 0 else 0),
        }
    return results


# ── Storage ────────────────────────────────────────────────
all_results    = {}
all_ckpt_data  = {}
all_preds_dict = {}
all_gts_dict   = {}
all_orig_dict  = {}


# ══════════════════════════════════════════════════════════
# PER-MODEL PLOTS
# ══════════════════════════════════════════════════════════
for MODEL_NAME in MODELS_TO_RUN:

    print(f"\nGenerating plots: {MODEL_NAME.upper()}")
    print("-" * 40)

    BEST_MODEL  = BASE_DIR / "models" / MODEL_NAME / "best_model.pth"
    CHECKPOINT  = BASE_DIR / "models" / MODEL_NAME / "checkpoint.pth"
    OUT_DIR     = BASE_DIR / "results" / MODEL_NAME / "publication_plots"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if not BEST_MODEL.exists():
        print(f"No model found for {MODEL_NAME}, skipping.")
        continue

    # Load checkpoint data
    ckpt         = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)
    train_losses = ckpt['train_losses']
    val_ious     = ckpt['val_ious']
    epochs       = list(range(1, len(train_losses) + 1))
    all_ckpt_data[MODEL_NAME] = {
        'train_losses': train_losses,
        'val_ious'    : val_ious,
    }

    # Load model
    model = build_model(MODEL_NAME)
    model.load_state_dict(
        torch.load(BEST_MODEL, map_location=DEVICE, weights_only=False)
    )
    model = model.to(DEVICE)
    model.eval()

    # Collect predictions on test set
    test_images_dir = BASE_DIR / "data" / "test" / "images"
    test_masks_dir  = BASE_DIR / "data" / "test" / "masks_png"
    image_files     = sorted([
        f for f in os.listdir(test_images_dir)
        if f.lower().endswith(('.jpg', '.jpeg', '.png'))
    ])

    all_preds  = []
    all_gts    = []
    orig_imgs  = []
    pred_masks = []
    gt_masks   = []
    img_names  = []

    for img_file in image_files:
        base_name = Path(img_file).stem
        orig      = Image.open(test_images_dir / img_file).convert("RGB")
        gt        = np.array(Image.open(test_masks_dir / f"{base_name}.png"))
        orig_arr  = np.array(orig)

        tensor = orig.resize(IMG_SIZE, Image.BILINEAR)
        tensor = TF.to_tensor(tensor)
        tensor = TF.normalize(
            tensor,
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
        tensor = tensor.unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            out  = model(tensor)
            pred = torch.argmax(out, dim=1)[0].cpu().numpy()

        h, w = orig_arr.shape[:2]
        pred = np.array(
            Image.fromarray(pred.astype(np.uint8)).resize((w, h), Image.NEAREST)
        )
        gt = np.array(
            Image.fromarray(gt).resize((w, h), Image.NEAREST)
        )

        all_preds.append(pred.flatten())
        all_gts.append(gt.flatten())
        orig_imgs.append(orig_arr)
        pred_masks.append(pred)
        gt_masks.append(gt)
        img_names.append(img_file)

    all_preds_flat = np.concatenate(all_preds)
    all_gts_flat   = np.concatenate(all_gts)
    metrics        = compute_all_metrics(all_preds_flat, all_gts_flat)

    all_results[MODEL_NAME]    = metrics
    all_preds_dict[MODEL_NAME] = all_preds_flat
    all_gts_dict[MODEL_NAME]   = all_gts_flat
    all_orig_dict[MODEL_NAME]  = (orig_imgs, pred_masks, gt_masks, img_names)

    class_names  = list(metrics.keys())
    metric_names = ['IoU', 'Precision', 'Recall', 'Dice']
    bar_colors   = ['#2E75B6', '#70AD47', '#FFC000', '#FF4B4B']

    # Plot 1: Training Loss
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_losses, color='#2E75B6', linewidth=2.5,
            marker='o', markersize=5, label='Training Loss')
    ax.fill_between(epochs, train_losses, alpha=0.1, color='#2E75B6')
    best_e = int(np.argmin(train_losses)) + 1
    ax.axvline(x=best_e, color='red', linestyle='--', alpha=0.7,
               label=f'Best epoch ({best_e})')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title(f'Training Loss — {MODEL_NAME.upper()}')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / '01_training_loss.png')
    plt.close()

    # Plot 2: Validation mIoU
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, val_ious, color='#70AD47', linewidth=2.5,
            marker='s', markersize=5, label='Val mIoU')
    ax.fill_between(epochs, val_ious, alpha=0.1, color='#70AD47')
    best_iou_e = int(np.argmax(val_ious)) + 1
    ax.axvline(x=best_iou_e, color='red', linestyle='--', alpha=0.7,
               label=f'Best epoch ({best_iou_e}), mIoU={max(val_ious):.4f}')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Mean IoU')
    ax.set_title(f'Validation mIoU — {MODEL_NAME.upper()}')
    ax.set_ylim([0, 1])
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / '02_validation_miou.png')
    plt.close()

    # Plot 3: Combined Training Curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(epochs, train_losses, color='#2E75B6', linewidth=2.5,
             marker='o', markersize=4)
    ax1.fill_between(epochs, train_losses, alpha=0.1, color='#2E75B6')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training Loss')
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, val_ious, color='#70AD47', linewidth=2.5,
             marker='s', markersize=4)
    ax2.fill_between(epochs, val_ious, alpha=0.1, color='#70AD47')
    ax2.axhline(y=max(val_ious), color='red', linestyle='--', alpha=0.6,
                label=f'Best mIoU = {max(val_ious):.4f}')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Mean IoU')
    ax2.set_title('Validation mIoU')
    ax2.set_ylim([0, 1])
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.suptitle(
        f'Training Performance — {MODEL_NAME.upper()}',
        fontsize=14, fontweight='bold'
    )
    plt.tight_layout()
    plt.savefig(OUT_DIR / '03_combined_training_curves.png')
    plt.close()

    # Plot 4: Per-Class Bar Chart
    x     = np.arange(len(class_names))
    width = 0.2
    fig, ax = plt.subplots(figsize=(12, 6))
    for i, (metric, color) in enumerate(zip(metric_names, bar_colors)):
        vals = [metrics[cls][metric] for cls in class_names]
        bars = ax.bar(
            x + i * width, vals, width,
            label=metric, color=color, alpha=0.85, edgecolor='white'
        )
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f'{val:.3f}', ha='center', va='bottom',
                fontsize=9, fontweight='bold'
            )
    ax.set_xlabel('Class')
    ax.set_ylabel('Score')
    ax.set_title(f'Per-Class Metrics — {MODEL_NAME.upper()} — Test Set')
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(class_names, rotation=15)
    ax.set_ylim([0, 1.12])
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(OUT_DIR / '04_per_class_metrics_bar.png')
    plt.close()

    # Plot 5: Confusion Matrix
    cm      = confusion_matrix(all_gts_flat, all_preds_flat, labels=[0, 1, 2, 3])
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for ax, data, title, fmt in zip(
        axes,
        [cm, cm_norm],
        [f'Confusion Matrix — {MODEL_NAME.upper()}',
         f'Normalised — {MODEL_NAME.upper()}'],
        ['d', '.2f']
    ):
        im = ax.imshow(data, interpolation='nearest', cmap='Blues')
        plt.colorbar(im, ax=ax)
        ax.set_title(title, fontweight='bold')
        ax.set_xlabel('Predicted')
        ax.set_ylabel('True')
        ax.set_xticks([0, 1, 2, 3])
        ax.set_yticks([0, 1, 2, 3])
        ax.set_xticklabels(CLASSES, rotation=30, ha='right')
        ax.set_yticklabels(CLASSES)
        thresh = data.max() / 2
        for i, j in itertools.product(range(4), range(4)):
            val  = data[i, j]
            text = format(val, fmt) if fmt == '.2f' else f'{val:,}'
            ax.text(j, i, text, ha='center', va='center',
                    color='white' if val > thresh else 'black', fontsize=10)
    plt.tight_layout()
    plt.savefig(OUT_DIR / '05_confusion_matrix.png')
    plt.close()

    # Plot 6: Radar Chart
    metric_names_r = ['IoU', 'Precision', 'Recall', 'Dice']
    N      = len(metric_names_r)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    radar_colors = ['#2E75B6', '#FF4B4B', '#70AD47']

    for (cls_name, cls_m), color in zip(metrics.items(), radar_colors):
        values  = [cls_m[m] for m in metric_names_r]
        values += values[:1]
        ax.plot(angles, values, 'o-', linewidth=2, color=color, label=cls_name)
        ax.fill(angles, values, alpha=0.1, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metric_names_r, size=13)
    ax.set_ylim(0, 1)
    ax.set_title(
        f'Radar Chart — {MODEL_NAME.upper()}',
        fontsize=14, fontweight='bold', pad=20
    )
    ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.15))
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / '06_radar_chart.png')
    plt.close()

    # Plot 7: Qualitative Results
    orig_imgs_, pred_masks_, gt_masks_, img_names_ = all_orig_dict[MODEL_NAME]
    fig = plt.figure(figsize=(20, 6 * len(image_files)))
    gs  = gridspec.GridSpec(
        len(image_files), 3, figure=fig, hspace=0.05, wspace=0.05
    )

    for row, (orig, gt, pred, name) in enumerate(
        zip(orig_imgs_, gt_masks_, pred_masks_, img_names_)
    ):
        for col, (img, title) in enumerate(zip(
            [orig, make_overlay(orig, gt), make_overlay(orig, pred)],
            ['Original', 'Ground Truth', 'Prediction']
        )):
            ax = fig.add_subplot(gs[row, col])
            ax.imshow(img)
            ax.axis('off')
            if row == 0:
                ax.set_title(title, fontsize=14, fontweight='bold')

    patches = [
        mpatches.Patch(
            color=np.array(COLORS_PLOT[i]) / 255, label=CLASSES[i]
        )
        for i in range(1, 4)
    ]
    fig.legend(
        handles=patches, loc='lower center',
        ncol=3, fontsize=13, bbox_to_anchor=(0.5, -0.02)
    )
    fig.suptitle(
        f'Qualitative Results — {MODEL_NAME.upper()}',
        fontsize=16, fontweight='bold', y=1.01
    )
    plt.savefig(OUT_DIR / '07_qualitative_results.png', bbox_inches='tight')
    plt.close()

    # Plot 8: Class Distribution
    class_pixels = {0: 0, 1: 0, 2: 0, 3: 0}
    masks_dir    = BASE_DIR / "augmented" / "masks"

    for f in os.listdir(masks_dir):
        if f.endswith('.png'):
            mask = np.array(Image.open(masks_dir / f))
            for cls in range(4):
                class_pixels[cls] += (mask == cls).sum()

    total   = sum(class_pixels.values())
    labels_ = [
        f"{CLASSES[i]}\n({class_pixels[i]/total*100:.1f}%)"
        for i in range(4)
    ]
    sizes   = [class_pixels[i] for i in range(4)]
    colors_ = ['#2C2C2C', '#FFD700', '#CC0000', '#228B22']

    fig, ax = plt.subplots(figsize=(9, 7))
    ax.pie(
        sizes, explode=(0, 0.05, 0.05, 0),
        labels=labels_, colors=colors_,
        autopct='%1.1f%%', shadow=True, startangle=90,
        textprops={'fontsize': 11}
    )
    ax.set_title(
        'Class Distribution — Augmented Training Set',
        fontsize=14, fontweight='bold'
    )
    plt.tight_layout()
    plt.savefig(OUT_DIR / '08_class_distribution.png')
    plt.close()

    # Plot 9: Metrics Table
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.axis('off')

    col_labels = ['Class', 'IoU', 'Precision', 'Recall', 'Dice']
    rows = []
    for cls in class_names:
        m = metrics[cls]
        rows.append([
            cls,
            f"{m['IoU']:.4f}",
            f"{m['Precision']:.4f}",
            f"{m['Recall']:.4f}",
            f"{m['Dice']:.4f}",
        ])
    rows.append([
        'Mean',
        f"{np.mean([metrics[c]['IoU']       for c in class_names]):.4f}",
        f"{np.mean([metrics[c]['Precision']  for c in class_names]):.4f}",
        f"{np.mean([metrics[c]['Recall']     for c in class_names]):.4f}",
        f"{np.mean([metrics[c]['Dice']       for c in class_names]):.4f}",
    ])

    table = ax.table(
        cellText=rows, colLabels=col_labels,
        cellLoc='center', loc='center', bbox=[0, 0, 1, 1]
    )
    table.auto_set_font_size(False)
    table.set_fontsize(12)

    for j in range(len(col_labels)):
        table[0, j].set_facecolor('#1F4E79')
        table[0, j].set_text_props(color='white', fontweight='bold')

    for i in range(1, len(rows) + 1):
        color = '#F2F2F2' if i % 2 == 0 else 'white'
        if i == len(rows):
            color = '#D6E4F0'
        for j in range(len(col_labels)):
            table[i, j].set_facecolor(color)

    ax.set_title(
        f'Quantitative Results — {MODEL_NAME.upper()} — Test Set',
        fontsize=14, fontweight='bold', pad=20
    )
    plt.savefig(OUT_DIR / '09_metrics_table.png')
    plt.close()

    print(f"All plots saved to: {OUT_DIR}")


# ══════════════════════════════════════════════════════════
# COMPARISON PLOTS
# ══════════════════════════════════════════════════════════
if args.model == 'all' and len(all_results) > 1:

    COMP_DIR = BASE_DIR / "results" / "comparison"
    COMP_DIR.mkdir(parents=True, exist_ok=True)

    print("\nGenerating comparison plots...")
    print("-" * 40)

    model_names  = list(all_results.keys())
    class_names_ = ['white_layer', 'dark_HAZ_layer', 'base_metal']
    colors_model = ['#2E75B6', '#70AD47', '#FF4B4B']
    metric_list  = ['IoU', 'Precision', 'Recall', 'Dice']

    # Comparison Plot 1: All Metrics Bar Chart
    x     = np.arange(len(class_names_))
    width = 0.25

    fig, axes = plt.subplots(1, 4, figsize=(20, 6))
    for ax, metric in zip(axes, metric_list):
        for i, (mname, color) in enumerate(zip(model_names, colors_model)):
            vals = [all_results[mname][cls][metric] for cls in class_names_]
            bars = ax.bar(
                x + i * width, vals, width,
                label=DISPLAY_NAMES.get(mname, mname),
                color=color, alpha=0.85, edgecolor='white'
            )
            for bar, val in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.01,
                    f'{val:.2f}', ha='center', va='bottom', fontsize=8
                )
        ax.set_title(metric, fontweight='bold')
        ax.set_xticks(x + width)
        ax.set_xticklabels(
            [c.replace('_', '\n') for c in class_names_], fontsize=9
        )
        ax.set_ylim([0, 1.15])
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, axis='y')

    plt.suptitle(
        'Model Comparison — All Metrics — Test Set',
        fontsize=14, fontweight='bold'
    )
    plt.tight_layout()
    plt.savefig(COMP_DIR / '01_model_comparison_metrics.png', dpi=300)
    plt.close()
    print("Comparison plot 1 saved.")

    # Comparison Plot 2: Training Curves Side by Side
    fig, axes = plt.subplots(
        2, len(model_names), figsize=(7 * len(model_names), 10)
    )

    for col, (mname, color) in enumerate(zip(model_names, colors_model)):
        if mname not in all_ckpt_data:
            continue
        tl = all_ckpt_data[mname]['train_losses']
        vi = all_ckpt_data[mname]['val_ious']
        ep = list(range(1, len(tl) + 1))

        axes[0, col].plot(ep, tl, color=color, linewidth=2.5,
                          marker='o', markersize=3)
        axes[0, col].fill_between(ep, tl, alpha=0.1, color=color)
        axes[0, col].set_title(
            f'{DISPLAY_NAMES.get(mname, mname)}\nTraining Loss',
            fontweight='bold'
        )
        axes[0, col].set_xlabel('Epoch')
        axes[0, col].set_ylabel('Loss')
        axes[0, col].grid(True, alpha=0.3)

        axes[1, col].plot(ep, vi, color=color, linewidth=2.5,
                          marker='s', markersize=3)
        axes[1, col].fill_between(ep, vi, alpha=0.1, color=color)
        axes[1, col].axhline(
            y=max(vi), color='red', linestyle='--', alpha=0.6,
            label=f'Best = {max(vi):.4f}'
        )
        axes[1, col].set_title(
            f'{DISPLAY_NAMES.get(mname, mname)}\nValidation mIoU',
            fontweight='bold'
        )
        axes[1, col].set_xlabel('Epoch')
        axes[1, col].set_ylabel('mIoU')
        axes[1, col].set_ylim([0, 1])
        axes[1, col].legend()
        axes[1, col].grid(True, alpha=0.3)

    plt.suptitle(
        'Training Curves Comparison — All Models',
        fontsize=14, fontweight='bold'
    )
    plt.tight_layout()
    plt.savefig(COMP_DIR / '02_training_curves_comparison.png', dpi=300)
    plt.close()
    print("Comparison plot 2 saved.")

    # Comparison Plot 3: Summary Table
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.axis('off')

    col_labels = [
        'Model', 'white IoU', 'white Dice',
        'HAZ IoU', 'HAZ Dice', 'base IoU', 'base Dice', 'mIoU'
    ]
    rows = []
    for mname in model_names:
        if mname not in all_results:
            continue
        r    = all_results[mname]
        miou = np.mean([r[c]['IoU'] for c in class_names_])
        rows.append([
            DISPLAY_NAMES.get(mname, mname),
            f"{r['white_layer']['IoU']:.4f}",
            f"{r['white_layer']['Dice']:.4f}",
            f"{r['dark_HAZ_layer']['IoU']:.4f}",
            f"{r['dark_HAZ_layer']['Dice']:.4f}",
            f"{r['base_metal']['IoU']:.4f}",
            f"{r['base_metal']['Dice']:.4f}",
            f"{miou:.4f}",
        ])

    table = ax.table(
        cellText=rows, colLabels=col_labels,
        cellLoc='center', loc='center', bbox=[0, 0, 1, 1]
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)

    for j in range(len(col_labels)):
        table[0, j].set_facecolor('#1F4E79')
        table[0, j].set_text_props(color='white', fontweight='bold')

    best_miou = max([
        np.mean([all_results[m][c]['IoU'] for c in class_names_])
        for m in model_names if m in all_results
    ])

    for i, mname in enumerate(model_names):
        if mname not in all_results:
            continue
        miou  = np.mean([all_results[mname][c]['IoU'] for c in class_names_])
        color = '#C6EFCE' if miou == best_miou else (
            '#F2F2F2' if i % 2 == 0 else 'white'
        )
        for j in range(len(col_labels)):
            table[i + 1, j].set_facecolor(color)

    ax.set_title(
        'Model Comparison — Quantitative Results (Test Set)\n(green = best model)',
        fontsize=13, fontweight='bold', pad=20
    )
    plt.savefig(COMP_DIR / '03_comparison_table.png', dpi=300)
    plt.close()
    print("Comparison plot 3 saved.")

    # Comparison Plot 4: Qualitative Side by Side
    test_images_dir  = BASE_DIR / "data" / "test" / "images"
    image_files      = sorted([
        f for f in os.listdir(test_images_dir)
        if f.lower().endswith(('.jpg', '.jpeg', '.png'))
    ])
    available_models = [m for m in model_names if m in all_orig_dict]
    n_cols           = 1 + len(available_models)
    n_rows           = len(image_files)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 5 * n_rows))
    if n_rows == 1:
        axes = axes[np.newaxis, :]

    for row, img_file in enumerate(image_files):
        idx  = image_files.index(img_file)
        orig = all_orig_dict[available_models[0]][0][idx]

        axes[row, 0].imshow(orig)
        axes[row, 0].axis('off')
        if row == 0:
            axes[row, 0].set_title('Original', fontsize=12, fontweight='bold')

        for col, mname in enumerate(available_models):
            pred    = all_orig_dict[mname][1][idx]
            overlay = make_overlay(orig, pred)
            axes[row, col + 1].imshow(overlay)
            axes[row, col + 1].axis('off')
            if row == 0:
                axes[row, col + 1].set_title(
                    DISPLAY_NAMES.get(mname, mname),
                    fontsize=12, fontweight='bold'
                )

    patches = [
        mpatches.Patch(
            color=np.array(COLORS_PLOT[i]) / 255, label=CLASSES[i]
        )
        for i in range(1, 4)
    ]
    fig.legend(
        handles=patches, loc='lower center',
        ncol=3, fontsize=12, bbox_to_anchor=(0.5, -0.01)
    )
    fig.suptitle(
        'Qualitative Comparison — All Models — Test Set',
        fontsize=16, fontweight='bold', y=1.01
    )
    plt.tight_layout()
    plt.savefig(
        COMP_DIR / '04_qualitative_comparison.png',
        dpi=150, bbox_inches='tight'
    )
    plt.close()
    print("Comparison plot 4 saved.")

    # Comparison Plot 5: Combined Training Curves (all models in one figure)
    n_epochs = len(list(all_ckpt_data.values())[0]['train_losses'])
    epochs   = list(range(1, n_epochs + 1))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.patch.set_facecolor("#F4F8FB")

    for ax in [ax1, ax2]:
        ax.set_facecolor("white")
        ax.set_xlabel("Epoch", fontsize=13)
        ax.set_xticks(range(1, n_epochs + 1))
        ax.set_xticklabels(range(1, n_epochs + 1), fontsize=10)
        ax.set_xlim([0.5, n_epochs + 0.5])

    for mname, color in zip(model_names, colors_model):
        if mname not in all_ckpt_data:
            continue
        losses   = all_ckpt_data[mname]['train_losses']
        val_ious = all_ckpt_data[mname]['val_ious']
        label    = DISPLAY_NAMES.get(mname, mname)
        marker   = MARKERS.get(mname, 'o')

        ax1.plot(
            epochs, losses,
            color=color, marker=marker,
            linewidth=2.2, markersize=5, label=label
        )

        best_epoch = val_ious.index(max(val_ious)) + 1
        best_val   = max(val_ious)
        ax2.plot(
            epochs, val_ious,
            color=color, marker=marker,
            linewidth=2.2, markersize=5,
            label=f"{label} (best: {best_val:.4f})"
        )
        ax2.scatter(
            best_epoch, best_val,
            color=color, s=90, zorder=5,
            edgecolors="white", linewidths=1.5
        )

    ax1.set_title("Training Loss", fontsize=14, fontweight="bold", pad=10)
    ax1.set_ylabel("Loss (Dice + Weighted CE)", fontsize=13)
    ax1.set_ylim(bottom=0)
    ax1.legend(loc="upper right", framealpha=0.9)
    ax1.grid(True, alpha=0.3, linestyle='--', linewidth=0.6)

    ax2.set_title("Validation mIoU", fontsize=14, fontweight="bold", pad=10)
    ax2.set_ylabel("Mean IoU", fontsize=13)
    ax2.set_ylim([0.4, 1.0])
    ax2.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.1f"))
    ax2.legend(loc="lower right", framealpha=0.9)
    ax2.grid(True, alpha=0.3, linestyle='--', linewidth=0.6)

    plt.suptitle(
        "Training Performance — U-Net, U-Net++, DeepLabV3+ (EfficientNet-B0 encoder)",
        fontsize=13, fontweight="bold", y=1.02
    )
    plt.tight_layout()
    plt.savefig(
        COMP_DIR / "05_training_curves_combined.png",
        dpi=300, bbox_inches="tight",
        facecolor=fig.get_facecolor()
    )
    plt.close()
    print("Comparison plot 5 saved.")

    print(f"\nAll comparison plots saved to: {COMP_DIR}")

print("\nAll done.")