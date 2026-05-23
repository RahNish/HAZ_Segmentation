"""
04_train.py
-----------
Trains a semantic segmentation model for HAZ zone detection in steel
micrographs. Supports three encoder-decoder architectures sharing a
common EfficientNet-B0 encoder pretrained on ImageNet.

Usage:
    python scripts/04_train.py --model unet
    python scripts/04_train.py --model unetplusplus
    python scripts/04_train.py --model deeplabv3plus

Outputs:
    models/{model_name}/checkpoint.pth   - latest checkpoint
    models/{model_name}/best_model.pth   - best validation mIoU
    results/{model_name}/training_curves.png
"""

import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import torchvision.transforms.functional as TF
import segmentation_models_pytorch as smp
from tqdm import tqdm

# ── Argument Parser ────────────────────────────────────────
parser = argparse.ArgumentParser(description="Train HAZ segmentation model")
parser.add_argument(
    '--model', type=str, default='unet',
    choices=['unet', 'unetplusplus', 'deeplabv3plus'],
    help='Segmentation architecture to train'
)
args = parser.parse_args()
MODEL_NAME = args.model

# ── Configuration ──────────────────────────────────────────
BASE_DIR    = Path(__file__).resolve().parent.parent
DEVICE      = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
NUM_CLASSES = 4
IMG_SIZE    = (512, 512)
BATCH_SIZE  = 4
EPOCHS      = 20
LR          = 1e-4
PATIENCE    = 10

MODEL_DIR   = BASE_DIR / "models"   / MODEL_NAME
RESULTS_DIR = BASE_DIR / "results"  / MODEL_NAME
CHECKPOINT  = MODEL_DIR / "checkpoint.pth"
BEST_MODEL  = MODEL_DIR / "best_model.pth"

MODEL_DIR.mkdir(parents=True,   exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

print(f"Model     : {MODEL_NAME.upper()}")
print(f"Device    : {DEVICE}")
print(f"Epochs    : {EPOCHS}\n")

# ── Dataset ────────────────────────────────────────────────
class HAZDataset(Dataset):
    """
    Dataset class for HAZ segmentation.
    Loads image-mask pairs, resizes to IMG_SIZE, and applies
    ImageNet normalisation to images.
    """
    def __init__(self, images_dir, masks_dir, img_size=IMG_SIZE):
        self.images_dir = images_dir
        self.masks_dir  = masks_dir
        self.img_size   = img_size
        self.images     = sorted([
            f for f in os.listdir(images_dir)
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name  = self.images[idx]
        base_name = Path(img_name).stem
        img_path  = os.path.join(self.images_dir, img_name)
        mask_path = os.path.join(self.masks_dir, f"{base_name}.png")

        image = Image.open(img_path).convert("RGB")
        mask  = Image.open(mask_path)

        image = image.resize(self.img_size, Image.BILINEAR)
        mask  = mask.resize(self.img_size,  Image.NEAREST)

        image = TF.to_tensor(image)
        image = TF.normalize(
            image,
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
        mask = torch.tensor(np.array(mask), dtype=torch.long)

        return image, mask


# ── Dataloaders ────────────────────────────────────────────
train_dataset = HAZDataset(
    images_dir = str(BASE_DIR / "augmented" / "images"),
    masks_dir  = str(BASE_DIR / "augmented" / "masks"),
)
val_dataset = HAZDataset(
    images_dir = str(BASE_DIR / "data" / "val" / "images"),
    masks_dir  = str(BASE_DIR / "data" / "val" / "masks_png"),
)

train_loader = DataLoader(
    train_dataset, batch_size=BATCH_SIZE,
    shuffle=True,  num_workers=0
)
val_loader = DataLoader(
    val_dataset, batch_size=1,
    shuffle=False, num_workers=0
)

print(f"Train samples : {len(train_dataset)}")
print(f"Val samples   : {len(val_dataset)}\n")


# ── Model ──────────────────────────────────────────────────
def build_model(name):
    """Build segmentation model with EfficientNet-B0 encoder."""
    kwargs = dict(
        encoder_name    = "efficientnet-b0",
        encoder_weights = "imagenet",
        in_channels     = 3,
        classes         = NUM_CLASSES,
    )
    if name == 'unet':
        return smp.Unet(**kwargs)
    elif name == 'unetplusplus':
        return smp.UnetPlusPlus(**kwargs)
    elif name == 'deeplabv3plus':
        return smp.DeepLabV3Plus(**kwargs)


model = build_model(MODEL_NAME).to(DEVICE)


# ── Loss and Optimiser ─────────────────────────────────────
class_weights     = torch.tensor([1.0, 10.0, 15.0, 2.0]).to(DEVICE)
criterion         = smp.losses.DiceLoss(mode='multiclass')
ce_loss           = nn.CrossEntropyLoss(weight=class_weights)
optimizer         = AdamW(model.parameters(), lr=LR)
scheduler         = CosineAnnealingLR(optimizer, T_max=EPOCHS)
plateau_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='max', factor=0.5, patience=PATIENCE
)


# ── Resume from Checkpoint ─────────────────────────────────
start_epoch  = 0
best_val_iou = 0.0
train_losses = []
val_ious     = []

if CHECKPOINT.exists():
    print(f"Resuming from checkpoint...")
    ckpt = torch.load(CHECKPOINT, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt['model_state'])
    optimizer.load_state_dict(ckpt['optimizer_state'])
    scheduler.load_state_dict(ckpt['scheduler_state'])
    start_epoch  = ckpt['epoch'] + 1
    best_val_iou = ckpt['best_val_iou']
    train_losses = ckpt['train_losses']
    val_ious     = ckpt['val_ious']
    print(f"Resumed from epoch {start_epoch} | Best mIoU: {best_val_iou:.4f}\n")
else:
    print(f"Starting fresh training...\n")


# ── Metrics ────────────────────────────────────────────────
def compute_iou(preds, masks, num_classes=NUM_CLASSES):
    """Compute mean IoU across foreground classes."""
    ious  = []
    preds = preds.cpu().numpy()
    masks = masks.cpu().numpy()
    for cls in range(1, num_classes):
        pred_cls     = (preds == cls)
        mask_cls     = (masks == cls)
        intersection = (pred_cls & mask_cls).sum()
        union        = (pred_cls | mask_cls).sum()
        ious.append(intersection / union if union > 0 else float('nan'))
    return np.nanmean(ious)


def compute_per_class_iou(preds, masks, num_classes=NUM_CLASSES):
    """Compute IoU for each foreground class individually."""
    labels = {1: 'white_layer', 2: 'dark_HAZ_layer', 3: 'base_metal'}
    ious   = {}
    preds  = preds.cpu().numpy()
    masks  = masks.cpu().numpy()
    for cls in range(1, num_classes):
        pred_cls     = (preds == cls)
        mask_cls     = (masks == cls)
        intersection = (pred_cls & mask_cls).sum()
        union        = (pred_cls | mask_cls).sum()
        ious[labels[cls]] = intersection / union if union > 0 else float('nan')
    return ious


# ── Training Loop ──────────────────────────────────────────
for epoch in range(start_epoch, EPOCHS):

    # Train
    model.train()
    epoch_loss = 0

    for images, masks in tqdm(
        train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [{MODEL_NAME}]"
    ):
        images = images.to(DEVICE)
        masks  = masks.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss    = criterion(outputs, masks) + ce_loss(outputs, masks)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()

    avg_loss = epoch_loss / len(train_loader)
    train_losses.append(avg_loss)
    scheduler.step()

    # Validate
    model.eval()
    val_iou      = 0
    all_per_class = {
        'white_layer': [], 'dark_HAZ_layer': [], 'base_metal': []
    }

    with torch.no_grad():
        for images, masks in val_loader:
            images  = images.to(DEVICE)
            masks   = masks.to(DEVICE)
            outputs = model(images)
            preds   = torch.argmax(outputs, dim=1)
            val_iou += compute_iou(preds, masks)
            per_class = compute_per_class_iou(preds, masks)
            for k, v in per_class.items():
                all_per_class[k].append(v)

    avg_val_iou = val_iou / len(val_loader)
    val_ious.append(avg_val_iou)
    plateau_scheduler.step(avg_val_iou)

    print(f"\nEpoch {epoch+1:3d}/{EPOCHS} [{MODEL_NAME}]")
    print(f"  Loss          : {avg_loss:.4f}")
    print(f"  Val mIoU      : {avg_val_iou:.4f}")
    print(f"  white_layer   : {np.nanmean(all_per_class['white_layer']):.4f}")
    print(f"  dark_HAZ_layer: {np.nanmean(all_per_class['dark_HAZ_layer']):.4f}")
    print(f"  base_metal    : {np.nanmean(all_per_class['base_metal']):.4f}")

    # Save checkpoint
    torch.save({
        'epoch'          : epoch,
        'model_state'    : model.state_dict(),
        'optimizer_state': optimizer.state_dict(),
        'scheduler_state': scheduler.state_dict(),
        'best_val_iou'   : best_val_iou,
        'train_losses'   : train_losses,
        'val_ious'       : val_ious,
        'model_name'     : MODEL_NAME,
    }, CHECKPOINT)

    # Save best model
    if avg_val_iou > best_val_iou:
        best_val_iou = avg_val_iou
        torch.save(model.state_dict(), BEST_MODEL)
        print(f"  Best model saved. mIoU: {best_val_iou:.4f}")


# ── Plot Training Curves ───────────────────────────────────
epochs_list = list(range(1, len(train_losses) + 1))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.plot(epochs_list, train_losses, color='#2E75B6',
         linewidth=2.5, marker='o', markersize=4)
ax1.fill_between(epochs_list, train_losses, alpha=0.1, color='#2E75B6')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss')
ax1.set_title(f'Training Loss — {MODEL_NAME}')
ax1.grid(True, alpha=0.3)

ax2.plot(epochs_list, val_ious, color='#70AD47',
         linewidth=2.5, marker='s', markersize=4)
ax2.fill_between(epochs_list, val_ious, alpha=0.1, color='#70AD47')
ax2.axhline(
    y=max(val_ious), color='red', linestyle='--',
    alpha=0.6, label=f'Best mIoU = {max(val_ious):.4f}'
)
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Mean IoU')
ax2.set_title(f'Validation mIoU — {MODEL_NAME}')
ax2.set_ylim([0, 1])
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.suptitle(
    f'Training Performance — {MODEL_NAME.upper()} on HAZ Segmentation',
    fontsize=14, fontweight='bold'
)
plt.tight_layout()
plt.savefig(
    RESULTS_DIR / "training_curves.png",
    dpi=150, bbox_inches='tight'
)
plt.close()

print(f"\nTraining curves saved.")
print(f"Best validation mIoU : {best_val_iou:.4f}")
print(f"Best model saved to  : {BEST_MODEL}")