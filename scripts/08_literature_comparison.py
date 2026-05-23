import os
import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import torchvision.transforms.functional as TF
import segmentation_models_pytorch as smp

# ─── CONFIG ───────────────────────────────────────────────
BASE       = os.path.expanduser("~/Desktop/HAZ_Segmentation")
DEVICE     = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
BEST_MODEL = f"{BASE}/models/best_model.pth"
LIT_DIR    = f"{BASE}/data/literature_images"
OUT_DIR    = f"{BASE}/results/literature_comparison"
os.makedirs(LIT_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

COLORS = {
    0: [0,   0,   0  ],  # background
    1: [255, 255, 0  ],  # white_layer — yellow
    2: [255, 0,   0  ],  # dark_HAZ_layer — red
    3: [0,   200, 0  ],  # base_metal — green
}

# ─── LOAD MODEL ───────────────────────────────────────────
print("Loading model...")
model = smp.Unet(
    encoder_name    = "efficientnet-b0",
    encoder_weights = None,
    in_channels     = 3,
    classes         = 4,
)
model.load_state_dict(torch.load(BEST_MODEL,
    map_location=DEVICE, weights_only=False))
model = model.to(DEVICE)
model.eval()
print("✅ Model loaded!")

# ─── CHECK IMAGES ─────────────────────────────────────────
images = sorted([f for f in os.listdir(LIT_DIR)
    if f.lower().endswith(('.jpg','.jpeg','.png'))])

if len(images) == 0:
    print(f"\n⚠️  No images found in: {LIT_DIR}")
    print("Please copy your literature images there and run again.")
    exit()

print(f"Found {len(images)} literature images\n")

# ─── PROCESS EACH IMAGE ───────────────────────────────────
for img_file in images:
    img_path   = os.path.join(LIT_DIR, img_file)
    orig_image = Image.open(img_path).convert("RGB")
    orig_arr   = np.array(orig_image)

    # Preprocess for model
    tensor = orig_image.resize((512, 512), Image.BILINEAR)
    tensor = TF.to_tensor(tensor)
    tensor = TF.normalize(tensor,
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225])
    tensor = tensor.unsqueeze(0).to(DEVICE)

    # Predict
    with torch.no_grad():
        out  = model(tensor)
        pred = torch.argmax(out, dim=1)[0].cpu().numpy()

    # Resize prediction back to original size
    h, w = orig_arr.shape[:2]
    pred = np.array(Image.fromarray(
        pred.astype(np.uint8)).resize((w, h), Image.NEAREST))

    # Build overlay
    overlay = orig_arr.copy()
    for cls, color in COLORS.items():
        if cls == 0:
            continue
        region = pred == cls
        overlay[region] = (
            0.5 * np.array(color) +
            0.5 * orig_arr[region]
        ).astype(np.uint8)

    # ── Plot ──
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(
        f"Cross-Material Generalisation: {img_file}\n"
        f"(Model trained on AISI 52100 — No retraining)",
        fontsize=13, fontweight='bold'
    )

    axes[0].imshow(orig_arr)
    axes[0].set_title("Literature Image (Source: [Add Citation])",
                      fontsize=12)
    axes[0].axis('off')

    axes[1].imshow(overlay)
    axes[1].set_title("Model Prediction (Qualitative — No Ground Truth)",
                      fontsize=12)
    axes[1].axis('off')

    # Legend
    patches = [
        mpatches.Patch(color=np.array(COLORS[1])/255, label='white_layer'),
        mpatches.Patch(color=np.array(COLORS[2])/255, label='dark_HAZ_layer'),
        mpatches.Patch(color=np.array(COLORS[3])/255, label='base_metal'),
    ]
    fig.legend(handles=patches, loc='lower center',
               ncol=3, fontsize=11, bbox_to_anchor=(0.5, -0.02),
               frameon=True, edgecolor='gray')

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR,
        f"{os.path.splitext(img_file)[0]}_comparison.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✅ Saved: {out_path}")

print(f"\n🎉 Done! All results saved to:")
print(f"   {OUT_DIR}")
os.system(f"open {OUT_DIR}")
