# Semantic Segmentation of Machining-Induced HAZ in Steel Microstructures

Deep learning framework for automated pixel-level identification of machining-induced thermal damage zones — white layer, dark heat affected zone (HAZ), and base metal — in optical micrographs of machined steel specimens.

Three encoder-decoder architectures sharing a common EfficientNet-B0 encoder pretrained on ImageNet are evaluated: **U-Net**, **U-Net++**, and **DeepLabV3+**.

---

## Results

| Model | White IoU | HAZ IoU | Base IoU | mIoU |
|---|---|---|---|---|
| **U-Net** | **0.7028** | **0.7081** | **0.9881** | **0.7996** |
| U-Net++ | 0.6290 | 0.6817 | 0.9883 | 0.7664 |
| DeepLabV3+ | 0.6169 | 0.6735 | 0.9879 | 0.7594 |

---

## Repository Structure

```
HAZ_Segmentation/
├── data/
│   ├── train/
│   │   ├── images/          # Training images (20)
│   │   ├── masks/           # LabelMe JSON annotations
│   │   └── masks_png/       # PNG segmentation masks
│   ├── val/
│   │   ├── images/          # Validation images (4)
│   │   ├── masks/           # LabelMe JSON annotations
│   │   └── masks_png/       # PNG segmentation masks
│   └── test/
│       ├── images/          # Test images (3)
│       ├── masks/           # LabelMe JSON annotations
│       └── masks_png/       # PNG segmentation masks
├── augmented/
│   ├── images/              # Augmented training images (420)
│   └── masks/               # Corresponding augmented masks
├── models/
│   ├── unet/
│   │   ├── best_model.pth   # Best checkpoint by validation mIoU
│   │   └── checkpoint.pth   # Latest checkpoint with training history
│   ├── unetplusplus/
│   └── deeplabv3plus/
├── results/
│   ├── unet/
│   ├── unetplusplus/
│   ├── deeplabv3plus/
│   └── comparison/
├── scripts/
│   ├── 01_split_data.py
│   ├── 02_json_to_masks.py
│   ├── 03_augment.py
│   ├── 04_train.py
│   ├── 05_evaluate.py
│   ├── 07_publication_plots.py
│   ├── annotate.py
│   └── run_pipeline.py
├── labels.txt
├── requirements.txt
└── README.md
```

---

## Requirements

- Python 3.9 or higher
- Apple Silicon Mac (MPS) or CUDA-enabled GPU recommended

Install dependencies:

```bash
pip install -r requirements.txt
```

For Apple Silicon:
```bash
pip install torch torchvision
pip install -r requirements.txt
```

For CUDA GPU:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

---

## Dataset

The dataset consists of 27 optical micrographs of machined steel specimens, split as follows:

| Split | Images | Purpose |
|---|---|---|
| Train | 20 (74%) | Model training |
| Val | 4 (15%) | Checkpoint selection |
| Test | 3 (11%) | Final evaluation |

**Segmentation classes:**

| Class | Pixel Value | Description |
|---|---|---|
| Background | 0 | Mounting resin |
| White layer | 1 | Re-hardened surface layer |
| Dark HAZ | 2 | Over-tempered martensite |
| Base metal | 3 | Unaffected bulk material |

---

## Usage

### Step 1 — Annotate images (if starting from scratch)

```bash
python scripts/annotate.py
```

Select the split to annotate (train/val/test). Annotations are saved as LabelMe JSON files.

### Step 2 — Convert annotations to PNG masks

```bash
python scripts/02_json_to_masks.py
```

### Step 3 — Augment training data

```bash
python scripts/03_augment.py
```

Generates 20 augmented versions per training image (20 → 420 pairs).

### Step 4 — Train a model

```bash
# Train U-Net
python scripts/04_train.py --model unet

# Train U-Net++
python scripts/04_train.py --model unetplusplus

# Train DeepLabV3+
python scripts/04_train.py --model deeplabv3plus
```

To restart training from scratch:
```bash
python scripts/04_train.py --model unet --fresh
```

### Step 5 — Evaluate on test set

```bash
# Evaluate one model
python scripts/05_evaluate.py --model unet

# Evaluate all models
python scripts/05_evaluate.py --model all
```

### Step 6 — Generate publication plots

```bash
# Plots for one model
python scripts/07_publication_plots.py --model unet

# All plots including cross-model comparison
python scripts/07_publication_plots.py --model all
```

---

## Run Full Pipeline

```bash
# Full pipeline with U-Net
python scripts/run_pipeline.py

# Full pipeline with all models
python scripts/run_pipeline.py --step all --model all

# Train only
python scripts/run_pipeline.py --step train --model unet

# Fresh training (clears checkpoints)
python scripts/run_pipeline.py --step train --model unet --fresh
```

---

## Augmentation Strategy

The following augmentation techniques were applied, constrained to physically plausible ranges for metallographic micrographs:

| Technique | Parameter | Rationale |
|---|---|---|
| Horizontal flip | p=0.5 | Layer structure is laterally symmetric |
| Vertical flip | p=0.3 | Simulates inverted cross-sections |
| Random rotation | ±15° | Preserves horizontal layer orientation |
| Shift/scale/rotate | shift=0.05, scale=0.1 | Simulates slight misalignment |
| Random crop | 1024×1024 | Increases spatial variety |
| Brightness/contrast | ±20% | Simulates illumination variation |
| Gaussian noise | var=(10,50) | Simulates sensor noise |
| Elastic deformation | alpha=50, sigma=5 | Simulates specimen artefacts |

---

## Training Configuration

| Parameter | Value |
|---|---|
| Encoder | EfficientNet-B0 (ImageNet pretrained) |
| Input size | 512 × 512 pixels |
| Batch size | 4 |
| Epochs | 20 |
| Optimiser | AdamW (lr = 1e-4) |
| Scheduler | CosineAnnealingLR |
| Loss function | Dice + Weighted Cross-Entropy |
| Class weights | BG=1.0, WL=10.0, HAZ=15.0, BM=2.0 |
| Device | MPS (Apple Silicon) / CUDA / CPU |

---

## Generated Outputs

**Per-model** (`results/{model}/publication_plots/`):

| File | Description |
|---|---|
| 01_training_loss.png | Training loss curve |
| 02_validation_miou.png | Validation mIoU curve |
| 03_combined_training_curves.png | Loss and mIoU combined |
| 04_per_class_metrics_bar.png | IoU, Precision, Recall, Dice per class |
| 05_confusion_matrix.png | Raw and normalised confusion matrix |
| 06_radar_chart.png | Multi-metric radar profile |
| 07_qualitative_results.png | Visual prediction overlays |
| 08_class_distribution.png | Pixel-level class distribution pie chart |
| 09_metrics_table.png | Quantitative results table |

**Comparison** (`results/comparison/`):

| File | Description |
|---|---|
| 01_model_comparison_metrics.png | All metrics bar chart |
| 02_training_curves_comparison.png | Side-by-side training curves |
| 03_comparison_table.png | Summary metrics table |
| 04_qualitative_comparison.png | Side-by-side prediction overlays |
| 05_training_curves_combined.png | All models in one figure |

---



## License

This project is released for research purposes. Please contact the authors before any commercial use.
