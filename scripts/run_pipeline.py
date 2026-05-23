"""
run_pipeline.py
---------------
Master pipeline runner for HAZ segmentation.
Executes the full training and evaluation pipeline or individual steps.

Steps:
    masks     - Convert LabelMe JSON annotations to PNG masks
    augment   - Apply data augmentation to training images
    train     - Train segmentation model(s)
    evaluate  - Evaluate model(s) on test set
    plots     - Generate publication plots
    all       - Run all steps in sequence (default)

Usage:
    python scripts/run_pipeline.py
    python scripts/run_pipeline.py --step train --model unet
    python scripts/run_pipeline.py --step all --model all
    python scripts/run_pipeline.py --step train --model unet --fresh
"""

import os
import sys
import argparse
import subprocess
from pathlib import Path

# ── Configuration ──────────────────────────────────────────
BASE_DIR    = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = BASE_DIR / "scripts"
PYTHON      = sys.executable

# ── Argument Parser ────────────────────────────────────────
parser = argparse.ArgumentParser(
    description="HAZ segmentation pipeline runner"
)
parser.add_argument(
    '--step', default='all',
    choices=['all', 'masks', 'augment', 'train', 'evaluate', 'plots'],
    help='Pipeline step to run (default: all)'
)
parser.add_argument(
    '--model', default='unet',
    choices=['unet', 'unetplusplus', 'deeplabv3plus', 'all'],
    help='Model architecture to use (default: unet)'
)
parser.add_argument(
    '--fresh', action='store_true',
    help='Delete existing checkpoints before training'
)
args = parser.parse_args()


# ── Helper Function ────────────────────────────────────────
def run(script, description, extra_args=None):
    """Run a pipeline script as a subprocess."""
    if extra_args is None:
        extra_args = []
    print(f"\nRunning: {description}")
    print("-" * 40)
    result = subprocess.run(
        [PYTHON, str(SCRIPTS_DIR / script)] + extra_args
    )
    if result.returncode != 0:
        print(f"Failed: {description}")
        sys.exit(1)
    print(f"Completed: {description}")


# ── Fresh Training — Clear Checkpoints ────────────────────
if args.fresh:
    models = (
        ['unet', 'unetplusplus', 'deeplabv3plus']
        if args.model == 'all' else [args.model]
    )
    for m in models:
        for fname in [f'models/{m}/checkpoint.pth',
                      f'models/{m}/best_model.pth']:
            path = BASE_DIR / fname
            if path.exists():
                path.unlink()
                print(f"Deleted: {path}")
    print("Checkpoints cleared.\n")


# ── Pipeline Steps ─────────────────────────────────────────
if args.step in ('all', 'masks'):
    run("02_json_to_masks.py", "JSON to PNG masks")

if args.step in ('all', 'augment'):
    run("03_augment.py", "Data augmentation")

if args.step in ('all', 'train'):
    models = (
        ['unet', 'unetplusplus', 'deeplabv3plus']
        if args.model == 'all' else [args.model]
    )
    for m in models:
        run("04_train.py", f"Training — {m.upper()}", ['--model', m])

if args.step in ('all', 'evaluate'):
    run(
        "05_evaluate.py",
        f"Evaluation — {args.model}",
        ['--model', args.model]
    )

if args.step in ('all', 'plots'):
    run(
        "07_publication_plots.py",
        f"Publication plots — {args.model}",
        ['--model', args.model]
    )

print("\nPipeline complete.")