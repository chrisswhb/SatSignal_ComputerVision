#!/usr/bin/env python3
"""
Stage 3 — Step 2: Fine-tune YOLOv8-nano on curriculum-augmented CARPK
======================================================================
Single training run on the curriculum dataset built by stage3_carpk_convert.py.

The dataset already encodes the domain curriculum (Tier 0→3), so YOLO
sees a natural progression from clean 30px cars to simulated 8-12px
NAIP-like cars within each batch. No separate training phases needed.

Hyperparameter rationale vs naive training:
  lr0   = 0.0005  (was 0.001) — larger dataset, gentler LR prevents overfitting
  epochs = 60     (was 50)    — more data needs more epochs to converge
  scale  = 0.5               — YOLO's built-in scale aug on top of our curriculum
  degrees = 5                — parking lots are photographed at varied angles
  hsv_s  = 0.4               — saturation jitter helps with NAIP color variance
  hsv_v  = 0.4               — brightness jitter for different sun angles

Expected results:
  mAP@0.5 on CARPK test set: 0.70–0.78 (slight drop from 0.80 naive)
  This drop is EXPECTED and CORRECT — the model is now multi-scale capable.
  What matters is NAIP inference quality, verified via --debug images.

Usage:
    conda activate satsignal
    python src/stage3_train.py

Outputs:
    models/yolo/carpk_finetune/weights/best.pt
    models/yolo/best.pt   ← convenience copy used by stage3_inference.py
"""

import shutil
import sys
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO

# ── paths ──────────────────────────────────────────────────────────────────────
ROOT      = Path(__file__).resolve().parents[1]
YAML_PATH = ROOT / "data" / "carpk_yolo" / "dataset.yaml"
MODEL_DIR = ROOT / "models" / "yolo"
BEST_PT   = MODEL_DIR / "best.pt"

# ── hyperparameters ────────────────────────────────────────────────────────────
EPOCHS  = 60
IMGSZ   = 640
BATCH   = 16
LR0     = 0.0005
DEVICE  = 0 if torch.cuda.is_available() else "cpu"
WORKERS = 0       # Windows: must be 0


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    if not YAML_PATH.exists():
        print(f"[ERROR] dataset.yaml not found at {YAML_PATH}")
        print("        Run stage3_carpk_convert.py first.")
        sys.exit(1)

    print("Loading YOLOv8-nano (COCO pretrained weights) …")
    model = YOLO("yolov8n.pt")

    print("\n" + "=" * 65)
    print("CURRICULUM DOMAIN ADAPTATION — TRAINING")
    print("=" * 65)
    print(f"  Base model   : YOLOv8-nano (COCO pretrained, 80 classes)")
    print(f"  Dataset      : CARPK + curriculum augmentation (1 class)")
    print(f"  Epochs       : {EPOCHS}")
    print(f"  Image size   : {IMGSZ}")
    print(f"  Batch        : {BATCH}")
    print(f"  LR           : {LR0}")
    print(f"  Device       : {'CUDA:0' if DEVICE == 0 else 'CPU (no CUDA found)'}")
    print(f"  Extra aug    : scale=0.5, degrees=5, hsv_s=0.4, hsv_v=0.4")
    print("=" * 65 + "\n")

    model.train(
        data       = str(YAML_PATH),
        epochs     = EPOCHS,
        imgsz      = IMGSZ,
        batch      = BATCH,
        device     = DEVICE,
        workers    = WORKERS,
        optimizer  = "Adam",
        lr0        = LR0,
        # geometric aug
        mosaic     = 1.0,
        flipud     = 0.5,
        fliplr     = 0.5,
        degrees    = 5.0,
        scale      = 0.5,
        # photometric aug — important for NAIP color variance
        hsv_s      = 0.4,
        hsv_v      = 0.4,
        # transfer learning
        pretrained = True,
        project    = str(MODEL_DIR),
        name       = "carpk_finetune",
        exist_ok   = True,
    )

    # Copy best weights to a fixed discoverable path
    run_best = MODEL_DIR / "carpk_finetune" / "weights" / "best.pt"
    if run_best.exists():
        shutil.copy2(run_best, BEST_PT)
        print(f"\nBest weights copied → {BEST_PT}")
    else:
        print(f"[WARN] best.pt not found at {run_best}")
        print("       Check models/yolo/carpk_finetune/weights/ manually.")
        sys.exit(1)

    # ── Evaluate on val and held-out test ─────────────────────────────────────
    best_model = YOLO(str(BEST_PT))

    print("\nEvaluating on VAL set …")
    val_m = best_model.val(
        data=str(YAML_PATH), imgsz=IMGSZ, batch=BATCH,
        device=DEVICE, workers=WORKERS, split="val", verbose=False,
    )

    print("Evaluating on TEST set (held-out) …")
    test_m = best_model.val(
        data=str(YAML_PATH), imgsz=IMGSZ, batch=BATCH,
        device=DEVICE, workers=WORKERS, split="test", verbose=False,
    )

    with open(YAML_PATH) as f:
        ds = yaml.safe_load(f)
    carpk_root = Path(ds["path"])
    n_train = len(list((carpk_root / "images" / "train").glob("*.png")))
    n_val   = len(list((carpk_root / "images" / "val").glob("*.png")))
    n_test  = len(list((carpk_root / "images" / "test").glob("*.png")))

    print("\n" + "=" * 65)
    print("TRAINING SUMMARY")
    print("=" * 65)
    print(f"  Training images (with aug) : {n_train}")
    print(f"  Val images  (originals)    : {n_val}")
    print(f"  Test images (originals)    : {n_test}")
    print(f"  Val  mAP@0.5               : {val_m.box.map50:.3f}")
    print(f"  Val  mAP@0.5:0.95          : {val_m.box.map:.3f}")
    print(f"  Test mAP@0.5               : {test_m.box.map50:.3f}  ← cite in report")
    print(f"  Test mAP@0.5:0.95          : {test_m.box.map:.3f}")
    print()
    print("  NOTE: metrics measured on original 30px CARPK cars.")
    print("  Slight drop vs naive training is expected — model now")
    print("  generalises to 8-12px NAIP-scale vehicles.")
    print(f"\n  Weights → {BEST_PT}")
    print("=" * 65)
    print("\nNext step: python src/stage3_inference.py --debug")


if __name__ == "__main__":
    main()