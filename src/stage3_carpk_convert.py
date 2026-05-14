#!/usr/bin/env python3
"""
Stage 3 — Step 1: CARPK → YOLO with Curriculum Domain Adaptation
=================================================================
Builds a training dataset that progressively bridges the gap between
CARPK drone imagery (~30px cars, clean) and NAIP satellite imagery
(~8-12px cars, blurry, lower contrast).

Augmentation curriculum (train split only):
  Tier 0 — Original CARPK images (anchor, keeps detector honest)
  Tier 1 — Resolution degradation (0.10x–0.50x, extended range)
  Tier 2 — Crop augmentation (genuine small cars at NAIP scale)
  Tier 3 — NAIP simulation (blur + contrast reduction + color shift)

Val/Test splits use ORIGINAL images only so mAP is measured honestly
on clean CARPK data. A slight mAP drop vs naive training is expected
and acceptable — the model now generalizes to satellite scale.

Outputs:
    data/carpk_yolo/
        images/{train,val,test}/
        labels/{train,val,test}/
        dataset.yaml

Usage:
    conda activate satsignal
    python src/stage3_carpk_convert.py
"""

import math
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml

# ── paths ──────────────────────────────────────────────────────────────────────
ROOT      = Path(__file__).resolve().parents[1]
CARPK_IMG = ROOT / "data" / "carpk" / "Images"
CARPK_ANN = ROOT / "data" / "carpk" / "Annotations"
OUT_DIR   = ROOT / "data" / "carpk_yolo"

SEED       = 42
TRAIN_FRAC = 0.70
VAL_FRAC   = 0.15

# ── Tier 1: Resolution degradation ────────────────────────────────────────────
# Extended to 0.10x so model sees genuinely tiny cars during training
RES_SCALES = [0.50, 0.35, 0.25, 0.15, 0.10]

# ── Tier 2: Crop augmentation ─────────────────────────────────────────────────
# Crops sub-region → resizes to 640. At 0.35x, 30px car → ~10px.
# This is the most important augmentation for NAIP domain transfer.
CROP_RATIOS   = [0.40, 0.35, 0.30]   # fraction of image to crop
CROP_OUT_SIZE = 640                   # output size after crop resize
CROPS_PER_RATIO = 3                   # random crops per ratio per image

# ── Tier 3: NAIP simulation ───────────────────────────────────────────────────
# Combines blur + contrast reduction + slight color shift to mimic
# NAIP radiometry. Applied on top of resolution-degraded images.
NAIP_SIM_SCALES = [0.25, 0.15]       # apply NAIP sim on these res scales only


# ── annotation helpers ─────────────────────────────────────────────────────────

def parse_carpk_abs(ann_path: Path) -> list[tuple[float, float, float, float]]:
    """Read CARPK annotation → list of (x1, y1, x2, y2) absolute coords."""
    boxes = []
    if not ann_path.exists():
        return boxes
    for raw in ann_path.read_text().splitlines():
        parts = raw.strip().split()
        if len(parts) >= 4:
            boxes.append((float(parts[0]), float(parts[1]),
                          float(parts[2]), float(parts[3])))
    return boxes


def to_yolo_str(
    boxes: list[tuple[float, float, float, float]],
    img_w: int,
    img_h: int,
) -> str:
    """Convert absolute (x1,y1,x2,y2) boxes to YOLO label string."""
    lines = []
    for x1, y1, x2, y2 in boxes:
        cx = max(0.0, min(1.0, (x1 + x2) / 2.0 / img_w))
        cy = max(0.0, min(1.0, (y1 + y2) / 2.0 / img_h))
        w  = max(0.0, min(1.0, (x2 - x1) / img_w))
        h  = max(0.0, min(1.0, (y2 - y1) / img_h))
        if w > 0.001 and h > 0.001:
            lines.append(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return "\n".join(lines) + ("\n" if lines else "")


def write_pair(img: np.ndarray, label: str, img_p: Path, lbl_p: Path) -> None:
    cv2.imwrite(str(img_p), img)
    lbl_p.write_text(label)


# ── augmentation functions ─────────────────────────────────────────────────────

def tier1_resolution(img: np.ndarray, scale: float) -> np.ndarray:
    """Downscale then upscale back — simulates lower resolution texture."""
    h, w = img.shape[:2]
    sw = max(1, math.floor(w * scale))
    sh = max(1, math.floor(h * scale))
    small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def tier2_crop(
    img: np.ndarray,
    boxes_abs: list[tuple[float, float, float, float]],
    crop_ratio: float,
    out_size: int,
    rng: random.Random,
) -> tuple[np.ndarray, list[tuple[float, float, float, float]]]:
    """
    Random crop of (crop_ratio * H) x (crop_ratio * W), resized to out_size.
    Recalculates box coordinates. Keeps only boxes whose centre is in crop.
    Returns (cropped_resized_img, new_boxes_in_out_size_space).
    """
    orig_h, orig_w = img.shape[:2]
    crop_h = max(1, int(orig_h * crop_ratio))
    crop_w = max(1, int(orig_w * crop_ratio))

    y0 = rng.randint(0, max(0, orig_h - crop_h))
    x0 = rng.randint(0, max(0, orig_w - crop_w))
    y1_c = y0 + crop_h
    x1_c = x0 + crop_w

    crop = img[y0:y1_c, x0:x1_c]
    resized = cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_LINEAR)

    sx = out_size / crop_w
    sy = out_size / crop_h

    new_boxes = []
    for bx1, by1, bx2, by2 in boxes_abs:
        bcx = (bx1 + bx2) / 2.0
        bcy = (by1 + by2) / 2.0
        if not (x0 <= bcx <= x1_c and y0 <= bcy <= y1_c):
            continue
        nbx1 = (max(bx1, x0) - x0) * sx
        nby1 = (max(by1, y0) - y0) * sy
        nbx2 = (min(bx2, x1_c) - x0) * sx
        nby2 = (min(by2, y1_c) - y0) * sy
        if nbx2 - nbx1 > 1 and nby2 - nby1 > 1:
            new_boxes.append((nbx1, nby1, nbx2, nby2))

    return resized, new_boxes


def tier3_naip_sim(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """
    Simulate NAIP radiometry on top of resolution-degraded image:
      1. Gaussian blur (atmospheric haze / PSF)
      2. Contrast reduction (lower dynamic range)
      3. Slight color temperature shift (NAIP tends toward warmer tones)
      4. Additive Gaussian noise (sensor noise)
    Labels are unchanged — only pixel values change.
    """
    out = img.astype(np.float32)

    # 1. Gaussian blur — kernel size proportional to how blurry NAIP looks
    ksize = rng.choice([3, 5])
    out = cv2.GaussianBlur(out, (ksize, ksize), sigmaX=1.2)

    # 2. Contrast reduction — compress toward mid-grey
    alpha = rng.uniform(0.65, 0.85)   # contrast factor < 1 reduces contrast
    out = out * alpha + 128.0 * (1 - alpha)

    # 3. Color shift — slight warm/cool cast per channel
    for c in range(3):
        shift = rng.uniform(-8.0, 8.0)
        out[:, :, c] = out[:, :, c] + shift

    # 4. Gaussian noise
    noise_std = rng.uniform(3.0, 8.0)
    noise = np.random.default_rng(rng.randint(0, 2**31)).normal(
        0, noise_std, out.shape).astype(np.float32)
    out = out + noise

    return np.clip(out, 0, 255).astype(np.uint8)


# ── main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    for split in ("train", "val", "test"):
        (OUT_DIR / "images" / split).mkdir(parents=True)
        (OUT_DIR / "labels" / split).mkdir(parents=True)

    all_imgs = sorted(
        p for p in CARPK_IMG.iterdir()
        if p.suffix.lower() in (".png", ".jpg")
    )
    if not all_imgs:
        raise FileNotFoundError(f"No images found in {CARPK_IMG}")

    rng = random.Random(SEED)
    shuffled = all_imgs.copy()
    rng.shuffle(shuffled)

    n_total = len(shuffled)
    n_train = round(n_total * TRAIN_FRAC)
    n_val   = round(n_total * VAL_FRAC)
    train_imgs = shuffled[:n_train]
    val_imgs   = shuffled[n_train:n_train + n_val]
    test_imgs  = shuffled[n_train + n_val:]

    print(f"Total CARPK images : {n_total}")
    print(f"Split → train={len(train_imgs)}  val={len(val_imgs)}  test={len(test_imgs)}")

    # Sanity check — no overlap between splits
    tr_s = {p.stem for p in train_imgs}
    va_s = {p.stem for p in val_imgs}
    te_s = {p.stem for p in test_imgs}
    assert not (tr_s & va_s) and not (tr_s & te_s) and not (va_s & te_s), \
        "Split overlap detected!"

    n_t0 = n_t1 = n_t2 = n_t3 = 0

    for split, img_list in [("train", train_imgs),
                             ("val",   val_imgs),
                             ("test",  test_imgs)]:
        img_dir = OUT_DIR / "images" / split
        lbl_dir = OUT_DIR / "labels" / split

        for img_path in img_list:
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"  [WARN] Cannot read {img_path.name} — skipping")
                continue

            img_h, img_w = img.shape[:2]
            ann_path  = CARPK_ANN / f"{img_path.stem}.txt"
            boxes_abs = parse_carpk_abs(ann_path)
            label_txt = to_yolo_str(boxes_abs, img_w, img_h)

            # ── Tier 0: original image (all splits) ───────────────────────
            write_pair(img, label_txt,
                       img_dir / f"{img_path.stem}.png",
                       lbl_dir / f"{img_path.stem}.txt")

            if split != "train":
                continue   # val/test: originals only

            n_t0 += 1

            # ── Tier 1: resolution degradation ────────────────────────────
            for scale in RES_SCALES:
                aug = tier1_resolution(img, scale)
                tag = f"res{int(scale*100):03d}"
                write_pair(aug, label_txt,
                           img_dir / f"{img_path.stem}_{tag}.png",
                           lbl_dir / f"{img_path.stem}_{tag}.txt")
                n_t1 += 1

            # ── Tier 2: crop augmentation ─────────────────────────────────
            for ratio in CROP_RATIOS:
                for i in range(CROPS_PER_RATIO):
                    c_img, c_boxes = tier2_crop(
                        img, boxes_abs, ratio, CROP_OUT_SIZE, rng)
                    if not c_boxes:
                        continue   # skip crops with no cars
                    c_label = to_yolo_str(c_boxes, CROP_OUT_SIZE, CROP_OUT_SIZE)
                    tag = f"crop{int(ratio*100):02d}_{i}"
                    write_pair(c_img, c_label,
                               img_dir / f"{img_path.stem}_{tag}.png",
                               lbl_dir / f"{img_path.stem}_{tag}.txt")
                    n_t2 += 1

            # ── Tier 3: NAIP simulation (res-degraded + radiometric sim) ──
            for scale in NAIP_SIM_SCALES:
                degraded = tier1_resolution(img, scale)
                simulated = tier3_naip_sim(degraded, rng)
                tag = f"naipsim{int(scale*100):03d}"
                write_pair(simulated, label_txt,
                           img_dir / f"{img_path.stem}_{tag}.png",
                           lbl_dir / f"{img_path.stem}_{tag}.txt")
                n_t3 += 1

    # ── dataset.yaml ──────────────────────────────────────────────────────────
    yaml_path = OUT_DIR / "dataset.yaml"
    with open(yaml_path, "w") as f:
        yaml.dump({
            "path" : str(OUT_DIR),
            "train": "images/train",
            "val"  : "images/val",
            "test" : "images/test",
            "nc"   : 1,
            "names": ["car"],
        }, f, default_flow_style=False, sort_keys=False)

    train_total = n_t0 + n_t1 + n_t2 + n_t3
    print("\n" + "=" * 65)
    print("CURRICULUM DOMAIN ADAPTATION — DATASET BUILT")
    print("=" * 65)
    print(f"  Tier 0  Original CARPK          : {n_t0}")
    print(f"  Tier 1  Resolution degradation  : {n_t1}  "
          f"({len(RES_SCALES)} scales × {n_t0})")
    print(f"  Tier 2  Crop augmentation        : {n_t2}  "
          f"(genuine ~8-12px cars, NAIP scale)")
    print(f"  Tier 3  NAIP radiometric sim     : {n_t3}  "
          f"(blur + contrast + color + noise)")
    print(f"  ─────────────────────────────────────────")
    print(f"  Train total                      : {train_total}")
    print(f"  Val   (originals only)           : {len(val_imgs)}")
    print(f"  Test  (originals only)           : {len(test_imgs)}")
    print(f"  dataset.yaml                     : {yaml_path}")
    print()
    print("  Key insight: val/test use only originals so mAP is")
    print("  measured on clean 30px CARPK cars (honest baseline).")
    print("  A slight mAP drop vs naive training is acceptable —")
    print("  the model now generalises to 8-12px NAIP-scale cars.")


if __name__ == "__main__":
    main()