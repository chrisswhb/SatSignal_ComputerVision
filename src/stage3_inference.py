#!/usr/bin/env python3
"""
Stage 3 — Step 3: Masked tiled vehicle detection inference
==========================================================
Runs the curriculum-trained YOLOv8 detector on every registered NAIP
image to produce per-image vehicle counts written to counts.csv.

Key design decisions
--------------------
1. Mask-aware contrast stretch + CLAHE
   Percentile stretch computed only over parking-lot pixels so car
   contrast is not compressed by bright rooftop / road pixels.

2. Crop + upscale (root cause fix)
   NAIP cars are ~8-10 px. Cropping to the mask bounding box and
   upscaling 3x brings cars to ~24-30 px — inside the model's trained
   range. Detections are mapped back to original coordinates.

3. Tiled inference for large parking lots
   If the upscaled crop exceeds TILE_THRESH pixels in either dimension,
   it is sliced into overlapping tiles. Each tile is run independently
   and detections merged with NMS. This prevents small cars from being
   missed by YOLO's anchor grid on very large images.

4. Two-scale pass
   Each image (or tile) is run at INFER_SIZE and INFER_SIZE*1.5 and
   results are merged — catches cars that fall between anchor scales.

5. Flagged locations handled separately
   TheWoodlands, Rockwall, Chicago run on full upscaled crop with
   post-mask-centre filtering rather than zeroing non-parking pixels.

Usage:
    conda activate satsignal
    python src/stage3_inference.py [--debug]

    --debug  saves 3-panel debug JPGs to data/detections/debug/
             Panel 1: full image + mask outline + detections
             Panel 2: grayscale (easier to spot faint cars)
             Panel 3: upscaled crop fed to YOLO
"""

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import rasterio
from rasterio.enums import ColorInterp
from PIL import Image
from tqdm import tqdm
from ultralytics import YOLO

# ── paths ──────────────────────────────────────────────────────────────────────
ROOT         = Path(__file__).resolve().parents[1]
REG_DIR      = ROOT / "data" / "registered_naip"
MASK_DIR     = ROOT / "data" / "masks"
DET_DIR      = ROOT / "data" / "detections"
DEBUG_DIR    = DET_DIR / "debug"
MODEL_PATH   = ROOT / "models" / "yolo" / "best.pt"
OUT_CSV      = DET_DIR / "counts.csv"

# ── inference parameters ───────────────────────────────────────────────────────
UPSCALE_FACTOR = 5        # 8px cars → ~24px after upscale
CROP_PAD       = 32       # padding around mask bounding box
INFER_SIZE     = 640      # base YOLO imgsz
CONF_THRESH    = 0.15     # slightly relaxed for small objects
IOU_THRESH     = 0.45

# Tiled inference: if upscaled crop > this, slice into tiles
TILE_THRESH  = 1280       # pixels
TILE_SIZE    = 640
TILE_OVERLAP = 0.20       # 20% overlap between tiles

# CLAHE
CLAHE_CLIP = 2.0
CLAHE_GRID = (8, 8)

FLAGGED_LOCATIONS = {
    "06_TheWoodlands_TX",
    "07_Rockwall_TX",
    "14_Chicago_IL",
}


# ── helpers ────────────────────────────────────────────────────────────────────

def parse_filename(path: Path) -> tuple[int, str]:
    """naip_{year}_{id}_{location}.tif → (year, loc_key)"""
    _, year, loc_id, location = path.stem.split("_", 3)
    return int(year), f"{int(loc_id):02d}_{location}"


def load_mask(mask_path: Path, target_hw: tuple[int, int]) -> np.ndarray:
    """Load binary mask PNG as bool (H, W)."""
    mask = np.array(Image.open(mask_path).convert("L"))
    h, w = target_hw
    if mask.shape != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    return mask > 127


def load_tif_bgr(tif_path: Path, bool_mask: np.ndarray) -> np.ndarray:
    """
    Read GeoTIFF → uint8 BGR with mask-aware stretch + CLAHE.
    Percentiles computed only over parking-lot pixels so car contrast
    is not compressed by bright roof / road pixels outside the mask.
    """
    with rasterio.open(tif_path) as src:
        colorinterp = src.colorinterp
        r_idx = g_idx = b_idx = None
        for i, ci in enumerate(colorinterp, start=1):
            if ci == ColorInterp.red   and r_idx is None: r_idx = i
            if ci == ColorInterp.green and g_idx is None: g_idx = i
            if ci == ColorInterp.blue  and b_idx is None: b_idx = i
        if None in (r_idx, g_idx, b_idx):
            r_idx, g_idx, b_idx = 1, 2, 3
        raw = {
            "r": src.read(r_idx).astype(np.float32),
            "g": src.read(g_idx).astype(np.float32),
            "b": src.read(b_idx).astype(np.float32),
        }

    bh, bw = raw["r"].shape
    m = bool_mask
    if m.shape != (bh, bw):
        m = cv2.resize(m.astype(np.uint8), (bw, bh),
                       interpolation=cv2.INTER_NEAREST).astype(bool)

    def stretch(ch: np.ndarray) -> np.ndarray:
        px = ch[m]
        lo, hi = (np.percentile(px, (1, 99)) if px.size > 0 and np.ptp(px) > 0
                  else np.percentile(ch, (1, 99)))
        ch = (ch - lo) / (hi - lo + 1e-9) * 255.0
        return np.clip(ch, 0, 255).astype(np.uint8)

    bgr = np.stack([stretch(raw["b"]), stretch(raw["g"]),
                    stretch(raw["r"])], axis=2)
    lab     = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe   = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_GRID)
    bgr     = cv2.cvtColor(cv2.merge([clahe.apply(l), a, b]),
                           cv2.COLOR_LAB2BGR)
    return bgr


def mask_bbox_padded(
    bool_mask: np.ndarray, pad: int
) -> tuple[int, int, int, int]:
    """Tight bounding box of True pixels + padding, clamped to image."""
    rows = np.any(bool_mask, axis=1)
    cols = np.any(bool_mask, axis=0)
    H, W = bool_mask.shape
    y_min = max(0,     int(np.where(rows)[0][0])  - pad)
    y_max = min(H - 1, int(np.where(rows)[0][-1]) + pad)
    x_min = max(0,     int(np.where(cols)[0][0])  - pad)
    x_max = min(W - 1, int(np.where(cols)[0][-1]) + pad)
    return y_min, y_max, x_min, x_max


def upscale_crop(
    img: np.ndarray,
    y_min: int, y_max: int,
    x_min: int, x_max: int,
    factor: int,
) -> np.ndarray:
    """Crop then upscale by factor (bicubic)."""
    crop  = img[y_min:y_max + 1, x_min:x_max + 1]
    new_w = crop.shape[1] * factor
    new_h = crop.shape[0] * factor
    return cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_CUBIC)


def nms_numpy(
    boxes: np.ndarray, scores: np.ndarray,
    iou_threshold: float = IOU_THRESH,
) -> np.ndarray:
    """Greedy NMS (numpy). boxes: (N,4) xyxy. Returns kept indices."""
    if len(boxes) == 0:
        return np.array([], dtype=int)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = order[0]; keep.append(i)
        ix1 = np.maximum(x1[i], x1[order[1:]])
        iy1 = np.maximum(y1[i], y1[order[1:]])
        ix2 = np.minimum(x2[i], x2[order[1:]])
        iy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, ix2-ix1) * np.maximum(0.0, iy2-iy1)
        iou   = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_threshold]
    return np.array(keep, dtype=int)


def run_yolo_two_scale(
    model: YOLO, img: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Run YOLO at INFER_SIZE and INFER_SIZE*1.5, merge results."""
    all_boxes, all_scores = [], []
    for sz in (INFER_SIZE, int(INFER_SIZE * 1.5)):
        res = model(img, imgsz=sz, conf=CONF_THRESH, iou=IOU_THRESH, verbose=False)
        b = res[0].boxes.xyxy.cpu().numpy()
        s = res[0].boxes.conf.cpu().numpy()
        if len(b):
            all_boxes.append(b); all_scores.append(s)
    if not all_boxes:
        return np.empty((0, 4)), np.empty((0,))
    boxes  = np.concatenate(all_boxes)
    scores = np.concatenate(all_scores)
    keep   = nms_numpy(boxes, scores)
    return boxes[keep], scores[keep]


def tiled_inference(
    model: YOLO, img: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Slice img into overlapping TILE_SIZE x TILE_SIZE tiles,
    run two-scale YOLO on each tile, map back to full image coords,
    merge with NMS. Used when upscaled crop exceeds TILE_THRESH.
    """
    H, W = img.shape[:2]
    step = int(TILE_SIZE * (1 - TILE_OVERLAP))
    all_boxes, all_scores = [], []

    y_starts = list(range(0, H - TILE_SIZE + 1, step))
    if not y_starts or y_starts[-1] + TILE_SIZE < H:
        y_starts.append(max(0, H - TILE_SIZE))

    x_starts = list(range(0, W - TILE_SIZE + 1, step))
    if not x_starts or x_starts[-1] + TILE_SIZE < W:
        x_starts.append(max(0, W - TILE_SIZE))

    for y0 in y_starts:
        for x0 in x_starts:
            tile = img[y0:y0 + TILE_SIZE, x0:x0 + TILE_SIZE]
            boxes, scores = run_yolo_two_scale(model, tile)
            if len(boxes):
                # Offset boxes back to full image space
                boxes[:, [0, 2]] += x0
                boxes[:, [1, 3]] += y0
                all_boxes.append(boxes)
                all_scores.append(scores)

    if not all_boxes:
        return np.empty((0, 4)), np.empty((0,))
    boxes  = np.concatenate(all_boxes)
    scores = np.concatenate(all_scores)
    keep   = nms_numpy(boxes, scores)
    return boxes[keep], scores[keep]


def detect_on_crop(
    model: YOLO, up_crop: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Choose between tiled and direct inference based on crop size."""
    H, W = up_crop.shape[:2]
    if H > TILE_THRESH or W > TILE_THRESH:
        return tiled_inference(model, up_crop)
    else:
        return run_yolo_two_scale(model, up_crop)


def boxes_to_original(
    boxes: np.ndarray, x_min: int, y_min: int, factor: int
) -> np.ndarray:
    """Map boxes from upscaled-crop space to full image space."""
    if len(boxes) == 0:
        return boxes
    out = boxes.copy().astype(np.float32)
    out[:, [0, 2]] = out[:, [0, 2]] / factor + x_min
    out[:, [1, 3]] = out[:, [1, 3]] / factor + y_min
    return out


def save_debug(
    stem: str, img_bgr: np.ndarray, bool_mask: np.ndarray,
    boxes_orig: np.ndarray, crop_coords: tuple,
    up_crop: np.ndarray, count: int,
) -> None:
    """Save 3-panel debug JPG: full image | grayscale | upscaled crop."""
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    h, w = img_bgr.shape[:2]

    vis = img_bgr.copy()
    mask_u8 = (bool_mask.astype(np.uint8) * 255)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, contours, -1, (255, 255, 0), 2)
    for box in boxes_orig:
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
    y0c, y1c, x0c, x1c = crop_coords
    cv2.rectangle(vis, (x0c, y0c), (x1c, y1c), (0, 165, 255), 2)
    cv2.putText(vis, f"count={count}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    gray3 = cv2.cvtColor(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY),
                         cv2.COLOR_GRAY2BGR)

    # Panel 3: upscaled crop scaled to same height as panels 1 & 2
    rw = max(1, int(up_crop.shape[1] * h / up_crop.shape[0]))
    crop_vis = cv2.resize(up_crop, (rw, h))[:, :w]
    pad = w - crop_vis.shape[1]
    if pad > 0:
        crop_vis = np.pad(crop_vis, ((0,0),(0,pad),(0,0)))

    panel = np.concatenate([vis, gray3, crop_vis], axis=1)
    cv2.imwrite(str(DEBUG_DIR / f"{stem}_debug.jpg"), panel,
                [cv2.IMWRITE_JPEG_QUALITY, 90])


# ── main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--debug", action="store_true",
                        help="Save 3-panel debug JPGs to data/detections/debug/")
    args = parser.parse_args()

    DET_DIR.mkdir(parents=True, exist_ok=True)

    if not MODEL_PATH.exists():
        print(f"[ERROR] Model not found: {MODEL_PATH}")
        sys.exit(1)
    print(f"Loading model       : {MODEL_PATH}")
    model = YOLO(str(MODEL_PATH))

    tif_files = sorted(REG_DIR.glob("naip_*.tif"))
    if not tif_files:
        print(f"[ERROR] No naip_*.tif files in {REG_DIR}")
        sys.exit(1)

    print(f"Registered TIFs     : {len(tif_files)}")
    print(f"Upscale factor      : {UPSCALE_FACTOR}x  "
          f"(~8px cars → ~{8*UPSCALE_FACTOR}px)")
    print(f"Tiled inference     : ON if crop > {TILE_THRESH}px  "
          f"(tile={TILE_SIZE}, overlap={int(TILE_OVERLAP*100)}%)")
    print(f"Two-scale pass      : {INFER_SIZE} + {int(INFER_SIZE*1.5)}")
    print(f"Conf / IoU          : {CONF_THRESH} / {IOU_THRESH}")
    print(f"Debug               : {'ON → ' + str(DEBUG_DIR) if args.debug else 'OFF'}")
    print(f"Output CSV          : {OUT_CSV}")
    print("=" * 70)

    rows:              list[dict] = []
    n_flagged:         int        = 0
    valid_counts:      list[int]  = []

    for tif_path in tqdm(tif_files, desc="Inference", unit="img"):
        year, loc_key = parse_filename(tif_path)
        flagged       = loc_key in FLAGGED_LOCATIONS

        mask_path = MASK_DIR / f"{tif_path.stem}_mask.png"
        if not mask_path.exists():
            tqdm.write(f"  [WARN] No mask for {tif_path.name} — skipping")
            continue

        with rasterio.open(tif_path) as src:
            h, w = src.height, src.width

        bool_mask = load_mask(mask_path, (h, w))

        try:
            img_bgr = load_tif_bgr(tif_path, bool_mask)
        except Exception as e:
            tqdm.write(f"  [WARN] Cannot read {tif_path.name}: {e}")
            continue

        # Build inference image (zero outside mask) and upscaled crop
        infer_img = img_bgr.copy()
        infer_img[~bool_mask] = 0

        y_min, y_max, x_min, x_max = mask_bbox_padded(bool_mask, CROP_PAD)
        up_crop = upscale_crop(infer_img, y_min, y_max, x_min, x_max,
                               UPSCALE_FACTOR)

        # Upscaled mask for flagged centre-filter
        up_mask = upscale_crop(
            (bool_mask.astype(np.uint8) * 255)[..., np.newaxis].repeat(3, 2),
            y_min, y_max, x_min, x_max, UPSCALE_FACTOR)[:, :, 0] > 127

        # Run detection
        boxes_up, scores = detect_on_crop(model, up_crop)

        # Flagged locations: same zeroing + upscale as standard locations,
        # but detections are additionally post-filtered by mask centre.
        # This handles highway-dominated crops and multi-level structures
        # where non-parking detections can slip through the zeroing step.
        if flagged and len(boxes_up):
            cx = ((boxes_up[:, 0] + boxes_up[:, 2]) / 2).astype(int).clip(
                0, up_crop.shape[1] - 1)
            cy = ((boxes_up[:, 1] + boxes_up[:, 3]) / 2).astype(int).clip(
                0, up_crop.shape[0] - 1)
            in_m     = np.array([up_mask[cy[i], cx[i]]
                                 for i in range(len(boxes_up))])
            boxes_up = boxes_up[in_m]
            n_flagged += 1

        vehicle_count = len(boxes_up)
        boxes_orig    = boxes_to_original(boxes_up, x_min, y_min, UPSCALE_FACTOR)

        if args.debug:
            save_debug(tif_path.stem, img_bgr, bool_mask, boxes_orig,
                       (y_min, y_max, x_min, x_max), up_crop, vehicle_count)

        crop_h = y_max - y_min
        crop_w = x_max - x_min
        tiled  = "T" if (crop_h * UPSCALE_FACTOR > TILE_THRESH or
                         crop_w * UPSCALE_FACTOR > TILE_THRESH) else " "
        tag    = "[FLAG]" if flagged else "[OK  ]"
        tqdm.write(
            f"  {tag}[{tiled}] {tif_path.name}  "
            f"crop=({crop_h}x{crop_w})  "
            f"up=({crop_h*UPSCALE_FACTOR}x{crop_w*UPSCALE_FACTOR})  "
            f"→ {vehicle_count} vehicles"
        )

        rows.append({"location": loc_key, "year": year,
                     "count": vehicle_count, "flagged": flagged})
        valid_counts.append(vehicle_count)

    # Write CSV
    fieldnames = ["location", "year", "count", "flagged"]
    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nCSV written → {OUT_CSV}  ({len(rows)} rows)")
    print("\n" + "=" * 70)
    print("INFERENCE SUMMARY")
    print("=" * 70)
    print(f"  Total TIFs          : {len(tif_files)}")
    print(f"  Flagged locations   : {n_flagged}")
    print(f"  Valid counts        : {len(valid_counts)}")
    if valid_counts:
        arr = np.array(valid_counts)
        print(f"  Mean  / Median      : {arr.mean():.1f} / {int(np.median(arr))}")
        print(f"  Min   / Max         : {arr.min()} / {arr.max()}")
        if arr.mean() < 10:
            print()
            print("  [WARN] Mean still low — run with --debug and inspect panel 3.")
            print("         Cars in upscaled crop should be ~24px. If visible")
            print("         but missed, lower CONF_THRESH to 0.15 and re-run.")
    print(f"  Output              : {OUT_CSV}")
    if args.debug:
        print(f"  Debug images        : {DEBUG_DIR}")
    print("=" * 70)
    print("\nNext step: python src/stage3_evaluate.py")


if __name__ == "__main__":
    main()