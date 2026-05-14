#!/usr/bin/env python3
"""
Stage 3 — Step 4: Count-level evaluation
=========================================
Computes the count metrics described in the project review:

  Detector metrics (from CARPK test set — separate from counting):
    These come from stage3_train.py output and are just printed for reference.

  Count metrics (from counts.csv vs ground truth counts):
    MAE      — Mean Absolute Error
    RMSE     — Root Mean Squared Error
    sMAPE    — Symmetric Mean Absolute Percentage Error
    R²       — Pearson correlation squared
    Acc_tol  — Tolerance accuracy (3 variants)

Because we have no NAIP ground-truth car boxes, count-level evaluation
uses CARPK test images as a proxy: we run inference on every CARPK test
image and compare predicted count vs annotated count.

This is honest: we report it as "CARPK test set count evaluation"
(not NAIP evaluation) and note in the report that NAIP ground truth
is unavailable due to annotation time constraints.

Outputs:
    data/detections/count_metrics.json   — all metrics
    data/detections/count_eval.csv       — per-image predictions vs truth

Usage:
    conda activate satsignal
    python src/stage3_evaluate.py
"""

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm
from ultralytics import YOLO

# ── paths ──────────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).resolve().parents[1]
CARPK_IMG   = ROOT / "data" / "carpk_yolo" / "images" / "test"
CARPK_LBL   = ROOT / "data" / "carpk_yolo" / "labels" / "test"
MODEL_PATH  = ROOT / "models" / "yolo" / "best.pt"
DET_DIR     = ROOT / "data" / "detections"
OUT_CSV     = DET_DIR / "count_eval.csv"
OUT_JSON    = DET_DIR / "count_metrics.json"

# Same inference params as stage3_inference.py
INFER_SIZE  = 640
CONF_THRESH = 0.20
IOU_THRESH  = 0.45

# Tolerance thresholds for Acc_tol
TAU_FIXED       = 5     # ±5 cars
TAU_RELATIVE    = 0.10  # ±10%
# hybrid: max(TAU_FIXED, TAU_RELATIVE * true_count)


# ── count metrics ──────────────────────────────────────────────────────────────

def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Symmetric MAPE — handles zero counts gracefully."""
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    with np.errstate(divide="ignore", invalid="ignore"):
        vals = np.where(denom > 0,
                        np.abs(y_true - y_pred) / denom,
                        0.0)
    return float(np.mean(vals) * 100)


def r_squared(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1 - ss_res / (ss_tot + 1e-9))


def tolerance_accuracy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    tau_fixed: float,
    tau_rel: float,
) -> dict[str, float]:
    abs_err = np.abs(y_true - y_pred)
    tau_hybrid = np.maximum(tau_fixed, tau_rel * y_true)
    return {
        f"acc_fixed_{int(tau_fixed)}":   float(np.mean(abs_err <= tau_fixed)),
        f"acc_rel_{int(tau_rel*100)}pct": float(np.mean(abs_err <= tau_rel * y_true)),
        "acc_hybrid":                     float(np.mean(abs_err <= tau_hybrid)),
    }


def count_labels(label_path: Path) -> int:
    """Count number of bounding box annotations in a YOLO label file."""
    if not label_path.exists():
        return 0
    lines = [l for l in label_path.read_text().splitlines() if l.strip()]
    return len(lines)


# ── main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    DET_DIR.mkdir(parents=True, exist_ok=True)

    if not MODEL_PATH.exists():
        print(f"[ERROR] Model not found: {MODEL_PATH}")
        sys.exit(1)

    test_imgs = sorted(CARPK_IMG.glob("*.png"))
    if not test_imgs:
        print(f"[ERROR] No test images found in {CARPK_IMG}")
        print("        Run stage3_carpk_convert.py first.")
        sys.exit(1)

    print(f"Loading model  : {MODEL_PATH}")
    model = YOLO(str(MODEL_PATH))

    print(f"Test images    : {len(test_imgs)}")
    print(f"Conf / IoU     : {CONF_THRESH} / {IOU_THRESH}")
    print(f"Infer size     : {INFER_SIZE}")
    print("=" * 65)

    y_true_list: list[int] = []
    y_pred_list: list[int] = []
    rows: list[dict] = []

    for img_path in tqdm(test_imgs, desc="Count eval", unit="img"):
        img = cv2.imread(str(img_path))
        if img is None:
            tqdm.write(f"  [WARN] Cannot read {img_path.name}")
            continue

        lbl_path   = CARPK_LBL / f"{img_path.stem}.txt"
        true_count = count_labels(lbl_path)

        # Two-scale inference (same as stage3_inference.py)
        all_boxes, all_scores = [], []
        for sz in (INFER_SIZE, int(INFER_SIZE * 1.5)):
            res = model(img, imgsz=sz, conf=CONF_THRESH,
                        iou=IOU_THRESH, verbose=False)
            b = res[0].boxes.xyxy.cpu().numpy()
            s = res[0].boxes.conf.cpu().numpy()
            if len(b):
                all_boxes.append(b); all_scores.append(s)

        if all_boxes:
            boxes  = np.concatenate(all_boxes)
            scores = np.concatenate(all_scores)
            # NMS
            x1,y1,x2,y2 = boxes[:,0],boxes[:,1],boxes[:,2],boxes[:,3]
            areas  = (x2-x1)*(y2-y1)
            order  = scores.argsort()[::-1]
            keep   = []
            while order.size > 0:
                i = order[0]; keep.append(i)
                ix1=np.maximum(x1[i],x1[order[1:]])
                iy1=np.maximum(y1[i],y1[order[1:]])
                ix2=np.minimum(x2[i],x2[order[1:]])
                iy2=np.minimum(y2[i],y2[order[1:]])
                inter=np.maximum(0.,ix2-ix1)*np.maximum(0.,iy2-iy1)
                iou=inter/(areas[i]+areas[order[1:]]-inter+1e-9)
                order=order[1:][iou<=IOU_THRESH]
            pred_count = len(keep)
        else:
            pred_count = 0

        y_true_list.append(true_count)
        y_pred_list.append(pred_count)

        abs_err = abs(true_count - pred_count)
        rows.append({
            "image":      img_path.name,
            "true_count": true_count,
            "pred_count": pred_count,
            "abs_error":  abs_err,
            "rel_error":  round(abs_err / max(true_count, 1) * 100, 1),
        })

    y_true = np.array(y_true_list, dtype=float)
    y_pred = np.array(y_pred_list, dtype=float)

    if not rows:
        print("[ERROR] No evaluation rows produced. "
              "Check that test images and labels exist.")
        sys.exit(1)

    # ── compute all metrics ───────────────────────────────────────────────────
    metrics = {
        "n_images": len(y_true),
        "MAE":      round(mae(y_true, y_pred), 3),
        "RMSE":     round(rmse(y_true, y_pred), 3),
        "sMAPE":    round(smape(y_true, y_pred), 3),
        "R2":       round(r_squared(y_true, y_pred), 4),
        **{k: round(v, 4) for k, v in
           tolerance_accuracy(y_true, y_pred, TAU_FIXED, TAU_RELATIVE).items()},
        "mean_true_count": round(float(y_true.mean()), 1),
        "mean_pred_count": round(float(y_pred.mean()), 1),
    }

    # ── write outputs ─────────────────────────────────────────────────────────
    with open(OUT_JSON, "w") as f:
        json.dump(metrics, f, indent=2)

    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    # ── print summary ─────────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("COUNT-LEVEL EVALUATION — CARPK TEST SET")
    print("=" * 65)
    print(f"  Images evaluated   : {metrics['n_images']}")
    print(f"  Mean true count    : {metrics['mean_true_count']}")
    print(f"  Mean pred count    : {metrics['mean_pred_count']}")
    print()
    print("  ── Counting Metrics ────────────────────────────────────")
    print(f"  MAE                : {metrics['MAE']:.2f} cars")
    print(f"  RMSE               : {metrics['RMSE']:.2f} cars")
    print(f"  sMAPE              : {metrics['sMAPE']:.1f} %")
    print(f"  R²                 : {metrics['R2']:.4f}")
    print()
    print("  ── Tolerance Accuracy ──────────────────────────────────")
    print(f"  Acc ±{TAU_FIXED} cars         : "
          f"{metrics[f'acc_fixed_{TAU_FIXED}']:.1%}")
    print(f"  Acc ±{int(TAU_RELATIVE*100)}%           : "
          f"{metrics[f'acc_rel_{int(TAU_RELATIVE*100)}pct']:.1%}")
    print(f"  Acc hybrid (max(5,10%)) : {metrics['acc_hybrid']:.1%}")
    print()
    print("  NOTE: Evaluated on original 30px CARPK test images.")
    print("  NAIP ground-truth unavailable (annotation time constraint).")
    print("  Report as 'CARPK test set count evaluation'.")
    print(f"\n  Metrics → {OUT_JSON}")
    print(f"  Per-image → {OUT_CSV}")
    print("=" * 65)


if __name__ == "__main__":
    main()