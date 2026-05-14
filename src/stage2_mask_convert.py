#!/usr/bin/env python3
"""
Stage 2 — Step 2: LabelMe JSON → binary PNG mask
=================================================
Run this script AFTER annotating all 25 images in LabelMe.

For each .json file in data/to_annotate/:
  - Reads the LabelMe polygon(s) labelled "parking_lot"
  - Burns them into a binary mask the same size as the source image
  - Saves to data/annotations/{id:02d}_{location}_mask.png
    where white (255) = parking lot, black (0) = background

Usage:
    conda activate satsignal
    python src/stage2_mask_convert.py
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# ── paths ──────────────────────────────────────────────────────────────────────
ROOT       = Path(__file__).resolve().parents[1]
ANNOT_DIR  = ROOT / "data" / "to_annotate"    # JSON + PNG live here
MASK_DIR   = ROOT / "data" / "annotations"

TARGET_LABEL = "parking_lot"


# ── helpers ────────────────────────────────────────────────────────────────────

def json_to_mask(json_path: Path) -> tuple[np.ndarray, int]:
    """
    Convert one LabelMe JSON file to a binary uint8 mask.

    Returns
      mask       : (H, W) uint8, values 0 or 255
      n_polygons : number of "parking_lot" polygons found
    """
    with open(json_path, encoding="utf-8") as f:
        ann = json.load(f)

    h = ann["imageHeight"]
    w = ann["imageWidth"]
    mask = np.zeros((h, w), dtype=np.uint8)

    parking_shapes = [
        s for s in ann.get("shapes", [])
        if s.get("label", "").strip().lower() == TARGET_LABEL.lower()
        and s.get("shape_type", "polygon") == "polygon"
    ]

    for shape in parking_shapes:
        pts = np.array(shape["points"], dtype=np.float32)
        pts = pts.reshape((-1, 1, 2)).astype(np.int32)
        cv2.fillPoly(mask, [pts], color=255)

    return mask, len(parking_shapes)


# ── main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    MASK_DIR.mkdir(parents=True, exist_ok=True)

    json_files = sorted(ANNOT_DIR.glob("*.json"))
    if not json_files:
        print(f"[ERROR] No .json annotation files found in {ANNOT_DIR}")
        print("        Complete LabelMe annotation first, then re-run this script.")
        sys.exit(1)

    print(f"Found {len(json_files)} JSON annotation file(s).\n")

    ok, warn, fail = 0, 0, 0

    for json_path in json_files:
        # Derive mask filename from the JSON stem
        # e.g. 01_Issaquah_WA.json  →  01_Issaquah_WA_mask.png
        stem      = json_path.stem                    # e.g. 01_Issaquah_WA
        mask_name = f"{stem}_mask.png"
        mask_path = MASK_DIR / mask_name

        try:
            mask, n_poly = json_to_mask(json_path)
        except Exception as e:
            print(f"  [!!] {json_path.name}: conversion failed — {e}")
            fail += 1
            continue

        if n_poly == 0:
            print(
                f"  [WARN] {json_path.name}: no '{TARGET_LABEL}' polygon found "
                f"— mask will be all-black (check label spelling in LabelMe)"
            )
            warn += 1
        else:
            print(
                f"  [OK]  {json_path.name}  →  {mask_name}"
                f"  ({n_poly} polygon(s), {mask.sum() // 255:,} parking-lot pixels)"
            )
            ok += 1

        Image.fromarray(mask).save(mask_path)

    total = ok + warn + fail
    print(f"\n{'=' * 60}")
    print(f"Processed {total} JSON file(s):")
    print(f"  Converted successfully : {ok}")
    print(f"  Empty masks (no label) : {warn}  ← check LabelMe label spelling")
    print(f"  Failed entirely        : {fail}")
    print(f"\nBinary masks saved to: {MASK_DIR}")

    if ok + warn == 25:
        print("\nAll 25 location masks are ready — you can now run:")
        print("    python src/stage2_propagate_masks.py")
    else:
        remaining = 25 - (ok + warn)
        print(f"\n{remaining} location(s) still need annotation.")


if __name__ == "__main__":
    main()
