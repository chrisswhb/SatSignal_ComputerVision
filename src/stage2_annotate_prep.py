#!/usr/bin/env python3
"""
Stage 2 — Step 1: Annotation preparation
=========================================
For each of the 25 Costco locations, finds the reference-year image
(oldest year) in data/registered_naip/ and exports it as a plain PNG
into data/to_annotate/ for LabelMe annotation.

Output filename convention: {id:02d}_{location}.png
  e.g. naip_2015_01_Issaquah_WA.tif  →  01_Issaquah_WA.png

Note: opening-year filtering has been removed. All locations are treated
as valid from their earliest available image onward.
"""

import sys
from pathlib import Path
from collections import defaultdict

import numpy as np
import rasterio
from PIL import Image

# ── paths ──────────────────────────────────────────────────────────────────────
ROOT      = Path(__file__).resolve().parents[1]
REG_DIR   = ROOT / "data" / "registered_naip"
ANNOT_DIR = ROOT / "data" / "to_annotate"


# ── helpers ────────────────────────────────────────────────────────────────────

def parse_filename(path: Path) -> tuple[int, int, str]:
    """naip_{year}_{id}_{location}.tif → (year, id, location)"""
    stem = path.stem
    _, year, loc_id, location = stem.split("_", 3)
    return int(year), int(loc_id), location


def tif_to_uint8_rgb(path: Path) -> np.ndarray:
    """
    Read a GeoTIFF and return an (H, W, 3) uint8 RGB array.
    Handles both uint8 and uint16 source data.
    """
    with rasterio.open(path) as src:
        data = src.read()           # (C, H, W)

    rgb = data[:3].transpose(1, 2, 0).astype(np.float32)   # (H, W, 3)

    if data.dtype == np.uint16:
        out = np.zeros((*rgb.shape[:2], 3), dtype=np.uint8)
        for c in range(3):
            lo, hi = np.percentile(rgb[:, :, c], (1, 99))
            if hi > lo:
                ch = (rgb[:, :, c] - lo) / (hi - lo) * 255.0
            else:
                ch = np.zeros_like(rgb[:, :, c])
            out[:, :, c] = np.clip(ch, 0, 255).astype(np.uint8)
        return out
    else:
        return np.clip(rgb, 0, 255).astype(np.uint8)


# ── main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    ANNOT_DIR.mkdir(parents=True, exist_ok=True)

    tif_files = sorted(REG_DIR.glob("naip_*.tif"))
    if not tif_files:
        print(f"[ERROR] No registered GeoTIFFs found in {REG_DIR}")
        print("        Run stage1_registration.py first.")
        sys.exit(1)

    print(f"Found {len(tif_files)} registered GeoTIFFs.\n")

    # Group by (id, location); pick oldest year per location as annotation ref
    groups: dict[str, list[tuple[int, Path]]] = defaultdict(list)
    for p in tif_files:
        try:
            year, loc_id, location = parse_filename(p)
            groups[f"{loc_id:02d}_{location}"].append((year, p))
        except Exception as e:
            print(f"  [SKIP] Cannot parse '{p.name}': {e}")

    print(f"Locations detected: {len(groups)}\n")
    print("Creating annotation PNGs …\n")

    created = []
    for loc_key in sorted(groups.keys()):
        # Oldest available year is always the annotation reference
        ref_year, ref_path = sorted(groups[loc_key], key=lambda x: x[0])[0]

        out_name = f"{loc_key}.png"
        out_path = ANNOT_DIR / out_name

        try:
            rgb = tif_to_uint8_rgb(ref_path)
            Image.fromarray(rgb).save(out_path)
            created.append((loc_key, ref_year, out_name))
            print(f"  [{len(created):>2}] {out_name}  ←  {ref_path.name}")
        except Exception as e:
            print(f"  [!!] {loc_key} — failed: {e}")

    print(f"\n{len(created)} PNG(s) saved to: {ANNOT_DIR}\n")

    print("=" * 70)
    print("NEXT STEP: Annotate the parking lot in LabelMe")
    print("=" * 70)
    print("""
1. Open a terminal and activate the satsignal environment:
       conda activate satsignal

2. Launch LabelMe pointing at the annotation folder:
       labelme data/to_annotate/

3. For EACH image:
     a. Open the image (or use Next Image arrow).
     b. Click  Edit → Create Polygons  (or press 'P').
     c. Carefully trace the Costco PARKING LOT boundary only.
        — Include all paved parking spaces and drive aisles.
        — Exclude the store building, landscaping, and adjacent roads.
     d. When the polygon is closed, enter the label:
            parking_lot
        (exact spelling — the converter script depends on it)
     e. Press  Ctrl+S  to save the JSON file in the same folder.
     f. Repeat for all 25 images.

4. After annotating all images, run the mask converter:
       python src/stage2_mask_convert.py

Tips:
  • Zoom in (scroll wheel) to trace precise boundaries.
  • Use Edit → Undo (Ctrl+Z) to fix polygon mistakes.
  • LabelMe saves a separate .json for each image automatically.
  • If a location has multiple parking sections, draw multiple
    polygons and label each one "parking_lot".
""")


if __name__ == "__main__":
    main()