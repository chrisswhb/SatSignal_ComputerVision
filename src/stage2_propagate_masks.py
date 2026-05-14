#!/usr/bin/env python3
"""
Stage 2: Mask propagation
==========================
Stage 1 now only writes successfully registered images to
data/registered_naip/ — every TIF there is geometrically aligned
to its location's reference frame.  Because the parking lot boundary
is physically fixed, the hand-drawn annotation mask for the reference
year is valid for every registered year of the same location.

This script copies that annotation mask to data/masks/ for every TIF.

Usage:
    conda activate satsignal
    python src/stage2_propagate_masks.py

Output:
    data/masks/{stem}_mask.png   — one mask per registered TIF
"""

import shutil
import sys
from pathlib import Path

# ── paths ──────────────────────────────────────────────────────────────────────
ROOT      = Path(__file__).resolve().parents[1]
REG_DIR   = ROOT / "data" / "registered_naip"
ANNOT_DIR = ROOT / "data" / "annotations"
MASK_DIR  = ROOT / "data" / "masks"

# ── locations logged with a caution notice for Stage 3 ────────────────────────
FLAGGED_LOCATIONS = {
    "06_TheWoodlands_TX": "highway-dominated crop",
    "07_Rockwall_TX":     "highway-dominated crop",
    "14_Chicago_IL":      "multi-level parking structure",
}


def loc_key(tif_path: Path) -> str:
    """naip_2019_01_Issaquah_WA.tif → '01_Issaquah_WA'"""
    _, _, loc_id, location = tif_path.stem.split("_", 3)
    return f"{int(loc_id):02d}_{location}"


def main() -> None:
    MASK_DIR.mkdir(parents=True, exist_ok=True)

    tif_files = sorted(REG_DIR.glob("naip_*.tif"))
    if not tif_files:
        print(f"[ERROR] No naip_*.tif files found in {REG_DIR}")
        print("        Run stage1_registration.py first.")
        sys.exit(1)

    print(f"Total TIFs in registered_naip/ : {len(tif_files)}")
    print(f"Annotation source              : {ANNOT_DIR}")
    print(f"Mask output                    : {MASK_DIR}")
    print("=" * 70)

    n_ok = 0
    missing_keys: list[str] = []

    for tif_path in tif_files:
        key        = loc_key(tif_path)
        annot_path = ANNOT_DIR / f"{key}_mask.png"

        if not annot_path.exists():
            if key not in missing_keys:
                missing_keys.append(key)
            print(f"  [SKIP] {tif_path.name}: no annotation for '{key}'")
            continue

        out_path = MASK_DIR / f"{tif_path.stem}_mask.png"
        shutil.copy2(annot_path, out_path)

        flag = FLAGGED_LOCATIONS.get(key)
        if flag:
            print(f"  [FLAG] {out_path.name}  ({flag})")
        else:
            print(f"  [OK]   {out_path.name}")

        n_ok += 1

    # ── summary ────────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"  Total TIFs in registered_naip/ : {len(tif_files)}")
    print(f"  Masks propagated successfully  : {n_ok}")
    print(f"  Skipped (annotation not found) : {len(missing_keys)}")
    if missing_keys:
        for key in sorted(missing_keys):
            print(f"      {key}")

    print(f"\n  Flagged locations (treat with caution in Stage 3):")
    for key, reason in FLAGGED_LOCATIONS.items():
        print(f"      {key}  —  {reason}")

    if len(missing_keys) == 0 and n_ok > 0:
        print("\n  data/masks/ is ready for Stage 3.")
    elif len(missing_keys) > 0:
        print(
            f"\n  [WARN] {len(missing_keys)} location(s) had no annotation in "
            f"{ANNOT_DIR}.\n"
            f"         Add the missing mask(s) and re-run this script."
        )


if __name__ == "__main__":
    main()
