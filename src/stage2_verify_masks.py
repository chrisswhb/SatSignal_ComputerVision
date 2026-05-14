#!/usr/bin/env python3
"""
Stage 2: Mask verification
===========================
Visually confirms that every propagated mask in data/masks/ correctly
covers the parking lot in its registered NAIP image.

For each registered TIF that has a matching mask, produces a side-by-side
panel:  original RGB  |  red overlay (mask alpha-blended at 0.4)

Panels are laid out 5 rows per page and saved to:
    models/unet/mask_verification/page_01.png
    models/unet/mask_verification/page_02.png
    …

Usage:
    conda activate satsignal
    python src/stage2_verify_masks.py
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # headless — no display required
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from PIL import Image

# ── paths ──────────────────────────────────────────────────────────────────────
ROOT      = Path(__file__).resolve().parents[1]
REG_DIR   = ROOT / "data" / "registered_naip"
MASK_DIR  = ROOT / "data" / "masks"
OUT_DIR   = ROOT / "models" / "unet" / "mask_verification"

ROWS_PER_PAGE = 5

FLAGGED_LOCATIONS = {"06_TheWoodlands_TX", "07_Rockwall_TX", "14_Chicago_IL"}


# ── helpers ────────────────────────────────────────────────────────────────────

def loc_key(tif_path: Path) -> str:
    """naip_2019_01_Issaquah_WA.tif → '01_Issaquah_WA'"""
    _, _, loc_id, location = tif_path.stem.split("_", 3)
    return f"{int(loc_id):02d}_{location}"


def tif_to_uint8_rgb(tif_path: Path) -> np.ndarray:
    """
    Read a GeoTIFF and return (H, W, 3) uint8 RGB.
    Applies 1–99th-percentile stretch per channel to handle uint16 data.
    """
    with rasterio.open(tif_path) as src:
        data = src.read()[:3]                           # (3, H, W)

    rgb = data.transpose(1, 2, 0).astype(np.float32)   # (H, W, 3)
    out = np.zeros_like(rgb, dtype=np.uint8)
    for c in range(3):
        lo, hi = np.percentile(rgb[:, :, c], (1, 99))
        if hi > lo:
            ch = (rgb[:, :, c] - lo) / (hi - lo) * 255.0
        else:
            ch = np.zeros_like(rgb[:, :, c])
        out[:, :, c] = np.clip(ch, 0, 255).astype(np.uint8)
    return out


def make_overlay(rgb: np.ndarray, mask: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """
    Blend a red tint (alpha=0.4) over pixels where mask > 127.
    Returns a uint8 (H, W, 3) array.
    """
    overlay = rgb.astype(np.float32)
    m = mask > 127
    overlay[m, 0] = np.clip(overlay[m, 0] * (1 - alpha) + 255 * alpha, 0, 255)
    overlay[m, 1] = np.clip(overlay[m, 1] * (1 - alpha),               0, 255)
    overlay[m, 2] = np.clip(overlay[m, 2] * (1 - alpha),               0, 255)
    return overlay.astype(np.uint8)


def save_page(rows: list[tuple[str, np.ndarray, np.ndarray]], page_num: int) -> Path:
    """
    Save one verification page.
    rows: list of (title, rgb_array, overlay_array)
    Returns the saved path.
    """
    n = len(rows)
    fig, axes = plt.subplots(n, 2, figsize=(12, 4 * n))

    # Ensure axes is always 2-D even for a single row
    if n == 1:
        axes = [axes]

    for i, (title, rgb, overlay) in enumerate(rows):
        axes[i][0].imshow(rgb)
        axes[i][0].set_title(title, fontsize=7, loc="left")
        axes[i][0].axis("off")

        axes[i][1].imshow(overlay)
        axes[i][1].set_title("mask overlay (red)", fontsize=7, loc="left")
        axes[i][1].axis("off")

    fig.tight_layout(pad=0.5)
    out_path = OUT_DIR / f"page_{page_num:02d}.png"
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


# ── main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    tif_files = sorted(REG_DIR.glob("naip_*.tif"))
    if not tif_files:
        print(f"[ERROR] No naip_*.tif files found in {REG_DIR}")
        print("        Run stage1_registration.py first.")
        sys.exit(1)

    print(f"Registered TIFs found : {len(tif_files)}")
    print(f"Mask directory        : {MASK_DIR}")
    print(f"Output directory      : {OUT_DIR}")
    print("=" * 70)

    found, missing = 0, 0
    missing_list: list[str] = []
    rows_buffer:  list[tuple[str, np.ndarray, np.ndarray]] = []
    page_num = 1

    for tif_path in tif_files:
        mask_path = MASK_DIR / f"{tif_path.stem}_mask.png"
        key       = loc_key(tif_path)
        flagged   = key in FLAGGED_LOCATIONS

        if not mask_path.exists():
            missing += 1
            missing_list.append(tif_path.name)
            print(f"  [MISS] {tif_path.name}: mask not found")
            continue

        # Build title — flag problematic locations clearly
        flag_tag = "  ⚑ FLAGGED" if flagged else ""
        title    = f"{tif_path.name}{flag_tag}"

        try:
            rgb  = tif_to_uint8_rgb(tif_path)
            mask = np.array(Image.open(mask_path).convert("L"))
            overlay = make_overlay(rgb, mask)
        except Exception as e:
            print(f"  [!!]  {tif_path.name}: render failed — {e}")
            missing += 1
            missing_list.append(tif_path.name)
            continue

        tag = "[FLAG]" if flagged else "[OK]  "
        print(f"  {tag} {tif_path.name}")
        found += 1
        rows_buffer.append((title, rgb, overlay))

        # Flush a full page
        if len(rows_buffer) == ROWS_PER_PAGE:
            path = save_page(rows_buffer, page_num)
            print(f"  → saved {path.name}")
            rows_buffer = []
            page_num   += 1

    # Flush any remaining rows
    if rows_buffer:
        path = save_page(rows_buffer, page_num)
        print(f"  → saved {path.name}")

    # ── text summary ──────────────────────────────────────────────────────────
    total_pages = page_num if rows_buffer or found > 0 else page_num - 1
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"  Total TIFs in registered_naip/ : {len(tif_files)}")
    print(f"  Masks found and rendered       : {found}  ({total_pages} page(s))")
    print(f"  Masks missing                  : {missing}")
    if missing_list:
        for name in missing_list:
            print(f"      {name}")

    print(f"\n  Flagged locations (inspect carefully):")
    for key in sorted(FLAGGED_LOCATIONS):
        print(f"      {key}")

    print(f"\nOpen {OUT_DIR} to inspect all overlays.")


if __name__ == "__main__":
    main()
