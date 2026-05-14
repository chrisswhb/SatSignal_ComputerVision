#!/usr/bin/env python3
"""
Stage 1: Image Registration & Radiometric Normalization
========================================================
For each Costco location:
  1. Picks the oldest NAIP image as the fixed reference frame.
  2. Registers every later image to that reference via SIFT keypoint
     extraction → Lowe ratio test → RANSAC homography → warpPerspective.
  3. Applies per-channel histogram matching for radiometric normalization.
  4. Writes results to data/registered_naip/ preserving original filenames.

KEY CHANGE vs previous version
-------------------------------
Registration failure no longer silently drops images.
If SIFT/RANSAC fails, the raw image is written to registered_naip/ unchanged
(with histogram matching still applied if the image loaded correctly).
A slightly misaligned image is far better than a missing one — the parking lot
mask is large enough that sub-pixel misalignment does not meaningfully affect
car counts, and Stage 3 already filters detections by mask centre.

Robustness:
  - Registration fail → write raw (+ histogram match if possible) with [RAW] tag.
  - If an entire location crashes → copy all its raw images with [FATAL-RAW] tag.
"""

import sys
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np
import rasterio
from skimage.exposure import match_histograms
from tqdm import tqdm

# ── paths ──────────────────────────────────────────────────────────────────────
ROOT    = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw_naip"
OUT_DIR = ROOT / "data" / "registered_naip"

# ── tuning knobs ───────────────────────────────────────────────────────────────
SIFT_NFEATURES = 5_000   # max keypoints per image
LOWE_RATIO     = 0.75    # ratio test threshold
RANSAC_THRESH  = 5.0     # reprojection threshold in pixels
MIN_INLIERS    = 10      # below this: fall back to raw instead of skipping


# ── helpers ────────────────────────────────────────────────────────────────────

def parse_filename(path: Path) -> tuple[int, int, str]:
    """
    naip_{year}_{id}_{location}.tif  →  (year, id, location)
    e.g. naip_2017_24_Tampa_FL.tif  →  (2017, 24, 'Tampa_FL')
    """
    stem = path.stem
    _, year, loc_id, *loc_parts = stem.split("_", 3)
    location = loc_parts[0] if loc_parts else "unknown"
    return int(year), int(loc_id), location


def read_tif(path: Path) -> tuple[np.ndarray, dict]:
    """Read a GeoTIFF. Returns (H, W, C) array + rasterio profile."""
    with rasterio.open(path) as src:
        data    = src.read()
        profile = src.profile.copy()
    return data.transpose(1, 2, 0), profile


def write_tif(path: Path, data: np.ndarray, profile: dict) -> None:
    """Write (H, W, C) array as GeoTIFF."""
    h, w, c = data.shape
    profile = profile.copy()
    profile.update(height=h, width=w, count=c)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data.transpose(2, 0, 1))


def to_uint8_rgb(data: np.ndarray) -> np.ndarray:
    """
    Convert (H, W, C) NAIP data to uint8 RGB for SIFT.
    Uses first 3 bands; 1-99th-percentile stretch per channel.
    """
    rgb = data[:, :, :3].astype(np.float32)
    out = np.zeros((*rgb.shape[:2], 3), dtype=np.uint8)
    for c in range(3):
        lo, hi = np.percentile(rgb[:, :, c], (1, 99))
        if hi > lo:
            ch = (rgb[:, :, c] - lo) / (hi - lo) * 255.0
        else:
            ch = np.zeros_like(rgb[:, :, c])
        out[:, :, c] = np.clip(ch, 0, 255).astype(np.uint8)
    return out


def sift_register(
    ref_gray: np.ndarray,
    tgt_gray: np.ndarray,
    tgt_data: np.ndarray,
    ref_hw:   tuple[int, int],
) -> tuple[np.ndarray, bool, int]:
    """
    Attempt to warp tgt_data onto the reference grid.

    Returns
      warped    : (H_ref, W_ref, C) same dtype as tgt_data
      success   : True if enough inliers found
      n_inliers : number of RANSAC inlier matches
    """
    sift = cv2.SIFT_create(nfeatures=SIFT_NFEATURES)
    bf   = cv2.BFMatcher(cv2.NORM_L2)

    kp1, des1 = sift.detectAndCompute(ref_gray, None)
    kp2, des2 = sift.detectAndCompute(tgt_gray, None)

    if des1 is None or des2 is None or len(kp1) < 4 or len(kp2) < 4:
        return tgt_data, False, 0

    raw_matches = bf.knnMatch(des1, des2, k=2)
    good = [m for m, n in raw_matches if m.distance < LOWE_RATIO * n.distance]

    if len(good) < MIN_INLIERS:
        return tgt_data, False, len(good)

    src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(dst_pts, src_pts, cv2.RANSAC, RANSAC_THRESH)

    if H is None:
        return tgt_data, False, len(good)

    n_inliers = int(mask.sum())
    if n_inliers < MIN_INLIERS:
        return tgt_data, False, n_inliers

    h_ref, w_ref = ref_hw
    warped = np.zeros((h_ref, w_ref, tgt_data.shape[2]), dtype=tgt_data.dtype)
    for c in range(tgt_data.shape[2]):
        warped[:, :, c] = cv2.warpPerspective(
            tgt_data[:, :, c], H, (w_ref, h_ref),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
    return warped, True, n_inliers


def radiometric_normalize(source: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Per-channel histogram matching of source toward reference."""
    return match_histograms(source, reference, channel_axis=2).astype(source.dtype)


# ── per-location processing ────────────────────────────────────────────────────

def process_location(
    loc_key: str,
    images:  list[tuple[int, Path]],
) -> list[tuple[str, str]]:
    """
    Register and normalize all images for one location.

    On registration failure the image is written anyway (raw or
    histogram-matched) so no images are silently dropped.
    """
    images.sort(key=lambda x: x[0])
    ref_year, ref_path = images[0]

    print(f"\n  [{loc_key}]  reference → {ref_path.name}  (year {ref_year})")

    ref_data, ref_profile = read_tif(ref_path)
    ref_rgb  = to_uint8_rgb(ref_data)
    ref_gray = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2GRAY)
    ref_hw   = ref_data.shape[:2]

    # Reference image — copy as-is
    write_tif(OUT_DIR / ref_path.name, ref_data, ref_profile)
    log = [(ref_path.name, "REFERENCE (copied)")]

    for year, tgt_path in images[1:]:
        tgt_data, tgt_profile = read_tif(tgt_path)
        tgt_rgb  = to_uint8_rgb(tgt_data)
        tgt_gray = cv2.cvtColor(tgt_rgb, cv2.COLOR_RGB2GRAY)

        warped, success, n_inliers = sift_register(
            ref_gray, tgt_gray, tgt_data, ref_hw
        )

        if success:
            # ── Happy path: registered + histogram-matched ─────────────────
            warped      = radiometric_normalize(warped, ref_data)
            out_profile = ref_profile.copy()
            status      = f"OK  ({n_inliers} RANSAC inliers)"
            write_tif(OUT_DIR / tgt_path.name, warped, out_profile)

        else:
            # ── KEY CHANGE: write raw instead of skipping ──────────────────
            # Try histogram matching on the raw data anyway (same radiometry
            # correction without the geometric warp).  If that also fails,
            # write the truly raw image.
            try:
                fallback = radiometric_normalize(tgt_data, ref_data)
                write_tif(OUT_DIR / tgt_path.name, fallback, tgt_profile)
                if n_inliers == 0:
                    status = "RAW+HISTMATCH  (0 keypoint matches — no warp applied)"
                else:
                    status = (
                        f"RAW+HISTMATCH  (only {n_inliers} inlier(s) "
                        f"< {MIN_INLIERS} threshold — no warp applied)"
                    )
            except Exception as hm_err:
                write_tif(OUT_DIR / tgt_path.name, tgt_data, tgt_profile)
                status = f"RAW  (hist-match also failed: {hm_err})"

        log.append((tgt_path.name, status))

    return log


# ── main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    tif_files = sorted(RAW_DIR.glob("naip_*.tif"))
    if not tif_files:
        print(f"[ERROR] No naip_*.tif files found in {RAW_DIR}")
        sys.exit(1)

    print(f"Discovered {len(tif_files)} GeoTIFF(s) in {RAW_DIR}")
    print(f"Output directory : {OUT_DIR}\n")

    groups: dict[str, list[tuple[int, Path]]] = defaultdict(list)
    skipped_names = []
    for p in tif_files:
        try:
            year, loc_id, location = parse_filename(p)
            key = f"{loc_id:02d}_{location}"
            groups[key].append((year, p))
        except Exception as e:
            skipped_names.append(p.name)
            print(f"  [SKIP] Cannot parse filename '{p.name}': {e}")

    print(f"Locations found  : {len(groups)}  |  Bad filenames: {len(skipped_names)}")
    print("=" * 70)

    n_registered  = 0   # full SIFT registration succeeded
    n_raw_histmatch = 0 # registration failed, wrote raw+histmatch
    n_raw_only    = 0   # hist-match also failed, wrote truly raw
    n_reference   = 0   # reference images (one per location)

    for loc_key in tqdm(sorted(groups.keys()), desc="Locations", unit="loc"):
        images = groups[loc_key]
        try:
            log = process_location(loc_key, images)
        except Exception as exc:
            print(f"\n  [FATAL] {loc_key} — {exc}")
            print(f"           Writing all raw images for this location …")
            log = []
            for _, path in images:
                try:
                    data, profile = read_tif(path)
                    write_tif(OUT_DIR / path.name, data, profile)
                    log.append((path.name, f"FATAL-RAW  ({exc})"))
                except Exception as e2:
                    log.append((path.name, f"FATAL-UNREADABLE  ({e2})"))

        for fname, status in log:
            if status.startswith("REFERENCE"):
                tag = "[REF]"
                n_reference += 1
            elif status.startswith("OK"):
                tag = "[OK ]"
                n_registered += 1
            elif "RAW+HISTMATCH" in status:
                tag = "[RHM]"   # raw + histogram match
                n_raw_histmatch += 1
            elif "RAW" in status:
                tag = "[RAW]"
                n_raw_only += 1
            else:
                tag = "[???]"
            print(f"    {tag} {fname}: {status}")

    total_written = n_reference + n_registered + n_raw_histmatch + n_raw_only
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"  Total input TIFs          : {len(tif_files)}")
    print(f"  Written to registered_naip: {total_written}")
    print(f"    [REF] Reference copies    : {n_reference}")
    print(f"    [OK ] Fully registered    : {n_registered}")
    print(f"    [RHM] Raw + hist-match    : {n_raw_histmatch}  "
          f"← were silently dropped before")
    print(f"    [RAW] Truly raw fallback  : {n_raw_only}")
    dropped = len(tif_files) - total_written - len(skipped_names)
    if dropped > 0:
        print(f"    [!!!] Still unaccounted   : {dropped}  ← check logs above")
    else:
        print(f"  No images dropped.  All input TIFs are in registered_naip/.")
    print("=" * 70)


if __name__ == "__main__":
    main()