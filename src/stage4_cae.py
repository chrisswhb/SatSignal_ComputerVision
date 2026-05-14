#!/usr/bin/env python3
"""
Stage 4 — Step 2: Convolutional Autoencoder on Parking-Lot Crops
=================================================================
Trains a small CAE on bbox-cropped, mask-aware parking-lot imagery
across all Costco locations. Reconstruction error per image is the
second signal Stage 4 will correlate against Costco financials,
independently of YOLO car counts.

Why image-level (not location-level) train/val split
-----------------------------------------------------
A location-level split is the textbook "correct" choice when a CAE's
goal is to generalize to unseen locations. That is NOT the goal here.

This CAE's job is to extract a per-image reconstruction-error signal
for every NAIP image in the dataset (all 25 locations, every year).
There is no "held-out future location" to evaluate against — the 25
locations are the entire population of interest.

Given only ~112 samples total, a location-level 70/15/15 split costs
about 30% of the training data and makes val loss dominated by which
4 locations happen to land in val. Worse, it injects a systematic
bias into the per-image error CSV: training-split images get "fit
error" (low) while test-split images get "generalization error"
(higher), and that arbitrary split membership leaks into Stage 4
correlation.

We use a simple image-level 90/10 split for early stopping only.
The acknowledged minor leakage is the right tradeoff at this data
scale — and the report will state this plainly.

Outputs
-------
models/cae/
    cae_best.pt              best val-loss checkpoint
    cae_history.json         per-epoch train/val loss + lr
    cae_recon_error.csv      per-image error (downstream input)
    cae_summary.json         config + final metrics

Usage
-----
    conda activate satsignal
    python src/stage4_cae_train.py
    python src/stage4_cae_train.py --epochs 200 --batch 8
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

# ── paths ──────────────────────────────────────────────────────────────────────
ROOT     = Path(__file__).resolve().parents[1]
REG_DIR  = ROOT / "data" / "registered_naip"
MASK_DIR = ROOT / "data" / "masks"
OUT_DIR  = ROOT / "models" / "cae"

# ── constants ──────────────────────────────────────────────────────────────────
IMG_SIZE = 256
SEED     = 42


# ──────────────────────────────────────────────────────────────────────────────
# Data
# ──────────────────────────────────────────────────────────────────────────────

def parse_filename(path: Path) -> tuple[int, int, str]:
    """naip_2019_01_Issaquah_WA.tif → (2019, 1, 'Issaquah_WA')"""
    _, year, loc_id, location = path.stem.split("_", 3)
    return int(year), int(loc_id), location


def read_tif_rgb_uint8(path: Path) -> np.ndarray:
    """Read TIF, return (H, W, 3) uint8 with 1-99 percentile stretch."""
    with rasterio.open(path) as src:
        data = src.read()[:3]

    rgb = data.transpose(1, 2, 0).astype(np.float32)
    out = np.zeros_like(rgb, dtype=np.uint8)

    for c in range(3):
        lo, hi = np.percentile(rgb[:, :, c], (1, 99))
        if hi > lo:
            ch = (rgb[:, :, c] - lo) / (hi - lo) * 255.0
        else:
            ch = np.zeros_like(rgb[:, :, c])
        out[:, :, c] = np.clip(ch, 0, 255).astype(np.uint8)

    return out


def crop_to_mask_bbox(
    rgb: np.ndarray,
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Crop image and mask to the parking-lot mask bounding box."""
    ys, xs = np.where(mask > 127)

    if len(ys) == 0 or len(xs) == 0:
        return rgb, mask

    y0, y1 = ys.min(), ys.max() + 1
    x0, x1 = xs.min(), xs.max() + 1

    return rgb[y0:y1, x0:x1], mask[y0:y1, x0:x1]


def resize_pair(
    rgb: np.ndarray,
    mask: np.ndarray,
    size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Resize RGB image (bilinear) and mask (nearest) to fixed square size."""
    img_pil  = Image.fromarray(rgb).resize((size, size), Image.BILINEAR)
    mask_pil = Image.fromarray(mask).resize((size, size), Image.NEAREST)
    return np.array(img_pil), np.array(mask_pil)


@dataclass
class Sample:
    tif_path:  Path
    mask_path: Path
    location:  str
    year:      int
    image_id:  str


def collect_samples() -> list[Sample]:
    """Pair every registered TIF with its propagated mask."""
    samples: list[Sample] = []

    for tif in sorted(REG_DIR.glob("naip_*.tif")):
        mask = MASK_DIR / f"{tif.stem}_mask.png"

        if not mask.exists():
            print(f"  [SKIP] {tif.name}: no mask")
            continue

        year, loc_id, location = parse_filename(tif)
        loc = f"{loc_id:02d}_{location}"

        samples.append(
            Sample(
                tif_path  = tif,
                mask_path = mask,
                location  = loc,
                year      = year,
                image_id  = tif.stem,
            )
        )

    return samples


class LotDataset(Dataset):
    """Bbox-cropped, resized parking-lot imagery + binary mask."""

    def __init__(self, samples: list[Sample], augment: bool = False):
        self.samples = samples
        self.augment = augment
        self._cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

        print(f"  Pre-loading {len(samples)} samples into memory …")

        for s in samples:
            rgb  = read_tif_rgb_uint8(s.tif_path)
            mask = np.array(Image.open(s.mask_path).convert("L"))

            if rgb.shape[:2] != mask.shape:
                raise RuntimeError(
                    f"Shape mismatch for {s.image_id}: "
                    f"rgb={rgb.shape[:2]} mask={mask.shape}"
                )

            rgb_c, mask_c = crop_to_mask_bbox(rgb, mask)
            rgb_r, mask_r = resize_pair(rgb_c, mask_c, IMG_SIZE)

            self._cache[s.image_id] = (rgb_r, mask_r)

    def __len__(self) -> int:
        return len(self.samples)

    def _augment(
        self,
        img: np.ndarray,
        mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Light geometric augmentation only — no color jitter."""

        if random.random() < 0.5:
            img  = np.fliplr(img).copy()
            mask = np.fliplr(mask).copy()

        if random.random() < 0.5:
            img  = np.flipud(img).copy()
            mask = np.flipud(mask).copy()

        if random.random() < 0.5:
            angle    = random.uniform(-10, 10)
            img_pil  = Image.fromarray(img).rotate(angle, resample=Image.BILINEAR)
            mask_pil = Image.fromarray(mask).rotate(angle, resample=Image.NEAREST)
            img      = np.array(img_pil)
            mask     = np.array(mask_pil)

        return img, mask

    def __getitem__(self, idx: int) -> dict:
        s = self.samples[idx]
        img, mask = self._cache[s.image_id]

        img  = img.copy()
        mask = mask.copy()

        if self.augment:
            img, mask = self._augment(img, mask)

        img_t  = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        mask_t = torch.from_numpy((mask > 127).astype(np.float32))

        return {
            "image":    img_t,
            "mask":     mask_t,
            "image_id": s.image_id,
        }


# ──────────────────────────────────────────────────────────────────────────────
# Model
# ──────────────────────────────────────────────────────────────────────────────

def conv_block(in_c: int, out_c: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, 3, padding=1),
        nn.BatchNorm2d(out_c),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_c, out_c, 3, padding=1),
        nn.BatchNorm2d(out_c),
        nn.ReLU(inplace=True),
    )


class CAE(nn.Module):
    """
    Symmetric CAE for 256×256 RGB.
    Encoder: 256 → 128 → 64 → 32 → 16  (channels 32→64→128→128)
    Decoder mirrors. ~1.4M params.
    """

    def __init__(self):
        super().__init__()

        self.enc1 = conv_block(3, 32)
        self.enc2 = conv_block(32, 64)
        self.enc3 = conv_block(64, 128)
        self.enc4 = conv_block(128, 128)

        self.pool = nn.MaxPool2d(2)
        self.up   = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

        self.dec4 = conv_block(128, 128)
        self.dec3 = conv_block(128, 64)
        self.dec2 = conv_block(64, 32)
        self.dec1 = conv_block(32, 32)

        self.out = nn.Conv2d(32, 3, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # encode
        x = self.pool(self.enc1(x))   # 128
        x = self.pool(self.enc2(x))   # 64
        x = self.pool(self.enc3(x))   # 32
        x = self.pool(self.enc4(x))   # 16
        # decode
        x = self.dec4(self.up(x))     # 32
        x = self.dec3(self.up(x))     # 64
        x = self.dec2(self.up(x))     # 128
        x = self.dec1(self.up(x))     # 256
        return torch.sigmoid(self.out(x))


# ──────────────────────────────────────────────────────────────────────────────
# Loss and metrics
# ──────────────────────────────────────────────────────────────────────────────

def masked_mse(
    recon:  torch.Tensor,
    target: torch.Tensor,
    mask:   torch.Tensor,
) -> torch.Tensor:
    """
    MSE over parking-lot pixels only.
      recon, target : (B, 3, H, W)
      mask          : (B, H, W) — 1 = lot, 0 = background
    """
    m3      = mask.unsqueeze(1).expand_as(recon)
    diff_sq = (recon - target) ** 2 * m3

    denom   = m3.sum(dim=(1, 2, 3)).clamp(min=1.0)
    per_img = diff_sq.sum(dim=(1, 2, 3)) / denom

    return per_img.mean()


@torch.no_grad()
def compute_per_image_errors(
    model:   nn.Module,
    dataset: LotDataset,
    device:  torch.device,
) -> dict[str, float]:
    """Run model on every sample (no aug) and return image_id → MSE."""
    model.eval()
    errors: dict[str, float] = {}

    for s in dataset.samples:
        img, mask = dataset._cache[s.image_id]

        img_t = (
            torch.from_numpy(img)
            .permute(2, 0, 1)
            .float()
            .div(255.0)
            .unsqueeze(0)
            .to(device)
        )

        mask_t = (
            torch.from_numpy((mask > 127).astype(np.float32))
            .unsqueeze(0)
            .to(device)
        )

        recon   = model(img_t)
        m3      = mask_t.unsqueeze(1).expand_as(recon)
        diff_sq = (recon - img_t) ** 2 * m3
        denom   = m3.sum().clamp(min=1.0)

        errors[s.image_id] = float(diff_sq.sum() / denom)

    return errors


# ──────────────────────────────────────────────────────────────────────────────
# Splitting
# ──────────────────────────────────────────────────────────────────────────────

def split_train_val(
    samples:  list[Sample],
    val_frac: float,
    seed:     int,
) -> tuple[list[Sample], list[Sample]]:
    """
    Image-level random split for early-stopping monitoring only.

    See module docstring for why a location-level split would actually
    hurt this pipeline at our data scale.
    """
    rng = random.Random(seed)
    shuffled = samples.copy()
    rng.shuffle(shuffled)

    n_val = max(1, int(round(len(shuffled) * val_frac)))
    return shuffled[n_val:], shuffled[:n_val]


# ──────────────────────────────────────────────────────────────────────────────
# Training
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs",   type=int,   default=150)
    parser.add_argument("--batch",    type=int,   default=8)
    parser.add_argument("--lr",       type=float, default=1e-3)
    parser.add_argument("--val-frac", type=float, default=0.10)
    parser.add_argument("--patience", type=int,   default=30,
                        help="early-stopping patience (epochs)")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 70)
    print("STAGE 4 — STEP 2: CAE TRAINING")
    print("=" * 70)
    print(f"  Device   : {device}")
    print(f"  Epochs   : {args.epochs}")
    print(f"  Batch    : {args.batch}")
    print(f"  LR       : {args.lr}")
    print(f"  Val frac : {args.val_frac}")
    print(f"  Patience : {args.patience}")
    print()

    samples = collect_samples()

    if not samples:
        print(f"[ERROR] No usable TIF/mask pairs found under {REG_DIR}")
        sys.exit(1)

    print(f"  Total samples   : {len(samples)}")
    print(f"  Total locations : {len(set(s.location for s in samples))}")

    train_samples, val_samples = split_train_val(
        samples=samples,
        val_frac=args.val_frac,
        seed=SEED,
    )

    print(f"  Split → train={len(train_samples)}  val={len(val_samples)}")
    print()

    train_ds = LotDataset(train_samples, augment=True)
    val_ds   = LotDataset(val_samples,   augment=False)
    full_ds  = LotDataset(samples,       augment=False)   # for final per-image pass

    train_dl = DataLoader(
        train_ds,
        batch_size  = args.batch,
        shuffle     = True,
        num_workers = 0,
        drop_last   = False,
    )

    val_dl = DataLoader(
        val_ds,
        batch_size  = args.batch,
        shuffle     = False,
        num_workers = 0,
    )

    model    = CAE().to(device)
    n_params = sum(p.numel() for p in model.parameters())

    print(f"  Model: CAE ({n_params:,} parameters)")

    optim = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optim,
        mode     = "min",
        factor   = 0.5,
        patience = 10,
    )

    best_val   = float("inf")
    best_epoch = -1
    bad_epochs = 0

    history = {"train": [], "val": [], "lr": []}

    print("\n" + "=" * 70)
    print(f"{'epoch':>5}  {'train':>10}  {'val':>10}  {'lr':>10}  note")
    print("-" * 70)

    for epoch in range(1, args.epochs + 1):
        # ── train ──
        model.train()
        train_losses = []

        for batch in train_dl:
            img  = batch["image"].to(device)
            mask = batch["mask"].to(device)

            recon = model(img)
            loss  = masked_mse(recon, img, mask)

            optim.zero_grad()
            loss.backward()
            optim.step()

            train_losses.append(float(loss))

        train_loss = float(np.mean(train_losses))

        # ── val ──
        model.eval()
        val_losses = []

        with torch.no_grad():
            for batch in val_dl:
                img  = batch["image"].to(device)
                mask = batch["mask"].to(device)

                recon = model(img)
                val_losses.append(float(masked_mse(recon, img, mask)))

        val_loss = float(np.mean(val_losses))

        sched.step(val_loss)
        cur_lr = optim.param_groups[0]["lr"]

        history["train"].append(train_loss)
        history["val"].append(val_loss)
        history["lr"].append(cur_lr)

        note = ""

        if val_loss < best_val:
            best_val   = val_loss
            best_epoch = epoch
            bad_epochs = 0
            torch.save(model.state_dict(), OUT_DIR / "cae_best.pt")
            note = "← best"
        else:
            bad_epochs += 1

        if epoch == 1 or epoch % 5 == 0 or note:
            print(
                f"{epoch:>5}  {train_loss:>10.6f}  "
                f"{val_loss:>10.6f}  {cur_lr:>10.2e}  {note}"
            )

        if bad_epochs >= args.patience:
            print(f"\n  Early stop — no val improvement in {args.patience} epochs.")
            break

    print("-" * 70)
    print(f"  Best val loss : {best_val:.6f}  (epoch {best_epoch})")

    with open(OUT_DIR / "cae_history.json", "w") as f:
        json.dump(history, f, indent=2)

    # ── per-image reconstruction error (load best weights) ──
    print("\n  Computing per-image reconstruction errors with best weights …")
    model.load_state_dict(torch.load(
        OUT_DIR / "cae_best.pt", map_location=device, weights_only=True,
    ))
    errors = compute_per_image_errors(model, full_ds, device)

    train_ids = {s.image_id for s in train_samples}

    csv_path = OUT_DIR / "cae_recon_error.csv"

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_id", "location", "year", "split", "recon_error"])

        for s in samples:
            split = "train" if s.image_id in train_ids else "val"
            writer.writerow([
                s.image_id,
                s.location,
                s.year,
                split,
                f"{errors[s.image_id]:.8f}",
            ])

    err_vals = np.array(list(errors.values()))

    print(f"  → {csv_path.relative_to(ROOT)}  ({len(errors)} rows)")
    print(f"     mean : {err_vals.mean():.6f}")
    print(f"     std  : {err_vals.std():.6f}")
    print(f"     min  : {err_vals.min():.6f}")
    print(f"     max  : {err_vals.max():.6f}")

    # ── summary ──
    summary = {
        "config": {
            "img_size": IMG_SIZE,
            "epochs":   args.epochs,
            "batch":    args.batch,
            "lr":       args.lr,
            "val_frac": args.val_frac,
            "patience": args.patience,
            "seed":     SEED,
            "n_params": n_params,
        },
        "data": {
            "n_total":           len(samples),
            "n_train":           len(train_samples),
            "n_val":             len(val_samples),
            "n_locations_total": len(set(s.location for s in samples)),
        },
        "training": {
            "best_val_loss": best_val,
            "best_epoch":    best_epoch,
            "epochs_run":    len(history["train"]),
        },
        "recon_error": {
            "mean": float(err_vals.mean()),
            "std":  float(err_vals.std()),
            "min":  float(err_vals.min()),
            "max":  float(err_vals.max()),
        },
    }

    with open(OUT_DIR / "cae_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)
    print(f"  Best weights : {OUT_DIR / 'cae_best.pt'}")
    print(f"  History      : {OUT_DIR / 'cae_history.json'}")
    print(f"  Per-image    : {csv_path}")
    print(f"  Summary      : {OUT_DIR / 'cae_summary.json'}")
    print("\nNext: stage4_signal.py")


if __name__ == "__main__":
    main()