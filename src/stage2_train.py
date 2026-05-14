#!/usr/bin/env python3
"""
Stage 2 — Step 3: U-Net training & full-dataset inference
==========================================================
Trains a U-Net (ResNet-18 encoder, ImageNet weights) on the 25
manually annotated parking-lot masks, then runs inference on all
registered NAIP images to produce binary parking-lot masks.

Usage:
    conda activate satsignal
    python src/stage2_train.py

Outputs:
    models/unet/best_unet.pth           ← best checkpoint (lowest val loss)
    models/unet/training_curves.png     ← loss + mIoU curves
    models/unet/verification_samples.png← 5-image visual check
    data/masks/<stem>_mask.png          ← binary masks (one per registered image)

Kept for academic reporting purposes only — see stage2_propagate_masks.py.
"""

# ── DEPRECATED ─────────────────────────────────────────────────────────────────
# This script trained the U-Net segmentation model and is kept for academic
# reporting purposes only.  The operational pipeline now uses mask propagation:
#
#   python src/stage2_propagate_masks.py
#
# Do NOT run this script as part of the active pipeline.
# ───────────────────────────────────────────────────────────────────────────────

import random
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

import albumentations as A
from albumentations.pytorch import ToTensorV2
import segmentation_models_pytorch as smp

# ── reproducibility ────────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

# ── paths ──────────────────────────────────────────────────────────────────────
ROOT       = Path(__file__).resolve().parents[1]
IMG_DIR    = ROOT / "data" / "to_annotate"     # 25 PNGs
MASK_DIR   = ROOT / "data" / "annotations"     # 25 binary masks
REG_DIR    = ROOT / "data" / "registered_naip" # registered GeoTIFFs for inference
OUT_MASK   = ROOT / "data" / "masks"           # predicted masks (one per registered image)
MODEL_DIR  = ROOT / "models" / "unet"

BEST_CKPT  = MODEL_DIR / "best_unet.pth"
CURVES_PNG = MODEL_DIR / "training_curves.png"
VERIF_PNG  = MODEL_DIR / "verification_samples.png"

# ── hyper-parameters ───────────────────────────────────────────────────────────
IMG_SIZE    = 512
BATCH_SIZE  = 4
MAX_EPOCHS  = 150
LR          = 1e-4
VAL_FRAC    = 0.20          # 5 of 25 for validation
EARLY_STOP  = 20            # patience epochs
LR_PATIENCE = 5
LR_FACTOR   = 0.5
THRESHOLD   = 0.5           # sigmoid threshold for binary mask

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── loss ───────────────────────────────────────────────────────────────────────

class DiceLoss(nn.Module):
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs   = torch.sigmoid(logits)
        flat_p  = probs.view(-1)
        flat_t  = targets.view(-1).float()
        inter   = (flat_p * flat_t).sum()
        return 1.0 - (2.0 * inter + self.smooth) / (flat_p.sum() + flat_t.sum() + self.smooth)


class CombinedLoss(nn.Module):
    """0.5 * BCEWithLogitsLoss + 0.5 * DiceLoss"""
    def __init__(self):
        super().__init__()
        self.bce  = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return 0.5 * self.bce(logits, targets) + 0.5 * self.dice(logits, targets)


# ── dataset ────────────────────────────────────────────────────────────────────

class ParkingLotDataset(Dataset):
    def __init__(
        self,
        img_paths:  list[Path],
        mask_paths: list[Path],
        transform:  A.Compose | None = None,
    ):
        self.img_paths  = img_paths
        self.mask_paths = mask_paths
        self.transform  = transform

    def __len__(self) -> int:
        return len(self.img_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img  = np.array(Image.open(self.img_paths[idx]).convert("RGB"))
        mask = np.array(Image.open(self.mask_paths[idx]).convert("L"))

        # Resize to IMG_SIZE x IMG_SIZE
        img  = cv2.resize(img,  (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)

        # Binarise mask: any non-zero pixel → 1
        mask = (mask > 127).astype(np.uint8)

        if self.transform:
            out  = self.transform(image=img, mask=mask)
            img  = out["image"]
            mask = out["mask"]

        if not isinstance(img, torch.Tensor):
            img = torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0

        if not isinstance(mask, torch.Tensor):
            mask = torch.from_numpy(mask).unsqueeze(0).float()
        else:
            mask = mask.unsqueeze(0).float()
        return img, mask


# ── augmentation transforms ────────────────────────────────────────────────────

TRAIN_AUG = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, p=0.5),
    A.RandomScale(scale_limit=0.2, p=0.3),
    A.PadIfNeeded(min_height=IMG_SIZE, min_width=IMG_SIZE,
                  border_mode=cv2.BORDER_REFLECT),
    A.RandomCrop(height=IMG_SIZE, width=IMG_SIZE),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])

VAL_AUG = A.Compose([
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])


# ── metrics ────────────────────────────────────────────────────────────────────

def compute_miou(logits: torch.Tensor, targets: torch.Tensor) -> float:
    preds = (torch.sigmoid(logits) > THRESHOLD).float()
    inter = (preds * targets).sum().item()
    union = (preds + targets).clamp(0, 1).sum().item()
    return inter / union if union > 0 else 1.0


# ── train / eval one epoch ─────────────────────────────────────────────────────

def run_epoch(
    model:      nn.Module,
    loader:     DataLoader,
    criterion:  nn.Module,
    optimizer:  torch.optim.Optimizer | None,
    is_train:   bool,
) -> tuple[float, float]:
    model.train() if is_train else model.eval()
    total_loss, total_miou, n = 0.0, 0.0, 0

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for imgs, masks in loader:
            imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
            logits = model(imgs)
            loss   = criterion(logits, masks)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item()
            total_miou += compute_miou(logits, masks)
            n += 1

    return total_loss / n, total_miou / n


# ── data loading ───────────────────────────────────────────────────────────────

def load_pairs() -> tuple[list[Path], list[Path]]:
    """
    Match image PNGs in data/to_annotate/ with mask PNGs in
    data/annotations/ by shared location key prefix (e.g. 01_Issaquah_WA).
    Returns (img_paths, mask_paths) in consistent order.
    """
    img_files  = {p.stem: p for p in IMG_DIR.glob("*.png")}
    mask_files = {
        p.stem.replace("_mask", ""): p
        for p in MASK_DIR.glob("*_mask.png")
    }

    common_keys = sorted(set(img_files) & set(mask_files))
    if not common_keys:
        print("[ERROR] No matching image/mask pairs found.")
        print(f"  Images  in: {IMG_DIR}")
        print(f"  Masks   in: {MASK_DIR}")
        sys.exit(1)

    imgs  = [img_files[k]  for k in common_keys]
    masks = [mask_files[k] for k in common_keys]
    return imgs, masks


# ── plot training curves ───────────────────────────────────────────────────────

def save_curves(
    train_losses: list[float],
    val_losses:   list[float],
    val_mious:    list[float],
) -> None:
    epochs = range(1, len(train_losses) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(epochs, train_losses, label="Train loss")
    ax1.plot(epochs, val_losses,   label="Val loss")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
    ax1.set_title("Combined Loss (BCE + Dice)")
    ax1.legend(); ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, val_mious, color="green", label="Val mIoU")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("mIoU")
    ax2.set_title("Validation mIoU")
    ax2.legend(); ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(CURVES_PNG, dpi=150)
    plt.close(fig)
    print(f"Training curves saved → {CURVES_PNG}")


# ── inference helpers ──────────────────────────────────────────────────────────

def infer_tif(model: nn.Module, tif_path: Path) -> np.ndarray:
    """
    Run inference on a single GeoTIFF (any size).
    Reads first 3 bands, resizes to IMG_SIZE, returns full-res binary mask.
    """
    import rasterio
    with rasterio.open(tif_path) as src:
        data = src.read()[:3]           # (3, H, W)

    h_orig, w_orig = data.shape[1], data.shape[2]
    rgb = data.transpose(1, 2, 0).astype(np.float32)   # (H, W, 3)

    # uint16 → uint8
    if rgb.max() > 255:
        for c in range(3):
            lo, hi = np.percentile(rgb[:, :, c], (1, 99))
            if hi > lo:
                rgb[:, :, c] = np.clip((rgb[:, :, c] - lo) / (hi - lo) * 255, 0, 255)
            else:
                rgb[:, :, c] = 0

    rgb_small = cv2.resize(rgb.astype(np.uint8), (IMG_SIZE, IMG_SIZE))

    # Normalize (ImageNet stats)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    tensor = torch.from_numpy(
        ((rgb_small / 255.0 - mean) / std).transpose(2, 0, 1)
    ).unsqueeze(0).float().to(DEVICE)

    with torch.no_grad():
        logit = model(tensor)
    prob = torch.sigmoid(logit).squeeze().cpu().numpy()

    # Binarise and upscale back to original resolution
    mask_small = (prob > THRESHOLD).astype(np.uint8) * 255
    mask_full  = cv2.resize(mask_small, (w_orig, h_orig), interpolation=cv2.INTER_NEAREST)
    return mask_full


def save_verification_grid(
    model:     nn.Module,
    tif_files: list[Path],
) -> None:
    """Save a 5-image grid: original | mask overlay (red, α=0.4)."""
    # Pick 5 from different locations (different id prefix)
    seen_ids: set[str] = set()
    samples: list[Path] = []
    for p in random.sample(tif_files, min(len(tif_files), 50)):
        loc_id = p.stem.split("_")[2]   # e.g. '01'
        if loc_id not in seen_ids:
            seen_ids.add(loc_id)
            samples.append(p)
        if len(samples) == 5:
            break

    import rasterio
    fig, axes = plt.subplots(len(samples), 2, figsize=(10, 4 * len(samples)))

    for i, tif_path in enumerate(samples):
        with rasterio.open(tif_path) as src:
            rgb_data = src.read()[:3].transpose(1, 2, 0)

        if rgb_data.max() > 255:
            disp = np.zeros_like(rgb_data, dtype=np.uint8)
            for c in range(3):
                lo, hi = np.percentile(rgb_data[:, :, c].astype(np.float32), (1, 99))
                if hi > lo:
                    ch = (rgb_data[:, :, c].astype(np.float32) - lo) / (hi - lo) * 255
                else:
                    ch = np.zeros_like(rgb_data[:, :, c], dtype=np.float32)
                disp[:, :, c] = np.clip(ch, 0, 255).astype(np.uint8)
        else:
            disp = rgb_data.astype(np.uint8)

        mask = infer_tif(model, tif_path)

        overlay = disp.copy().astype(np.float32)
        m = mask > 127
        overlay[m, 0] = np.clip(overlay[m, 0] * 0.6 + 255 * 0.4, 0, 255)
        overlay[m, 1] = np.clip(overlay[m, 1] * 0.6,             0, 255)
        overlay[m, 2] = np.clip(overlay[m, 2] * 0.6,             0, 255)
        overlay = overlay.astype(np.uint8)

        axes[i, 0].imshow(disp)
        axes[i, 0].set_title(tif_path.name, fontsize=7)
        axes[i, 0].axis("off")

        axes[i, 1].imshow(overlay)
        axes[i, 1].set_title("Predicted mask (red overlay)", fontsize=7)
        axes[i, 1].axis("off")

    fig.tight_layout()
    fig.savefig(VERIF_PNG, dpi=150)
    plt.close(fig)
    print(f"Verification grid saved → {VERIF_PNG}")


# ── main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUT_MASK.mkdir(parents=True, exist_ok=True)

    print(f"Device : {DEVICE}")
    if DEVICE.type == "cuda":
        print(f"GPU    : {torch.cuda.get_device_name(0)}")
    print()

    # ── load data ──────────────────────────────────────────────────────────────
    img_paths, mask_paths = load_pairs()
    n_total = len(img_paths)
    print(f"Found {n_total} annotated image/mask pair(s).")

    if n_total < 2:
        print("[ERROR] Need at least 2 annotated pairs to train.")
        sys.exit(1)

    # 80 / 20 split — deterministic shuffle then slice
    indices  = list(range(n_total))
    random.shuffle(indices)
    n_val    = max(1, round(n_total * VAL_FRAC))
    val_idx  = indices[:n_val]
    train_idx= indices[n_val:]

    train_imgs  = [img_paths[i]  for i in train_idx]
    train_masks = [mask_paths[i] for i in train_idx]
    val_imgs    = [img_paths[i]  for i in val_idx]
    val_masks   = [mask_paths[i] for i in val_idx]

    print(f"Train: {len(train_imgs)}  |  Val: {len(val_imgs)}\n")

    train_ds = ParkingLotDataset(train_imgs, train_masks, transform=TRAIN_AUG)
    val_ds   = ParkingLotDataset(val_imgs,   val_masks,   transform=VAL_AUG)

    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                      num_workers=0, pin_memory=True)
    val_dl   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                      num_workers=0, pin_memory=True)

    # ── model ──────────────────────────────────────────────────────────────────
    model = smp.Unet(
        encoder_name    = "resnet18",
        encoder_weights = "imagenet",
        in_channels     = 3,
        classes         = 1,
        activation      = None,
    ).to(DEVICE)

    criterion = CombinedLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=LR_PATIENCE, factor=LR_FACTOR
    )

    # ── training loop ──────────────────────────────────────────────────────────
    print("=" * 65)
    print(f"{'Epoch':>6} {'Train Loss':>12} {'Val Loss':>10} {'Val mIoU':>10}")
    print("=" * 65)

    train_losses, val_losses, val_mious = [], [], []
    best_val_loss   = float("inf")
    epochs_no_impro = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        tr_loss, _        = run_epoch(model, train_dl, criterion, optimizer, is_train=True)
        val_loss, val_miou= run_epoch(model, val_dl,   criterion, None,      is_train=False)

        scheduler.step(val_loss)

        train_losses.append(tr_loss)
        val_losses.append(val_loss)
        val_mious.append(val_miou)

        improved = val_loss < best_val_loss
        marker   = " ✓" if improved else ""
        print(f"{epoch:>6} {tr_loss:>12.4f} {val_loss:>10.4f} {val_miou:>10.4f}{marker}")

        if improved:
            best_val_loss   = val_loss
            epochs_no_impro = 0
            torch.save(model.state_dict(), BEST_CKPT)
        else:
            epochs_no_impro += 1
            if epochs_no_impro >= EARLY_STOP:
                print(f"\nEarly stopping triggered after {epoch} epoch(s) "
                      f"(no improvement for {EARLY_STOP} epochs).")
                break

    print("=" * 65)
    print(f"Best val loss: {best_val_loss:.4f}  →  {BEST_CKPT}\n")

    save_curves(train_losses, val_losses, val_mious)

    # ── inference on all registered images ────────────────────────────────────
    model.load_state_dict(torch.load(BEST_CKPT, map_location=DEVICE, weights_only=True))
    model.eval()

    tif_files = sorted(REG_DIR.glob("naip_*.tif"))
    if not tif_files:
        print(f"[WARN] No GeoTIFFs found in {REG_DIR} — skipping inference.")
    else:
        print(f"\nRunning inference on {len(tif_files)} registered image(s) …")
        for tif_path in tqdm(tif_files, desc="Inference", unit="img"):
            mask = infer_tif(model, tif_path)
            out_name = f"{tif_path.stem}_mask.png"
            Image.fromarray(mask).save(OUT_MASK / out_name)

        print(f"Masks saved to: {OUT_MASK}\n")
        save_verification_grid(model, tif_files)

    print("\nStage 2 complete.")


if __name__ == "__main__":
    main()
