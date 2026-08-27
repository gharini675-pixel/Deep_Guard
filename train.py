"""
DeepGuard AI — Training Script
================================
Model  : EfficientNet-B0 (pretrained on ImageNet, fine-tuned for binary deepfake detection)
Dataset: FaceForensics++ — https://github.com/ondyari/FaceForensics

Dataset folder structure expected
----------------------------------
data/
  train/
    real/       ← frames labelled "pristine"
    fake/       ← frames labelled "manipulated" (all compression levels merged)
  val/
    real/
    fake/

Quick start
-----------
1. Download FaceForensics++ frames (use their download script) into data/
2. pip install -r requirements.txt
3. python train.py --epochs 15 --batch-size 32

The trained weights are saved as  backend/model.pth
and the backend will load them automatically on next start.
"""

import argparse
import os
import time
import logging

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import build_model, MODEL_PATH

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGE_SIZE = 224
NUM_CLASSES = 2


# ── Data transforms ───────────────────────────────────────────────────────────

def get_transforms(augment: bool = True):
    """Return train/val torchvision transform pipelines."""
    base = [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ]
    if augment:
        aug = [
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        ]
        return transforms.Compose(aug + base)
    return transforms.Compose(base)


# ── Dataset helpers ───────────────────────────────────────────────────────────

def build_dataloaders(data_dir: str, batch_size: int, num_workers: int = 4):
    train_dir = os.path.join(data_dir, "train")
    val_dir   = os.path.join(data_dir, "val")

    if not os.path.isdir(train_dir):
        raise FileNotFoundError(
            f"Training directory not found: {train_dir}\n"
            "Please download FaceForensics++ data and place it under data/train and data/val."
        )

    train_ds = datasets.ImageFolder(train_dir, transform=get_transforms(augment=True))
    val_ds   = datasets.ImageFolder(val_dir,   transform=get_transforms(augment=False))

    logger.info(
        "Dataset → train: %d samples | val: %d samples | classes: %s",
        len(train_ds), len(val_ds), train_ds.classes,
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    return train_loader, val_loader, train_ds.classes


# ── Training loop ─────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, criterion, optimizer, epoch):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (inputs, labels) in enumerate(loader, 1):
        inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += inputs.size(0)

        if batch_idx % 20 == 0 or batch_idx == len(loader):
            logger.info(
                "  Epoch %d  [%d/%d]  loss=%.4f  acc=%.2f%%",
                epoch, batch_idx, len(loader),
                running_loss / total,
                100.0 * correct / total,
            )

    return running_loss / total, 100.0 * correct / total


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in loader:
        inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += inputs.size(0)

    return running_loss / total, 100.0 * correct / total


# ── Main ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Train DeepGuard EfficientNet-B0 deepfake detector")
    p.add_argument("--data-dir",   default=DATA_DIR,  help="Root data directory")
    p.add_argument("--epochs",     type=int, default=15)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr",         type=float, default=1e-4)
    p.add_argument("--workers",    type=int, default=4, help="DataLoader num_workers")
    p.add_argument("--resume",     default="",         help="Path to checkpoint to resume from")
    return p.parse_args()


def main():
    args = parse_args()
    logger.info("🚀  DeepGuard Training")
    logger.info("   Device  : %s", DEVICE)
    logger.info("   Epochs  : %d", args.epochs)
    logger.info("   Batch   : %d", args.batch_size)
    logger.info("   LR      : %g", args.lr)

    # ── Data ──────────────────────────────────────────────────────────────────
    train_loader, val_loader, classes = build_dataloaders(
        args.data_dir, args.batch_size, args.workers
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    # Use ImageNet pre-trained weights for better transfer learning
    from torchvision import models as tvm
    model = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.DEFAULT)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3, inplace=True),
        nn.Linear(in_features, NUM_CLASSES),
    )
    model = model.to(DEVICE)

    if args.resume:
        logger.info("Resuming from %s", args.resume)
        model.load_state_dict(torch.load(args.resume, map_location=DEVICE))

    # ── Optimiser & schedule ──────────────────────────────────────────────────
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

    # ── Training ──────────────────────────────────────────────────────────────
    best_val_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, epoch)
        val_loss, val_acc     = evaluate(model, val_loader, criterion)
        scheduler.step()

        elapsed = time.time() - t0
        logger.info(
            "Epoch %d/%d  train_loss=%.4f  train_acc=%.2f%%  "
            "val_loss=%.4f  val_acc=%.2f%%  (%.1fs)",
            epoch, args.epochs, train_loss, train_acc, val_loss, val_acc, elapsed,
        )

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), MODEL_PATH)
            logger.info("  💾  New best model saved → %s  (val_acc=%.2f%%)", MODEL_PATH, val_acc)

    logger.info("✅  Training complete. Best val accuracy: %.2f%%", best_val_acc)
    logger.info("   Weights saved at: %s", MODEL_PATH)


if __name__ == "__main__":
    main()
