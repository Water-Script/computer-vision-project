from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy
import torch
from torch.nn import functional
from torch.utils.data import DataLoader

from src.models.unet import UNet
from src.scripts.evaluation import REGION_NAMES, calculate_dice, tumor_dice_counts
from src.scripts.split_data import BraTSSliceDataset, find_dataset_files, load_split, to_class_index


def set_seed(seed: int) -> None:
    random.seed(seed)
    numpy.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    probabilities = logits.softmax(dim = 1)[:, 1:]
    one_hot = functional.one_hot(target, num_classes = 4).permute(0, 3, 1, 2).float()[:, 1:]
    intersection = (probabilities * one_hot).sum(dim = (0, 2, 3))
    denominator = probabilities.sum(dim = (0, 2, 3)) + one_hot.sum(dim = (0, 2, 3))
    return 1 - ((2 * intersection + 1e-6) / (denominator + 1e-6)).mean()


def run_validation(
    model: UNet,
    loader: DataLoader,
    device: torch.device,
) -> tuple[float, list[float | None]]:
    model.eval()
    intersection = torch.zeros(3, device = device)
    denominator = torch.zeros(3, device = device)
    with torch.inference_mode():
        for batch in loader:
            images = batch["image"].to(device, non_blocking = True)
            masks = batch["mask"].to(device, non_blocking = True)
            predictions = model(images).argmax(dim = 1)
            batch_intersection, batch_denominator = tumor_dice_counts(predictions, masks)
            intersection += batch_intersection
            denominator += batch_denominator
    scores, mean_dice = calculate_dice(intersection, denominator)
    return mean_dice, scores


def main() -> None:
    parser = argparse.ArgumentParser(description = "Train a 2D U-Net on BraTS slices.")
    parser.add_argument("--data-root", type = Path, default = Path("data/brats2020"))
    parser.add_argument("--split", type = Path, default = Path("split.json"))
    parser.add_argument("--checkpoint", type = Path, default = Path("checkpoints/unet_best.pt"))
    parser.add_argument("--epochs", type = int, default = 30)
    parser.add_argument("--batch-size", type = int, default = 4)
    parser.add_argument("--learning-rate", type = float, default = 1e-3)
    parser.add_argument("--num-workers", type = int, default = 0)
    parser.add_argument("--seed", type = int, default = 42)
    args = parser.parse_args()

    set_seed(args.seed)
    if not args.split.is_file():
        raise FileNotFoundError(f"Split file not found: {args.split}. Run src/scripts/split_data.py first.")
    metadata_csv, h5_dir = find_dataset_files(args.data_root)
    split = load_split(args.split)

    train_dataset = BraTSSliceDataset(h5_dir, metadata_csv, split["train"], empty_keep_frac = 0.1, augment = True, seed = args.seed)
    val_dataset = BraTSSliceDataset(h5_dir, metadata_csv, split["val"])
    if not len(train_dataset) or not len(val_dataset):
        raise RuntimeError("Training and validation splits must both contain slices.")

    train_loader = DataLoader(
        train_dataset,
        batch_size = args.batch_size,
        shuffle = True,
        num_workers = args.num_workers,
        pin_memory = torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size = args.batch_size,
        shuffle = False,
        num_workers = args.num_workers,
        pin_memory = torch.cuda.is_available(),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_config = {"in_channels": 4, "out_channels": 4, "base_channels": 32}
    model = UNet(**model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr = args.learning_rate)
    best_val_dice = -1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            images = batch["image"].to(device, non_blocking = True)
            targets = to_class_index(batch["mask"].to(device, non_blocking = True)).long()
            optimizer.zero_grad(set_to_none = True)
            logits = model(images)
            loss = functional.cross_entropy(logits, targets) + dice_loss(logits, targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        val_dice, region_scores = run_validation(model, val_loader, device)
        if all(score is None for score in region_scores):
            raise RuntimeError("Validation split contains no tumor pixels; cannot select a checkpoint by Dice.")
        score_text = ", ".join(
            f"{name}={score:.4f}" if score is not None else f"{name}=N/A"
            for name, score in zip(REGION_NAMES, region_scores)
        )
        print(
            f"Epoch {epoch:03d}/{args.epochs} "
            f"train_loss={total_loss / len(train_loader):.4f} "
            f"val_mean_dice={val_dice:.4f} ({score_text})"
        )

        if val_dice > best_val_dice:
            best_val_dice = val_dice
            args.checkpoint.parent.mkdir(parents = True, exist_ok = True)
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": model_config,
                    "epoch": epoch,
                    "val_mean_dice": val_dice,
                },
                args.checkpoint,
            )
            print(f"Saved best checkpoint to {args.checkpoint}")


if __name__ == "__main__":
    main()
