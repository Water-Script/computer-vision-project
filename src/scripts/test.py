from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.models.unet import UNet
from src.scripts.evaluation import REGION_NAMES, calculate_dice, tumor_dice_counts
from src.scripts.split_data import BraTSSliceDataset, find_dataset_files, load_split


def main() -> None:
    parser = argparse.ArgumentParser(description = "Evaluate a trained 2D U-Net on the BraTS test split.")
    parser.add_argument("--data-root", type = Path, default = Path("data/brats2020"))
    parser.add_argument("--split", type = Path, default = Path("split.json"))
    parser.add_argument("--checkpoint", type = Path, default = Path("checkpoints/unet_best.pt"))
    parser.add_argument("--batch-size", type = int, default = 4)
    parser.add_argument("--num-workers", type = int, default = 0)
    args = parser.parse_args()

    if not args.split.is_file():
        raise FileNotFoundError(f"Split file not found: {args.split}. Run src/scripts/split_data.py first.")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}. Run src/scripts/train.py first.")

    metadata_csv, h5_dir = find_dataset_files(args.data_root)
    split = load_split(args.split)
    test_dataset = BraTSSliceDataset(h5_dir, metadata_csv, split["test"])
    if not len(test_dataset):
        raise RuntimeError("Test split contains no slices.")
    test_loader = DataLoader(
        test_dataset,
        batch_size = args.batch_size,
        shuffle = False,
        num_workers = args.num_workers,
        pin_memory = torch.cuda.is_available(),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location = device)
    model = UNet(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    intersection = torch.zeros(3, device = device)
    denominator = torch.zeros(3, device = device)
    with torch.inference_mode():
        for batch in test_loader:
            images = batch["image"].to(device, non_blocking = True)
            masks = batch["mask"].to(device, non_blocking = True)
            predictions = model(images).argmax(dim = 1)
            batch_intersection, batch_denominator = tumor_dice_counts(predictions, masks)
            intersection += batch_intersection
            denominator += batch_denominator

    scores, mean_dice = calculate_dice(intersection, denominator)
    if all(score is None for score in scores):
        print("Test Dice is undefined: the test split contains no tumor pixels.")
        return
    for name, score in zip(REGION_NAMES, scores):
        if score is not None:
            print(f"{name} Dice: {score:.4f}")
        else:
            print(f"{name} Dice: N/A (no target or predicted pixels)")
    print(f"Mean Dice: {mean_dice:.4f}")


if __name__ == "__main__":
    main()
