"""Qualitative comparison figure: MRI slice vs. ground truth vs. U-Net prediction.

Picks test patients by their per-patient Dice (from `evaluate_per_patient.py`):
the best, median and worst patient by default. For each, it shows the axial
slice with the largest ground-truth tumour area as one row:

    FLAIR | T1ce | ground truth overlay | prediction overlay

Tumour labels are drawn over the FLAIR image in a fixed colour per class:
necrotic core (orange), edema (aqua), enhancing tumour (blue).

Usage (from the repository root):
    python -m src.scripts.visualize_predictions \
        --split results/split.json --checkpoint checkpoints/unet_best.pt \
        --metrics results/per_patient_metrics.csv
    # or choose patients explicitly:
    python -m src.scripts.visualize_predictions --volumes 35 92 178
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend for Colab / servers
import matplotlib.pyplot as plt
import numpy
import pandas
import torch
from matplotlib.colors import to_rgba
from matplotlib.patches import Patch

from src.models.unet import UNet
from src.scripts.evaluation import REGION_NAMES
from src.scripts.evaluate_per_patient import class_map_to_regions, dice_score
from src.scripts.split_data import (
    LABEL_COLUMNS,
    MODALITIES,
    BraTSSliceDataset,
    find_dataset_files,
    load_split,
    to_class_index,
)

# Class index (see to_class_index) -> (name, overlay colour).
LABEL_STYLE = {
    1: ("Necrotic core", "#f47230"),
    2: ("Edema", "#00b894"),
    3: ("Enhancing tumor", "#338ced"),
}
OVERLAY_ALPHA = 0.55
SLICE_NAME = re.compile(r"volume_(\d+)_slice_(\d+)\.h5$")


def select_volumes(metrics_csv: Path, count: int) -> list[tuple[int, str]]:
    """Pick `count` patients spread from best to worst mean Dice (best, median, worst for 3)."""
    metrics = pandas.read_csv(metrics_csv).sort_values("mean_dice", ascending=False).reset_index(drop=True)
    positions = numpy.linspace(0, len(metrics) - 1, num=count).round().astype(int)
    names = {0: "Best"}
    names[len(metrics) - 1] = "Worst"
    selected = []
    for position in positions:
        tag = names.get(position, "Median" if count == 3 else f"Rank {position + 1}")
        selected.append((int(metrics.loc[position, "volume"]), tag))
    return selected


def largest_tumor_slice(metadata_csv: Path, volume_id: int) -> int:
    """Slice index with the most ground-truth tumour pixels, read from the metadata CSV."""
    meta = pandas.read_csv(metadata_csv)
    meta = meta[meta["volume"] == volume_id]
    return int(meta.loc[meta[LABEL_COLUMNS].sum(axis=1).idxmax(), "slice"])


def overlay(background: numpy.ndarray, class_map: numpy.ndarray) -> numpy.ndarray:
    """Blend coloured tumour labels onto a grey-scale image; returns an RGB array."""
    low, high = numpy.percentile(background[background != 0], (1, 99)) if (background != 0).any() else (0, 1)
    grey = numpy.clip((background - low) / max(high - low, 1e-6), 0, 1)
    grey[background == 0] = 0  # outside the brain is exactly 0 after normalisation -> draw it black
    rgb = numpy.repeat(grey[..., None], 3, axis=-1)
    for class_index, (_, color) in LABEL_STYLE.items():
        region = class_map == class_index
        rgb[region] = (1 - OVERLAY_ALPHA) * rgb[region] + OVERLAY_ALPHA * numpy.array(to_rgba(color)[:3])
    return rgb


def show_grey(axis: plt.Axes, image: numpy.ndarray) -> None:
    """Display one MRI channel with robust (1st-99th percentile) contrast."""
    brain = image[image != 0]
    low, high = numpy.percentile(brain, (1, 99)) if brain.size else (0, 1)
    display = numpy.clip((image - low) / max(high - low, 1e-6), 0, 1)
    display[image == 0] = 0  # outside the brain -> black
    axis.imshow(display, cmap="gray", vmin=0, vmax=1)


def main() -> None:
    """Parse arguments, pick patients, run the model on one slice each, and save the figure."""
    parser = argparse.ArgumentParser(description="Plot ground truth vs. prediction for selected test patients.")
    parser.add_argument("--data-root", type=Path, default=Path("data/brats2020"))
    parser.add_argument("--split", type=Path, default=Path("results/split.json"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/unet_best.pt"))
    parser.add_argument("--metrics", type=Path, default=Path("results/per_patient_metrics.csv"))
    parser.add_argument("--volumes", type=int, nargs="*", help="Explicit volume IDs (overrides --metrics).")
    parser.add_argument("--count", type=int, default=3, help="Patients to show when choosing from --metrics.")
    parser.add_argument("--out", type=Path, default=Path("results/figures/qualitative"))
    args = parser.parse_args()

    metadata_csv, h5_dir = find_dataset_files(args.data_root)
    if args.volumes:
        selected = [(volume, "") for volume in args.volumes]
    else:
        if not args.metrics.is_file():
            raise FileNotFoundError(f"{args.metrics} not found. Run evaluate_per_patient.py first or pass --volumes.")
        selected = select_volumes(args.metrics, args.count)
    test_volumes = set(load_split(args.split)["test"])
    for volume, _ in selected:
        if volume not in test_volumes:
            print(f"Warning: volume {volume} is not in the test split.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model = UNet(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    flair_channel, t1ce_channel = MODALITIES.index("flair"), MODALITIES.index("t1ce")
    figure, axes = plt.subplots(len(selected), 4, figsize=(9, 2.4 * len(selected)), squeeze=False)

    for row, (volume, tag) in enumerate(selected):
        slice_index = largest_tumor_slice(metadata_csv, volume)
        dataset = BraTSSliceDataset(h5_dir, metadata_csv, [volume])
        position = next(
            i for i, path in enumerate(dataset.paths) if int(SLICE_NAME.search(path.name).group(2)) == slice_index
        )
        sample = dataset[position]
        image = sample["image"]
        target = to_class_index(sample["mask"]).numpy()
        with torch.inference_mode():
            prediction = model(image.unsqueeze(0).to(device)).argmax(dim=1)[0].cpu().numpy()

        # Dice on this single slice, shown under the prediction panel.
        predicted_regions, target_regions = class_map_to_regions(prediction), class_map_to_regions(target)
        slice_dice = "  ".join(
            f"{region} {dice_score(predicted_regions[region], target_regions[region]):.2f}"
            for region in REGION_NAMES
        )

        flair = image[flair_channel].numpy()
        show_grey(axes[row, 0], flair)
        show_grey(axes[row, 1], image[t1ce_channel].numpy())
        axes[row, 2].imshow(overlay(flair, target))
        axes[row, 3].imshow(overlay(flair, prediction))
        axes[row, 3].set_xlabel(f"Slice Dice: {slice_dice}", fontsize=7)
        label = f"vol {volume}, slice {slice_index}"
        axes[row, 0].set_ylabel(f"{tag}\n{label}" if tag else label, fontsize=8)

    for column, title in enumerate(("FLAIR", "T1ce", "Ground truth", "Prediction")):
        axes[0, column].set_title(title, fontsize=10)
    for axis in axes.flat:
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_visible(False)

    legend = [Patch(facecolor=color, label=name) for name, color in LABEL_STYLE.values()]
    figure.legend(handles=legend, loc="lower center", ncol=3, frameon=False, fontsize=8)
    # Reserve space at the bottom for the legend (relatively more when there are few rows).
    figure.tight_layout(rect=(0, 0.1 / len(selected) + 0.02, 1, 1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf"):
        figure.savefig(args.out.with_suffix(suffix), dpi=200, bbox_inches="tight")
    print(f"Saved {args.out}.png/.pdf for volumes {[volume for volume, _ in selected]}")


if __name__ == "__main__":
    main()
