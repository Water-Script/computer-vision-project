"""Per-patient 3D evaluation of a trained 2D U-Net, following the BraTS protocol.

`test.py` pools every pixel of every test slice into one Dice score. Published
BraTS results instead stack each patient's slices back into a 3D volume, score
every patient separately, and report the mean over patients. This script does
the latter, so our numbers can be compared fairly with the literature.

For each test patient and each tumour region (WT, TC, ET) it computes:
  * Dice similarity coefficient
  * 95th-percentile Hausdorff distance (HD95, in mm; BraTS voxels are 1 mm^3)
  * Sensitivity (recall) and specificity

Edge cases follow the BraTS challenge convention:
  * region absent in both ground truth and prediction -> Dice = 1, HD95 = 0
  * region absent in only one of them                 -> Dice = 0, HD95 = 373.13 mm
    (373.13 mm is the diagonal of the 240 x 240 x 155 volume, the worst possible distance)

Outputs (in --out-dir):
  per_patient_metrics.csv   one row per patient
  per_patient_summary.txt   mean / std / median per metric, plus pooled Dice for cross-checking test.py
  per_patient_dice.png/.pdf box plot of per-patient Dice per region

Usage (from the repository root):
    python -m src.scripts.evaluate_per_patient \
        --split results/split.json --checkpoint checkpoints/unet_best.pt
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy
import pandas
import torch
from scipy import ndimage
from torch.utils.data import DataLoader

from src.models.unet import UNet
from src.scripts.evaluation import REGION_NAMES
from src.scripts.split_data import BraTSSliceDataset, find_dataset_files, load_split, to_class_index

# HD95 assigned when a region exists in only one of prediction / ground truth (BraTS convention).
HD95_MISSING_PENALTY = 373.13
SLICE_NAME = re.compile(r"volume_(\d+)_slice_(\d+)\.h5$")


# ---------------------------------------------------------------------------
# Label handling
# ---------------------------------------------------------------------------
def class_map_to_regions(class_map: numpy.ndarray) -> dict[str, numpy.ndarray]:
    """Convert a class-index volume to the three nested BraTS evaluation regions.

    Class indices match `to_class_index`: 0 background, 1 necrotic core,
    2 edema, 3 enhancing tumour.
      WT (whole tumour) = necrotic + edema + enhancing
      TC (tumour core)  = necrotic + enhancing
      ET (enhancing)    = enhancing
    """
    return {
        "WT": class_map > 0,
        "TC": (class_map == 1) | (class_map == 3),
        "ET": class_map == 3,
    }


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def dice_score(prediction: numpy.ndarray, target: numpy.ndarray) -> float:
    """Dice = 2|P n G| / (|P| + |G|); 1.0 when both masks are empty."""
    total = prediction.sum() + target.sum()
    if total == 0:
        return 1.0
    return float(2.0 * numpy.logical_and(prediction, target).sum() / total)


def _surface(mask: numpy.ndarray) -> numpy.ndarray:
    """Boundary voxels of a binary mask (the mask minus its erosion)."""
    eroded = ndimage.binary_erosion(mask, structure=ndimage.generate_binary_structure(mask.ndim, 1))
    return mask & ~eroded


def hd95(prediction: numpy.ndarray, target: numpy.ndarray) -> float:
    """95th-percentile symmetric Hausdorff distance between mask surfaces (voxel units = mm).

    Same definition as medpy.metric.hd95: distances from each surface voxel of one
    mask to the nearest surface voxel of the other, in both directions, pooled,
    then the 95th percentile is taken.
    """
    if not prediction.any() and not target.any():
        return 0.0
    if not prediction.any() or not target.any():
        return HD95_MISSING_PENALTY

    prediction_surface = _surface(prediction)
    target_surface = _surface(target)
    # Distance transform of the complement gives, at every voxel, the distance to the nearest surface voxel.
    distance_to_target = ndimage.distance_transform_edt(~target_surface)
    distance_to_prediction = ndimage.distance_transform_edt(~prediction_surface)
    distances = numpy.concatenate(
        [distance_to_target[prediction_surface], distance_to_prediction[target_surface]]
    )
    return float(numpy.percentile(distances, 95))


def sensitivity_specificity(prediction: numpy.ndarray, target: numpy.ndarray) -> tuple[float, float]:
    """Sensitivity = TP / (TP + FN); specificity = TN / (TN + FP), over the whole volume.

    Sensitivity is NaN when the region is absent from the ground truth (undefined).
    """
    true_positive = numpy.logical_and(prediction, target).sum()
    false_negative = numpy.logical_and(~prediction, target).sum()
    false_positive = numpy.logical_and(prediction, ~target).sum()
    true_negative = numpy.logical_and(~prediction, ~target).sum()
    sensitivity = true_positive / (true_positive + false_negative) if target.any() else numpy.nan
    specificity = true_negative / (true_negative + false_positive)
    return float(sensitivity), float(specificity)


def score_patient(volume_id: int, prediction: numpy.ndarray, target: numpy.ndarray) -> dict[str, float]:
    """All metrics for one patient, given (slices, H, W) class-index volumes."""
    row: dict[str, float] = {"volume": volume_id, "num_slices": prediction.shape[0]}
    predicted_regions = class_map_to_regions(prediction)
    target_regions = class_map_to_regions(target)
    for region in REGION_NAMES:
        predicted, actual = predicted_regions[region], target_regions[region]
        sensitivity, specificity = sensitivity_specificity(predicted, actual)
        row[f"{region}_dice"] = dice_score(predicted, actual)
        row[f"{region}_hd95"] = hd95(predicted, actual)
        row[f"{region}_sensitivity"] = sensitivity
        row[f"{region}_specificity"] = specificity
        # Raw counts let us recompute the pooled (test.py-style) Dice for a cross-check.
        row[f"{region}_intersection"] = int(numpy.logical_and(predicted, actual).sum())
        row[f"{region}_denominator"] = int(predicted.sum() + actual.sum())
        row[f"{region}_target_voxels"] = int(actual.sum())
    row["mean_dice"] = float(numpy.mean([row[f"{region}_dice"] for region in REGION_NAMES]))
    return row


# ---------------------------------------------------------------------------
# Inference: run the model slice by slice and regroup slices into patient volumes
# ---------------------------------------------------------------------------
def predict_volumes(model: UNet, dataset: BraTSSliceDataset, loader: DataLoader, device: torch.device):
    """Yield (volume_id, predicted_volume, target_volume) one patient at a time.

    The dataset is sorted by (volume, slice) and the loader does not shuffle, so all
    slices of a patient arrive consecutively and in order. Each patient is scored as
    soon as its last slice arrives, so only one volume is held in memory at a time.
    """
    slice_volume_ids = [int(SLICE_NAME.search(path.name).group(1)) for path in dataset.paths]
    current_id, predictions, targets = None, [], []
    position = 0

    model.eval()
    with torch.inference_mode():
        for batch in loader:
            images = batch["image"].to(device, non_blocking=True)
            batch_predictions = model(images).argmax(dim=1).cpu().numpy().astype(numpy.uint8)
            batch_targets = to_class_index(batch["mask"]).numpy().astype(numpy.uint8)

            for prediction, target in zip(batch_predictions, batch_targets):
                volume_id = slice_volume_ids[position]
                position += 1
                if current_id is not None and volume_id != current_id:
                    yield current_id, numpy.stack(predictions), numpy.stack(targets)
                    predictions, targets = [], []
                current_id = volume_id
                predictions.append(prediction)
                targets.append(target)

    if current_id is not None:
        yield current_id, numpy.stack(predictions), numpy.stack(targets)


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def summarize(results: pandas.DataFrame) -> str:
    """Text summary: mean +/- std and median of each metric over patients, plus pooled Dice."""
    lines = [f"Per-patient evaluation on {len(results)} test patients", ""]
    lines.append(f"{'Metric':<22}{'WT':>24}{'TC':>24}{'ET':>24}")
    for metric, label in (
        ("dice", "Dice"),
        ("hd95", "HD95 (mm)"),
        ("sensitivity", "Sensitivity"),
        ("specificity", "Specificity"),
    ):
        cells = []
        for region in REGION_NAMES:
            values = results[f"{region}_{metric}"].dropna()
            cells.append(f"{values.mean():.3f} +/- {values.std():.3f}")
        lines.append(f"{label + ' mean+/-std':<22}" + "".join(f"{cell:>24}" for cell in cells))
        medians = [f"{results[f'{region}_{metric}'].dropna().median():.4f}" for region in REGION_NAMES]
        lines.append(f"{label + ' median':<22}" + "".join(f"{cell:>24}" for cell in medians))
    lines.append("")
    lines.append(f"Mean Dice over regions and patients: {results['mean_dice'].mean():.4f}")

    # Pooled Dice: every voxel of every patient counted together, which is what test.py reports.
    pooled = [
        2 * results[f"{region}_intersection"].sum() / results[f"{region}_denominator"].sum()
        for region in REGION_NAMES
    ]
    lines.append(
        "Pooled Dice (should match test.py): "
        + ", ".join(f"{region}={score:.4f}" for region, score in zip(REGION_NAMES, pooled))
    )
    missing = {region: int((results[f"{region}_target_voxels"] == 0).sum()) for region in REGION_NAMES}
    lines.append(f"Patients with no ground-truth voxels for a region: {missing}")
    return "\n".join(lines)


def plot_dice_distribution(results: pandas.DataFrame, out_stem: Path) -> None:
    """Box plot of per-patient Dice per region with individual patients overlaid."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"WT": "#257de0", "TC": "#f47230", "ET": "#00b894"}
    figure, axis = plt.subplots(figsize=(4.5, 3.4))
    data = [results[f"{region}_dice"].to_numpy() for region in REGION_NAMES]
    boxes = axis.boxplot(data, widths=0.5, showfliers=False, patch_artist=True)
    for patch, region in zip(boxes["boxes"], REGION_NAMES):
        patch.set(facecolor="none", edgecolor="#2b2b2b", linewidth=1)
    for median in boxes["medians"]:
        median.set(color="#2b2b2b", linewidth=2)
    # Jittered dots: one per patient, so outliers (failure cases) stay visible.
    rng = numpy.random.default_rng(0)
    for index, (region, values) in enumerate(zip(REGION_NAMES, data), start=1):
        jitter = rng.uniform(-0.12, 0.12, size=len(values))
        axis.scatter(index + jitter, values, s=14, color=colors[region], alpha=0.8, zorder=3)
    axis.set_xticks(range(1, len(REGION_NAMES) + 1), REGION_NAMES)
    axis.set_ylabel("Per-patient Dice", fontsize=9)
    axis.set_ylim(0, 1.02)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    axis.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    axis.set_axisbelow(True)
    figure.tight_layout()
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf"):
        figure.savefig(out_stem.with_suffix(suffix), dpi=200, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    """Parse arguments, predict every test patient, and write the CSV, summary and box plot."""
    parser = argparse.ArgumentParser(description="Per-patient 3D Dice / HD95 evaluation on the BraTS test split.")
    parser.add_argument("--data-root", type=Path, default=Path("data/brats2020"))
    parser.add_argument("--split", type=Path, default=Path("results/split.json"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/unet_best.pt"))
    parser.add_argument("--subset", choices=("test", "val"), default="test")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    metadata_csv, h5_dir = find_dataset_files(args.data_root)
    split = load_split(args.split)

    # Keep every slice (empty_keep_frac=1.0, no augmentation) so each volume is complete.
    dataset = BraTSSliceDataset(h5_dir, metadata_csv, split[args.subset])
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model = UNet(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"Loaded checkpoint from epoch {checkpoint.get('epoch')} on {device}; {len(dataset)} slices")

    rows = []
    for volume_id, prediction, target in predict_volumes(model, dataset, loader, device):
        row = score_patient(volume_id, prediction, target)
        rows.append(row)
        print(
            f"volume {volume_id:>3}: "
            + " ".join(f"{region}={row[f'{region}_dice']:.3f}" for region in REGION_NAMES)
        )

    results = pandas.DataFrame(rows).sort_values("volume")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out_dir / "per_patient_metrics.csv", index=False)
    summary = summarize(results)
    (args.out_dir / "per_patient_summary.txt").write_text(summary + "\n")
    plot_dice_distribution(results, args.out_dir / "figures" / "per_patient_dice")
    print()
    print(summary)


if __name__ == "__main__":
    main()
