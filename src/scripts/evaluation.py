"""Dice score helpers shared by train.py (validation) and test.py.

Dice is computed for the three standard BraTS regions (WT, TC, ET) and is
"pooled": intersections and denominators are summed over every pixel of every
slice before dividing, so one score is produced per region for a whole split.
(For the per-patient protocol used in the literature, see evaluate_per_patient.py.)
"""
from __future__ import annotations

import torch
from torch.nn import functional

from src.scripts.split_data import to_regions

# Evaluation regions in the order used everywhere in the project.
REGION_NAMES = ("WT", "TC", "ET")


def tumor_dice_counts(prediction: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Dice numerator/denominator terms for one batch, per region.

    Args:
        prediction: (N, H, W) predicted class indices (0 background, 1-3 tumour labels).
        target: (N, 3, H, W) one-hot ground-truth tumour mask.

    Returns:
        (intersection, denominator), each of shape (3,) for WT, TC, ET, where
        intersection = |P n G| and denominator = |P| + |G|. Callers sum these over
        batches and then call `calculate_dice`.
    """
    # Class indices -> one-hot (N, H, W, 4); drop background and move channels first -> (N, 3, H, W).
    predicted_classes = functional.one_hot(prediction, num_classes = 4)[..., 1:].permute(0, 3, 1, 2).float()
    # Merge labels into the nested regions WT / TC / ET for both prediction and ground truth.
    target_regions = to_regions(target)
    predicted_regions = to_regions(predicted_classes)
    # Sum over batch and spatial dims, leaving one value per region.
    intersection = (predicted_regions * target_regions).sum(dim = (0, 2, 3))
    denominator = predicted_regions.sum(dim = (0, 2, 3)) + target_regions.sum(dim = (0, 2, 3))
    return intersection, denominator


def calculate_dice(
    intersection: torch.Tensor,
    denominator: torch.Tensor,
) -> tuple[list[float | None], float]:
    """Turn accumulated counts into Dice = 2|P n G| / (|P| + |G|) per region.

    Args:
        intersection: (3,) summed intersections for WT, TC, ET.
        denominator: (3,) summed |P| + |G| for WT, TC, ET.

    Returns:
        (scores, mean_dice): `scores` has one Dice per region, or None when the
        region is absent from both prediction and ground truth (Dice undefined);
        `mean_dice` is the average over the defined scores (0.0 if none are).
    """
    scores = [
        float((2 * intersection[index] / denominator[index]).item()) if denominator[index] > 0 else None
        for index in range(len(REGION_NAMES))
    ]
    # Average only the regions that have a defined score.
    present_scores = [score for score in scores if score is not None]
    mean_dice = sum(present_scores) / len(present_scores) if present_scores else 0.0
    return scores, mean_dice
