from __future__ import annotations

import torch
from torch.nn import functional

from src.scripts.split_data import to_regions

REGION_NAMES = ("WT", "TC", "ET")


def tumor_dice_counts(prediction: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    predicted_classes = functional.one_hot(prediction, num_classes = 4)[..., 1:].permute(0, 3, 1, 2).float()
    target_regions = to_regions(target)
    predicted_regions = to_regions(predicted_classes)
    intersection = (predicted_regions * target_regions).sum(dim = (0, 2, 3))
    denominator = predicted_regions.sum(dim = (0, 2, 3)) + target_regions.sum(dim = (0, 2, 3))
    return intersection, denominator


def calculate_dice(
    intersection: torch.Tensor,
    denominator: torch.Tensor,
) -> tuple[list[float | None], float]:
    scores = [
        float((2 * intersection[index] / denominator[index]).item()) if denominator[index] > 0 else None
        for index in range(len(REGION_NAMES))
    ]
    present_scores = [score for score in scores if score is not None]
    mean_dice = sum(present_scores) / len(present_scores) if present_scores else 0.0
    return scores, mean_dice
