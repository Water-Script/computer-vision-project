"""Data pipeline: patient-level train/val/test split and the PyTorch slice Dataset.

The Kaggle export of BraTS 2020 stores each axial slice as its own HDF5 file
(`volume_<patient>_slice_<index>.h5`) containing:
  * "image": (240, 240, 4) array of the MRI modalities FLAIR, T1, T1ce, T2
  * "mask":  (240, 240, 3) one-hot array of necrotic core, edema, enhancing tumour
A metadata CSV lists every slice with its per-label pixel counts.

This module provides:
  * split_volumes / save_split / load_split - split by patient so no patient leaks across splits
  * to_class_index / to_regions             - convert masks to class indices or BraTS regions
  * BraTSSliceDataset                        - loads, normalises and augments slices
  * find_dataset_files                       - locates the metadata CSV and slice folder

Running this file directly (`python -m src.scripts.split_data`) creates
`split.json` with a 70/15/15 split (seed 42) and prints sanity checks.
"""
from __future__ import annotations

import json
from pathlib import Path
import random
import sys

import h5py
import numpy
import pandas
import torch
from torch.utils.data import Dataset

# Metadata CSV columns holding the pixel count of each tumour label in a slice.
LABEL_COLUMNS = ["label0_pxl_cnt", "label1_pxl_cnt", "label2_pxl_cnt"]
# Order of the 4 image channels in every .h5 slice.
MODALITIES = ("flair", "t1", "t1ce", "t2")
# Order of the 3 mask channels in every .h5 slice.
MASK_CLASSES = ("necrotic_core", "edema", "enhancing")


# Split by volume (patient) ID so no patient appears in two splits.
def split_volumes(volumes: list[int], val_frac: float, test_frac: float, seed: int) -> dict[str, list[int]]:
    """Randomly assign patient IDs to train / val / test.

    Splitting by patient (not by slice) prevents near-identical neighbouring
    slices of the same patient from appearing in both training and evaluation.

    Args:
        volumes: patient (volume) IDs; duplicates are ignored.
        val_frac: fraction of patients for validation.
        test_frac: fraction of patients for testing.
        seed: random seed, so the same split can be reproduced.

    Returns:
        {"train": [...], "val": [...], "test": [...]} lists of patient IDs.
    """
    # Sort first so the shuffle result depends only on the seed, not on input order.
    ids = sorted(set(volumes))
    random.Random(seed).shuffle(ids)
    n_test = round(len(ids) * test_frac)
    n_val = round(len(ids) * val_frac)
    # First n_test IDs -> test, next n_val -> val, the rest -> train.
    return {
        "test": ids[:n_test],
        "val": ids[n_test : n_test + n_val],
        "train": ids[n_test + n_val :]
    }


def save_split(split: dict[str, list[int]], path: Path) -> None:
    """Write a split dictionary to a JSON file."""
    path.write_text(json.dumps(split))


def load_split(path: Path) -> dict[str, list[int]]:
    """Read a split dictionary previously written by `save_split`."""
    return json.loads(path.read_text())


# Exclusive (..., 3, H, W) mask -> (..., H, W) class indices.
def to_class_index(mask: torch.Tensor) -> torch.Tensor:
    """Convert a one-hot tumour mask to a map of class indices.

    Args:
        mask: (..., 3, H, W) tensor with one channel per tumour label.

    Returns:
        (..., H, W) integer tensor: 0 background, 1 necrotic core, 2 edema, 3 enhancing.
    """
    # Background is wherever no tumour channel is set; prepend it as channel 0 so argmax gives the class.
    background = (mask.sum(dim = -3) == 0).float().unsqueeze(-3)
    return torch.cat([background, mask], dim = -3).argmax(dim = -3)

# Exclusive (..., 3, H, W) mask -> overlapping (..., 3, H, W) WT, TC, ET.
def to_regions(mask: torch.Tensor) -> torch.Tensor:
    """Convert per-label masks to the three nested BraTS evaluation regions.

    Args:
        mask: (..., 3, H, W) tensor of necrotic core, edema, enhancing tumour.

    Returns:
        (..., 3, H, W) tensor of
        WT (whole tumour = all labels), TC (tumour core = necrotic + enhancing), ET (enhancing).
    """
    necrotic, edema, enhancing = (mask[..., i, :, :] for i in range(3))
    return torch.stack(
        [necrotic + edema + enhancing, necrotic + enhancing, enhancing],
        dim = -3
    )


class BraTSSliceDataset(Dataset):
    """PyTorch Dataset of 2D axial BraTS slices for a given set of patients.

    Each item is a dict with
      * "image": (4, 240, 240) float tensor, z-score normalised per modality over brain voxels
      * "mask":  (3, 240, 240) float tensor, one channel per tumour label
    Slices are ordered by (patient, slice index), which evaluation code relies on
    to rebuild 3D volumes.
    """

    def __init__(
        self,
        h5_dir: Path,
        metadata_csv: Path,
        volumes: list[int],
        empty_keep_frac: float = 1.0,
        augment: bool = False,
        seed: int = 0,
    ) -> None:
        """Select the slice files belonging to `volumes`.

        Args:
            h5_dir: folder containing the `volume_*_slice_*.h5` files.
            metadata_csv: path to "BraTS20 Training Metadata.csv".
            volumes: patient IDs to include (e.g. split["train"]).
            empty_keep_frac: fraction of tumour-free slices to keep. Training uses 0.1
                to reduce the heavy class imbalance; evaluation keeps all (1.0).
            augment: apply random flips in `__getitem__` (training only).
            seed: random seed for choosing which empty slices are kept.
        """
        # Keep only the rows (slices) of the requested patients.
        meta = pandas.read_csv(metadata_csv)
        meta = meta[meta["volume"].isin(volumes)]

        # Keep every slice that contains tumour, plus a random subset of empty slices.
        has_tumor = meta[LABEL_COLUMNS].sum(axis = 1) > 0
        empty = meta[~has_tumor].sample(frac = empty_keep_frac, random_state = seed)
        meta = pandas.concat([meta[has_tumor], empty]).sort_values(["volume", "slice"])

        # Store only file paths; slices are read lazily in __getitem__ to save memory.
        self.paths = [
            h5_dir / f"volume_{int(v)}_slice_{int(s)}.h5"
            for v, s in zip(meta["volume"], meta["slice"])
        ]
        self.augment = augment

    def __len__(self) -> int:
        """Number of slices in the dataset."""
        return len(self.paths)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """Load, normalise and (optionally) augment slice number `idx`."""
        # Read the raw arrays from the HDF5 file.
        with h5py.File(self.paths[idx], "r") as file:
            image = file["image"][()].astype(numpy.float32)
            mask = file["mask"][()].astype(numpy.float32)

        # HDF5 stores (H, W, C); PyTorch expects (C, H, W).
        image = torch.from_numpy(image).permute(2, 0, 1).contiguous()
        mask = torch.from_numpy(mask).permute(2, 0, 1).contiguous()

        # Per-modality z-score normalisation computed over brain voxels only
        # (non-zero pixels), so the black background does not skew the statistics.
        # Values are clipped to [-5, 5] to limit the effect of intensity outliers.
        for channel in range(image.shape[0]):
            nonzero = image[channel] != 0
            if nonzero.any():
                values = image[channel][nonzero]
                mean = values.mean()
                std = values.std(unbiased = False).clamp_min(1e-6)  # avoid division by zero
                image[channel][nonzero] = ((values - mean) / std).clamp(-5, 5)

        # Data augmentation: random horizontal and vertical flips, applied identically to image and mask.
        if self.augment:
            if random.random() < 0.5:
                image, mask = image.flip(-1), mask.flip(-1)
            if random.random() < 0.5:
                image, mask = image.flip(-2), mask.flip(-2)

        return {"image": image, "mask": mask}


def find_dataset_files(data_root: Path) -> tuple[Path, Path]:
    """Locate the metadata CSV and the folder of .h5 slices anywhere under `data_root`.

    Returns:
        (metadata_csv_path, h5_directory)

    Raises:
        FileNotFoundError: if either the CSV or any slice file is missing.
    """
    # Search recursively so the exact unzip layout of the Kaggle download does not matter.
    metadata_files = list(data_root.rglob("BraTS20 Training Metadata.csv"))
    slice_files = list(data_root.rglob("volume_*_slice_*.h5"))
    if not metadata_files:
        raise FileNotFoundError(f"No BraTS20 Training Metadata.csv found under {data_root}")
    if not slice_files:
        raise FileNotFoundError(f"No volume_*_slice_*.h5 files found under {data_root}")
    return metadata_files[0], slice_files[0].parent


def main():
    """Create `split.json` (70/15/15 by patient, seed 42) and print sanity checks."""
    sys.path.insert(0, "./")
    # Find the dataset files under ./data/brats2020.
    root = Path("./data/brats2020")
    metadata_csv = next(root.rglob("BraTS20 Training Metadata.csv"))
    h5_dir = next(root.rglob("volume_*_slice_*.h5")).parent
    print("h5_dir:", h5_dir)

    # Split all patient IDs: 15% validation, 15% test, remaining 70% training.
    meta = pandas.read_csv(metadata_csv)
    split = split_volumes(meta["volume"].unique().tolist(), 0.15, 0.15, 42)
    save_split(split, Path("./split.json"))

    # Sanity checks: no patient in two splits, and every volume is accounted for.
    sets = {name: set(ids) for name, ids in split.items()}
    assert not (sets["train"] & sets["val"] or sets["train"] & sets["test"] or sets["val"] & sets["test"])
    assert sum(len(s) for s in sets.values()) == meta["volume"].nunique()
    print({name: len(ids) for name, ids in split.items()})

    # Build the datasets with the same settings as train.py to report slice counts.
    train_ds = BraTSSliceDataset(h5_dir, metadata_csv, split["train"], 0.1, True)
    val_ds = BraTSSliceDataset(h5_dir, metadata_csv, split["val"])
    print("train slices:", len(train_ds), "val slices:", len(val_ds))


if __name__ == "__main__":
    main()
