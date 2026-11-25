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

LABEL_COLUMNS = ["label0_pxl_cnt", "label1_pxl_cnt", "label2_pxl_cnt"]
MODALITIES = ("flair", "t1", "t1ce", "t2")
MASK_CLASSES = ("necrotic_core", "edema", "enhancing")


# Split by volume (patient) ID so no patient appears in two splits.
def split_volumes(volumes: list[int], val_frac: float, test_frac: float, seed: int) -> dict[str, list[int]]:
    ids = sorted(set(volumes))
    random.Random(seed).shuffle(ids)
    n_test = round(len(ids) * test_frac)
    n_val = round(len(ids) * val_frac)
    return {
        "test": ids[:n_test],
        "val": ids[n_test : n_test + n_val],
        "train": ids[n_test + n_val :]
    }


def save_split(split: dict[str, list[int]], path: Path) -> None:
    path.write_text(json.dumps(split))


def load_split(path: Path) -> dict[str, list[int]]:
    return json.loads(path.read_text())


# Exclusive (..., 3, H, W) mask -> (..., H, W) class indices.
def to_class_index(mask: torch.Tensor) -> torch.Tensor:
    background = (mask.sum(dim = -3) == 0).float().unsqueeze(-3)
    return torch.cat([background, mask], dim = -3).argmax(dim = -3)

# Exclusive (..., 3, H, W) mask -> overlapping (..., 3, H, W) WT, TC, ET.
def to_regions(mask: torch.Tensor) -> torch.Tensor:
    necrotic, edema, enhancing = (mask[..., i, :, :] for i in range(3))
    return torch.stack(
        [necrotic + edema + enhancing, necrotic + enhancing, enhancing],
        dim = -3
    )


class BraTSSliceDataset(Dataset):
    def __init__(
        self,
        h5_dir: Path,
        metadata_csv: Path,
        volumes: list[int],
        empty_keep_frac: float = 1.0,
        augment: bool = False,
        seed: int = 0,
    ) -> None:
        meta = pandas.read_csv(metadata_csv)
        meta = meta[meta["volume"].isin(volumes)]

        has_tumor = meta[LABEL_COLUMNS].sum(axis = 1) > 0
        empty = meta[~has_tumor].sample(frac = empty_keep_frac, random_state = seed)
        meta = pandas.concat([meta[has_tumor], empty]).sort_values(["volume", "slice"])

        self.paths = [
            h5_dir / f"volume_{int(v)}_slice_{int(s)}.h5"
            for v, s in zip(meta["volume"], meta["slice"])
        ]
        self.augment = augment

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        with h5py.File(self.paths[idx], "r") as file:
            image = file["image"][()].astype(numpy.float32)
            mask = file["mask"][()].astype(numpy.float32)

        image = torch.from_numpy(image).permute(2, 0, 1).contiguous()
        mask = torch.from_numpy(mask).permute(2, 0, 1).contiguous()

        for channel in range(image.shape[0]):
            nonzero = image[channel] != 0
            if nonzero.any():
                values = image[channel][nonzero]
                mean = values.mean()
                std = values.std(unbiased = False).clamp_min(1e-6)
                image[channel][nonzero] = ((values - mean) / std).clamp(-5, 5)

        if self.augment:
            if random.random() < 0.5:
                image, mask = image.flip(-1), mask.flip(-1)
            if random.random() < 0.5:
                image, mask = image.flip(-2), mask.flip(-2)

        return {"image": image, "mask": mask}


def find_dataset_files(data_root: Path) -> tuple[Path, Path]:
    metadata_files = list(data_root.rglob("BraTS20 Training Metadata.csv"))
    slice_files = list(data_root.rglob("volume_*_slice_*.h5"))
    if not metadata_files:
        raise FileNotFoundError(f"No BraTS20 Training Metadata.csv found under {data_root}")
    if not slice_files:
        raise FileNotFoundError(f"No volume_*_slice_*.h5 files found under {data_root}")
    return metadata_files[0], slice_files[0].parent


def main():
    sys.path.insert(0, "./")
    root = Path("./data/brats2020")
    metadata_csv = next(root.rglob("BraTS20 Training Metadata.csv"))
    h5_dir = next(root.rglob("volume_*_slice_*.h5")).parent
    print("h5_dir:", h5_dir)

    meta = pandas.read_csv(metadata_csv)
    split = split_volumes(meta["volume"].unique().tolist(), 0.15, 0.15, 42)
    save_split(split, Path("./split.json"))

    # Sanity checks: no patient in two splits, and every volume is accounted for.
    sets = {name: set(ids) for name, ids in split.items()}
    assert not (sets["train"] & sets["val"] or sets["train"] & sets["test"] or sets["val"] & sets["test"])
    assert sum(len(s) for s in sets.values()) == meta["volume"].nunique()
    print({name: len(ids) for name, ids in split.items()})

    train_ds = BraTSSliceDataset(h5_dir, metadata_csv, split["train"], 0.1, True)
    val_ds = BraTSSliceDataset(h5_dir, metadata_csv, split["val"])
    print("train slices:", len(train_ds), "val slices:", len(val_ds))


if __name__ == "__main__":
    main()
