from __future__ import annotations

import json
from pathlib import Path
import random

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


#  (3, H, W) exclusive mask -> (H, W) with 0 = background, 1..3 = mask channels + 1.
def to_class_index(mask: torch.Tensor) -> torch.Tensor:
    background = (mask.sum(dim = 0) == 0).float().unsqueeze(0)
    return torch.cat([background, mask], dim = 0).argmax(dim = 0)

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

        if self.augment:
            if random.random() < 0.5:
                image, mask = image.flip(-1), mask.flip(-1)
            if random.random() < 0.5:
                image, mask = image.flip(-2), mask.flip(-2)

        return {"image": image, "mask": mask}
