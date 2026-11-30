# 2D Brain Tumor Segmentation on BraTS 2020

CAP5415 course project. A 2D U-Net, trained from scratch in PyTorch, segments brain
tumor sub-regions in axial MRI slices from the BraTS 2020 dataset. Results are
reported for the three standard BraTS regions:

| Region | Definition |
|---|---|
| **WT** (whole tumor) | necrotic core + edema + enhancing tumor |
| **TC** (tumor core) | necrotic core + enhancing tumor |
| **ET** (enhancing tumor) | enhancing tumor |

## Repository layout

```
src/
  models/unet.py                    2D U-Net (4 MRI channels in, 4 classes out)
  scripts/
    load_dataset.py                 download BraTS 2020 slices from Kaggle
    split_data.py                   patient-level train/val/test split + slice Dataset
    train.py                        training (cross-entropy + soft Dice loss)
    test.py                         pooled Dice on the test split
    evaluation.py                   Dice helpers shared by train/test
    evaluate_per_patient.py         per-patient 3D Dice, HD95, sensitivity, specificity
    visualize_predictions.py        MRI vs ground truth vs prediction figure
    plot_training_curves.py         training loss / validation Dice plot
notebooks/ComputerVisionProject.ipynb   Colab notebook used for training
results/                            logs, split, metrics and figures
```

## Setup

Requires Python 3.10 or newer. Install the libraries with:

```bash
pip install -r requirements.txt
```

| Library | Used for |
|---|---|
| `torch` | U-Net model, training and inference (a CUDA GPU is recommended for training) |
| `numpy`, `scipy` | array handling; HD95 distance transforms in per-patient evaluation |
| `pandas` | slice metadata CSV, per-patient metrics table |
| `h5py` | reading the `.h5` MRI slices |
| `matplotlib` | training curves and qualitative figures |
| `kaggle` | downloading the dataset |

All commands below are run from the repository root.

## 1. Data

The project uses the Kaggle export of BraTS 2020 (`awsaf49/brats2020-training-data`):
369 patients, 155 axial slices each (57,195 `.h5` slices of 240 x 240), with 4 MRI
modalities (FLAIR, T1, T1ce, T2) and 3 label channels (necrotic core, edema, enhancing tumor).

```bash
export KAGGLE_USERNAME=... KAGGLE_KEY=...
python -m src.scripts.load_dataset          # downloads into ./data
```

Place the `.h5` slices and `BraTS20 Training Metadata.csv` under `data/brats2020/`.

## 2. Split

Patients (not slices) are split 70/15/15 with seed 42, so no patient appears in two
splits. The split used for all reported results is committed as `results/split.json`
(259 train / 55 val / 55 test patients).

```bash
python -m src.scripts.split_data            # regenerates split.json (same seed -> same split)
```

## 3. Training

```bash
python -m src.scripts.train --epochs 20 --batch-size 4 \
    --split results/split.json --checkpoint checkpoints/unet_best.pt
```

The checkpoint with the best mean validation Dice is kept. We trained for 20 epochs on a
Colab Tesla T4 (see the notebook); the log is in `results/train_outputs.txt`.

**Trained weights:** `unet_best.pt` is not stored in git. Download it from the [shared Google Drive folder](https://drive.google.com/drive/folders/1O7A1AYvUSh_knGGpCahgIbhT3_UK9dsg?usp=sharing) (`unet_best.pt`, 27.6 MB; the folder also has the dataset zip).
Put it in `checkpoints/unet_best.pt`.

## 4. Evaluation

```bash
# Pooled Dice over all test voxels
python -m src.scripts.test --split results/split.json --checkpoint checkpoints/unet_best.pt

# Per-patient 3D metrics (BraTS protocol): writes per_patient_metrics.csv,
# per_patient_summary.txt and figures/per_patient_dice.png to results/
python -m src.scripts.evaluate_per_patient --split results/split.json --checkpoint checkpoints/unet_best.pt
```

`test.py` counts every test voxel together (pooled Dice). Published BraTS results average
Dice over patients, so `evaluate_per_patient.py` is the one to compare with the literature.
It also prints the pooled Dice, which should match `test.py`.

## 5. Figures

```bash
python -m src.scripts.plot_training_curves      # results/figures/training_curves.png/.pdf
python -m src.scripts.visualize_predictions \
    --split results/split.json --checkpoint checkpoints/unet_best.pt   # results/figures/qualitative.png/.pdf
```

`visualize_predictions.py` shows the best, median and worst test patients (by per-patient
Dice) by default; use `--volumes 35 92 178` to choose patients yourself.

## Running on Colab

`notebooks/evaluation_colab.ipynb` runs the full evaluation (test patients only, on Colab's
local disk) and downloads `results.zip`; instructions are at the top of the notebook.

Or, after the data-preparation cells in `notebooks/ComputerVisionProject.ipynb` (data unzipped
to `data/brats2020`, checkpoint on Drive):

```python
!python -m src.scripts.evaluate_per_patient --split results/split.json \
    --checkpoint /content/drive/MyDrive/brats2020-archive/unet_best.pt
!python -m src.scripts.visualize_predictions --split results/split.json \
    --checkpoint /content/drive/MyDrive/brats2020-archive/unet_best.pt
```

## Results (test split, 55 patients, best checkpoint = epoch 19)

Pooled Dice from `test.py`:

| WT | TC | ET | Mean |
|---|---|---|---|
| 0.8972 | 0.8723 | 0.8279 | 0.8658 |

Per-patient 3D metrics from `evaluate_per_patient.py` (mean ± std over 55 patients, median in brackets);
full table in `results/per_patient_summary.txt`, per-patient rows in `results/per_patient_metrics.csv`:

| Metric | WT | TC | ET |
|---|---|---|---|
| Dice | 0.884 ± 0.087 (0.913) | 0.803 ± 0.258 (0.923) | 0.696 ± 0.320 (0.846) |
| HD95 (mm) | 12.78 ± 15.72 (6.56) | 8.92 ± 14.10 (3.00) | 40.15 ± 106.87 (2.00) |

5 test patients have no enhancing tumor in the ground truth; following the BraTS convention, any
false-positive ET prediction there scores Dice 0 / HD95 373.13 mm, which pulls the ET mean down.
