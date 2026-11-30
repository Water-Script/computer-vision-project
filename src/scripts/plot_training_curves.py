"""Plot training loss and per-region validation Dice from a train.py log.

Reads the text log written by `src/scripts/train.py` (e.g. results/train_outputs.txt),
and saves a two-panel figure for the report:
  (a) training loss per epoch
  (b) validation Dice per epoch for WT / TC / ET, with the selected (best) epoch marked

Usage (from the repository root):
    python -m src.scripts.plot_training_curves \
        --log results/train_outputs.txt --out results/figures/training_curves
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend: works on Colab / servers without a display
import matplotlib.pyplot as plt

# One line of the log looks like:
# Epoch 001/20 train_loss=0.4613 val_mean_dice=0.8251 (WT=0.8648, TC=0.7952, ET=0.8153)
EPOCH_PATTERN = re.compile(
    r"Epoch (\d+)/\d+ train_loss=([\d.]+) val_mean_dice=([\d.]+) "
    r"\(WT=([\d.]+), TC=([\d.]+), ET=([\d.]+)\)"
)

# Fixed colour per region (colour-blind-safe categorical palette) plus a distinct marker,
# so the regions are distinguishable without relying on colour alone.
REGION_STYLE = {
    "WT": {"color": "#257de0", "marker": "o", "label": "Whole tumor (WT)"},
    "TC": {"color": "#f47230", "marker": "s", "label": "Tumor core (TC)"},
    "ET": {"color": "#00b894", "marker": "^", "label": "Enhancing tumor (ET)"},
}
TEXT = "#2b2b2b"
MUTED = "#8a8a8a"


def parse_log(path: Path) -> dict[str, list[float]]:
    """Extract per-epoch metrics from a train.py log into parallel lists."""
    history: dict[str, list[float]] = {key: [] for key in ("epoch", "loss", "mean", "WT", "TC", "ET")}
    for line in path.read_text().splitlines():
        match = EPOCH_PATTERN.search(line)
        if not match:
            continue  # skip "Saved best checkpoint ..." and any other lines
        epoch, loss, mean, wt, tc, et = match.groups()
        history["epoch"].append(int(epoch))
        for key, value in zip(("loss", "mean", "WT", "TC", "ET"), (loss, mean, wt, tc, et)):
            history[key].append(float(value))
    if not history["epoch"]:
        raise ValueError(f"No epoch lines found in {path}")
    return history


def style_axis(axis: plt.Axes) -> None:
    """Recessive axes: no top/right spines, light horizontal grid."""
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(MUTED)
    axis.tick_params(colors=TEXT, labelsize=9)
    axis.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    axis.set_axisbelow(True)


def plot(history: dict[str, list[float]], out_stem: Path) -> None:
    """Draw the two-panel training-curve figure and save it as <out_stem>.png and .pdf."""
    epochs = history["epoch"]
    # The checkpoint kept by train.py is the epoch with the highest mean validation Dice.
    best_index = max(range(len(epochs)), key=lambda i: history["mean"][i])
    best_epoch = epochs[best_index]

    figure, (loss_axis, dice_axis) = plt.subplots(1, 2, figsize=(9, 3.4))

    # (a) Training loss (cross-entropy + soft Dice).
    loss_axis.plot(epochs, history["loss"], color="#257de0", linewidth=2, marker="o", markersize=4)
    loss_axis.set_title("(a) Training loss (CE + Dice)", fontsize=10, color=TEXT)
    loss_axis.set_xlabel("Epoch", fontsize=9, color=TEXT)
    loss_axis.set_ylabel("Loss", fontsize=9, color=TEXT)
    style_axis(loss_axis)

    # (b) Validation Dice per tumour region.
    for region, style in REGION_STYLE.items():
        dice_axis.plot(
            epochs, history[region], color=style["color"], marker=style["marker"],
            markersize=4, linewidth=2, label=style["label"],
        )
        # Direct label at the right end of each line.
        dice_axis.annotate(
            region, (epochs[-1], history[region][-1]), xytext=(6, 0),
            textcoords="offset points", va="center", fontsize=9, color=TEXT,
        )
    dice_axis.axvline(best_epoch, color=MUTED, linestyle="--", linewidth=1)
    dice_axis.annotate(
        f"best epoch {best_epoch}\nmean Dice {history['mean'][best_index]:.3f}",
        (best_epoch, dice_axis.get_ylim()[0]), xytext=(-6, 6), textcoords="offset points",
        ha="right", va="bottom", fontsize=8, color=MUTED,
    )
    dice_axis.set_title("(b) Validation Dice per region", fontsize=10, color=TEXT)
    dice_axis.set_xlabel("Epoch", fontsize=9, color=TEXT)
    dice_axis.set_ylabel("Dice", fontsize=9, color=TEXT)
    # Legend under the Dice panel so it never covers the curves.
    dice_axis.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    style_axis(dice_axis)

    for axis in (loss_axis, dice_axis):
        axis.set_xticks(range(0, epochs[-1] + 1, 5 if len(epochs) > 10 else 1))

    figure.tight_layout()
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    # PNG for quick viewing, PDF (vector) for the LaTeX report.
    for suffix in (".png", ".pdf"):
        figure.savefig(out_stem.with_suffix(suffix), dpi=200, bbox_inches="tight")
    print(f"Saved {out_stem}.png/.pdf (best epoch {best_epoch})")


def main() -> None:
    """Parse command-line arguments, read the log, and save the figure."""
    parser = argparse.ArgumentParser(description="Plot training curves from a train.py log.")
    parser.add_argument("--log", type=Path, default=Path("results/train_outputs.txt"))
    parser.add_argument("--out", type=Path, default=Path("results/figures/training_curves"))
    args = parser.parse_args()
    plot(parse_log(args.log), args.out)


if __name__ == "__main__":
    main()
