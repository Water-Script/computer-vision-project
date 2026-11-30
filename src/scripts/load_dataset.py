"""Download the BraTS 2020 slice dataset from Kaggle.

Uses the Kaggle export `awsaf49/brats2020-training-data`, which contains the
2D axial slices as .h5 files plus "BraTS20 Training Metadata.csv".

Usage (from the repository root):
    export KAGGLE_USERNAME=... KAGGLE_KEY=...
    python -m src.scripts.load_dataset
"""
import kaggle

# Make sure to set environment variables for KAGGLE_USERNAME and KAGGLE_KEY.
def main():
    """Download and unzip the dataset into ./data."""
    print("Downloading dataset...")
    kaggle.api.dataset_download_files("awsaf49/brats2020-training-data", path = "./data", unzip = True)

if __name__ == "__main__":
    main()
