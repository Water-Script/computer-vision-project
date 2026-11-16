import kaggle

# Make sure to set environment variables for KAGGLE_USERNAME and KAGGLE_KEY.
def main():
    print("Downloading dataset...")
    kaggle.api.dataset_download_files("awsaf49/brats2020-training-data", path = "./data", unzip = True)

if __name__ == "__main__":
    main()
