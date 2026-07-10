"""
extract_subset_images.py

Extracts only the images referenced in styles_subset.csv from the full
images.zip archive (downloaded separately via the Kaggle CLI), so you
never unpack the whole 15GB dataset to disk.

Usage:
    kaggle datasets download -d paramaggarwal/fashion-product-images-dataset \
        -f images.zip -p data/raw
    python extract_subset_images.py
"""

import zipfile
from pathlib import Path

import pandas as pd
from tqdm import tqdm

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW_DIR = DATA_DIR / "raw"
SUBSET_DIR = DATA_DIR / "subset"
IMAGES_DIR = SUBSET_DIR / "images"


def main():
    subset_csv = SUBSET_DIR / "styles_subset.csv"
    zip_path = RAW_DIR / "images.zip"

    if not subset_csv.exists():
        raise FileNotFoundError("Run download_subset.py first to create styles_subset.csv")
    if not zip_path.exists():
        raise FileNotFoundError(
            f"Expected {zip_path}. Download it with:\n"
            "kaggle datasets download -d paramaggarwal/fashion-product-images-dataset "
            "-f images.zip -p data/raw"
        )

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(subset_csv)
    wanted_ids = set(df["id"].astype(str))
    wanted_names = {f"images/{i}.jpg" for i in wanted_ids}

    extracted = 0
    with zipfile.ZipFile(zip_path, "r") as z:
        members = [m for m in z.namelist() if m in wanted_names]
        for member in tqdm(members, desc="Extracting subset images"):
            target = IMAGES_DIR / Path(member).name
            with z.open(member) as src, open(target, "wb") as dst:
                dst.write(src.read())
            extracted += 1

    print(f"Extracted {extracted}/{len(wanted_ids)} images to {IMAGES_DIR}")
    missing = len(wanted_ids) - extracted
    if missing:
        print(f"Warning: {missing} ids in the subset had no matching image in the zip.")


if __name__ == "__main__":
    main()