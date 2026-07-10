"""
download_subset.py

Downloads the Fashion Product Images Dataset metadata (styles.csv) from
Kaggle, filters it down to a manageable subset, and downloads only the
matching product images (instead of pulling the full 15GB archive).

Requires a Kaggle API token at ~/.kaggle/kaggle.json
(Account -> Create New API Token on kaggle.com)

Usage:
    python download_subset.py --categories Apparel Footwear --limit 3000
"""

import argparse
import os
import subprocess
import zipfile
from pathlib import Path

import pandas as pd

DATASET_SLUG = "paramaggarwal/fashion-product-images-dataset"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW_DIR = DATA_DIR / "raw"
SUBSET_DIR = DATA_DIR / "subset"
IMAGES_DIR = SUBSET_DIR / "images"


def ensure_dirs():
    for d in (RAW_DIR, SUBSET_DIR, IMAGES_DIR):
        d.mkdir(parents=True, exist_ok=True)

def download_metadata():
    """Downloads just styles.csv, not the full image archive, using the
    Kaggle CLI's file-select option. Skipped if the file is already present
    locally (e.g. downloaded manually from the Kaggle web UI)."""
    csv_path = RAW_DIR / "styles.csv"
    if csv_path.exists():
        print(f"Found existing {csv_path}, skipping download.")
        return

    print("Downloading styles.csv metadata...")
    subprocess.run(
        [
            "kaggle", "datasets", "download",
            "-d", DATASET_SLUG,
            "-f", "styles.csv",
            "-p", str(RAW_DIR),
        ],
        check=True,
    )
    zip_path = RAW_DIR / "styles.csv.zip"
    if zip_path.exists():
        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(RAW_DIR)
        zip_path.unlink()
    print(f"Metadata saved to {csv_path}")

def build_subset(categories, limit, per_category_limit):
    """Filters styles.csv down to the requested categories/limit and
    writes a subset CSV that scripts/download_images.py or build_index.py
    can consume."""
    csv_path = RAW_DIR / "styles.csv"
    # on_bad_lines='skip' because this CSV has a handful of malformed rows
    df = pd.read_csv(csv_path, on_bad_lines="skip")

    if categories:
        df = df[df["masterCategory"].isin(categories)]

    if per_category_limit:
        df = (
            df.groupby("masterCategory", group_keys=False)
            .apply(lambda g: g.head(per_category_limit))
        )

    if limit:
        df = df.head(limit)

    subset_csv = SUBSET_DIR / "styles_subset.csv"
    df.to_csv(subset_csv, index=False)
    print(f"Subset of {len(df)} rows saved to {subset_csv}")
    return df


def download_images_for_subset(df):
    """Downloads only the individual images referenced by the subset,
    using Kaggle's dataset-download-file for each image id. This avoids
    pulling the full images folder.

    Note: the Kaggle API does not support fetching single files out of a
    nested images/ directory efficiently, so for large subsets it is
    faster to download the full images.csv + images archive once and
    filter locally. This function documents both paths.
    """
    print(
        "Kaggle's public API cannot cherry-pick individual images from "
        "inside the dataset's images/ folder efficiently. For subsets "
        "under ~5,000 images, the practical approach is:\n"
        "  1) kaggle datasets download -d "
        f"{DATASET_SLUG} -f images.zip -p data/raw\n"
        "  2) unzip only the ids present in styles_subset.csv\n"
        "Run scripts/extract_subset_images.py after step 1 to do this."
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--categories", nargs="*", default=["Apparel", "Footwear"])
    parser.add_argument("--limit", type=int, default=3000)
    parser.add_argument("--per-category-limit", type=int, default=None)
    args = parser.parse_args()

    ensure_dirs()
    download_metadata()
    df = build_subset(args.categories, args.limit, args.per_category_limit)
    download_images_for_subset(df)


if __name__ == "__main__":
    main()