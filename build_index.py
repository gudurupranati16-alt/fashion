"""
build_index.py

Embeds the fashion product subset (images + text metadata) into a shared
CLIP vector space and builds a FAISS index for retrieval.

Two indices are built:
  - image_index.faiss   -> embeddings of the product photos
  - text_index.faiss    -> embeddings of the product text (name + attrs)

Both live in the same CLIP embedding space, so you can query with either
an image or a text description and retrieve against both indices.

Usage:
    python build_index.py
"""

import json
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from PIL import Image
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SUBSET_DIR = DATA_DIR / "subset"
IMAGES_DIR = SUBSET_DIR / "images"
INDEX_DIR = Path(__file__).resolve().parent.parent / "index"

CLIP_MODEL_NAME = "clip-ViT-B-32"  # sentence-transformers CLIP wrapper
BATCH_SIZE = 64


def load_subset():
    df = pd.read_csv(SUBSET_DIR / "styles_subset.csv")
    df["id"] = df["id"].astype(str)
    # Only keep rows whose image actually got extracted
    df["image_path"] = df["id"].apply(lambda i: IMAGES_DIR / f"{i}.jpg")
    df = df[df["image_path"].apply(lambda p: p.exists())].reset_index(drop=True)
    return df


def build_text_description(row):
    """Combine metadata columns into a natural-language description used
    for the text embedding and returned to the user as context."""
    parts = [
        str(row.get("productDisplayName", "")),
        str(row.get("masterCategory", "")),
        str(row.get("subCategory", "")),
        str(row.get("articleType", "")),
        str(row.get("baseColour", "")),
        str(row.get("gender", "")),
        str(row.get("season", "")),
        str(row.get("usage", "")),
    ]
    return ", ".join(p for p in parts if p and p != "nan")


def main():
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    df = load_subset()
    print(f"Embedding {len(df)} products...")

    model = SentenceTransformer(CLIP_MODEL_NAME)

    df["description"] = df.apply(build_text_description, axis=1)

    # --- Image embeddings ---
    image_embeddings = []
    valid_rows = []
    for start in tqdm(range(0, len(df), BATCH_SIZE), desc="Image batches"):
        batch = df.iloc[start:start + BATCH_SIZE]
        images = []
        kept = []
        for _, row in batch.iterrows():
            try:
                img = Image.open(row["image_path"]).convert("RGB")
                images.append(img)
                kept.append(row)
            except Exception as e:
                print(f"Skipping {row['image_path']}: {e}")
        if not images:
            continue
        embs = model.encode(images, batch_size=BATCH_SIZE, show_progress_bar=False)
        image_embeddings.append(embs)
        valid_rows.extend(kept)

    image_embeddings = np.vstack(image_embeddings).astype("float32")
    valid_df = pd.DataFrame(valid_rows).reset_index(drop=True)

    # --- Text embeddings (same CLIP space) ---
    text_embeddings = model.encode(
        valid_df["description"].tolist(),
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
    ).astype("float32")

    # Normalize for cosine similarity via inner product
    faiss.normalize_L2(image_embeddings)
    faiss.normalize_L2(text_embeddings)

    dim = image_embeddings.shape[1]
    image_index = faiss.IndexFlatIP(dim)
    image_index.add(image_embeddings)

    text_index = faiss.IndexFlatIP(dim)
    text_index.add(text_embeddings)

    faiss.write_index(image_index, str(INDEX_DIR / "image_index.faiss"))
    faiss.write_index(text_index, str(INDEX_DIR / "text_index.faiss"))

    # Metadata lookup, row order matches both indices (same valid_df order)
    metadata = valid_df[[
        "id", "productDisplayName", "masterCategory", "subCategory",
        "articleType", "baseColour", "gender", "season", "usage", "description",
    ]].to_dict(orient="records")
    with open(INDEX_DIR / "metadata.json", "w") as f:
        json.dump(metadata, f)

    print(f"Indexed {len(valid_df)} products.")
    print(f"Saved: {INDEX_DIR / 'image_index.faiss'}")
    print(f"Saved: {INDEX_DIR / 'text_index.faiss'}")
    print(f"Saved: {INDEX_DIR / 'metadata.json'}")


if __name__ == "__main__":
    main()