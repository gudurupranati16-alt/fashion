"""
FastAPI service for image-based fashion product RAG.

Two retrieval modes, both operating in the same CLIP embedding space:
  POST /search/image  -> upload a product photo, get visually similar items
  POST /search/text   -> describe what you want, get matching items

Metadata returned with each hit can be fed into an LLM (Cerebras, same
as ShopBot/RAGLab) as grounding context for a generated response -
that's the "generation" half of RAG, layered on top of this retrieval
service.

Run:
    uvicorn app.main:app --reload --port 8000
"""

import io
import json
from pathlib import Path

import faiss
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

INDEX_DIR = Path(__file__).resolve().parent.parent / "index"
IMAGES_DIR = Path(__file__).resolve().parent.parent / "data" / "subset" / "images"
CLIP_MODEL_NAME = "clip-ViT-B-32"

app = FastAPI(title="Fashion Image RAG API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten this before deploying, same as ShopBot
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serves the actual product photos at /images/{id}.jpg so the frontend can
# render real thumbnails instead of just category labels.
if IMAGES_DIR.exists():
    app.mount("/images", StaticFiles(directory=str(IMAGES_DIR)), name="images")

# Loaded once at startup
model: SentenceTransformer | None = None
image_index: faiss.Index | None = None
text_index: faiss.Index | None = None
metadata: list[dict] | None = None


@app.on_event("startup")
def load_resources():
    global model, image_index, text_index, metadata
    model = SentenceTransformer(CLIP_MODEL_NAME)
    image_index = faiss.read_index(str(INDEX_DIR / "image_index.faiss"))
    text_index = faiss.read_index(str(INDEX_DIR / "text_index.faiss"))
    with open(INDEX_DIR / "metadata.json") as f:
        metadata = json.load(f)


class TextQuery(BaseModel):
    query: str
    top_k: int = 5


class SearchHit(BaseModel):
    score: float
    product: dict


def _search(index: faiss.Index, query_vec: np.ndarray, top_k: int, over_fetch: int = 1):
    """over_fetch pulls more candidates than requested so a caller can
    filter/re-rank before trimming to top_k."""
    faiss.normalize_L2(query_vec)
    fetch_k = min(top_k * over_fetch, index.ntotal)
    scores, indices = index.search(query_vec, fetch_k)
    hits = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        hits.append({"score": float(score), "product": metadata[idx]})
    return hits


def _keyword_rerank(hits: list, query: str, top_k: int):
    """CLIP's embedding space matches on general visual/semantic similarity,
    not literal words - a query like "jacket" can surface blazers, coats,
    or tops that merely look similar. This boosts hits whose articleType,
    subCategory, or description literally contain a query word, falling
    back to pure similarity ranking when nothing matches literally."""
    query_words = {w for w in query.lower().split() if len(w) > 2}
    if not query_words:
        return hits[:top_k]

    def matches_keyword(product: dict) -> bool:
        haystack = " ".join(str(product.get(f, "")) for f in
                             ("articleType", "subCategory", "masterCategory", "description")).lower()
        return any(w in haystack for w in query_words)

    keyword_hits = [h for h in hits if matches_keyword(h["product"])]
    other_hits = [h for h in hits if not matches_keyword(h["product"])]

    ranked = keyword_hits + other_hits
    return ranked[:top_k]


@app.post("/search/image", response_model=list[SearchHit])
async def search_by_image(file: UploadFile = File(...), top_k: int = 5):
    if model is None:
        raise HTTPException(status_code=503, detail="Index not loaded yet")
    try:
        contents = await file.read()
        img = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read image file")

    query_vec = model.encode([img]).astype("float32")
    return _search(image_index, query_vec, top_k)


@app.post("/search/text", response_model=list[SearchHit])
async def search_by_text(payload: TextQuery):
    if model is None:
        raise HTTPException(status_code=503, detail="Index not loaded yet")
    query_vec = model.encode([payload.query]).astype("float32")
    candidates = _search(text_index, query_vec, payload.top_k, over_fetch=4)
    return _keyword_rerank(candidates, payload.query, payload.top_k)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "products_indexed": len(metadata) if metadata else 0,
    }