"""
search_engine.py
----------------
Core multimodal product search module.

Features:
- Loads a pretrained vision-language model (CLIP or SigLIP) with automatic CPU fallback.
- Computes and caches L2-normalized image and text embeddings to `data/embeddings.npz`.
- Supports Text-only, Image-only, and Combined (Image + Text) search.
- Applies metadata filters (category, color, max_price) BEFORE ranking by cosine similarity.
- Provides `find_similar_cheaper` with human-readable match explanations.
- Provides `search_by_caption` (TF-IDF over product descriptions) as a text-only baseline.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoModel, AutoProcessor

from data_setup import PRODUCTS_CSV, PROJECT_ROOT, generate_catalog

DEFAULT_MODEL_NAME = "openai/clip-vit-base-patch32"
EMBEDDINGS_CACHE_PATH = PROJECT_ROOT / "data" / "embeddings.npz"


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """
    L2-normalize a 1D or 2D numpy array along the last axis.
    After L2 normalization, the dot product between two vectors equals
    their cosine similarity.
    """
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    norms = np.maximum(norms, 1e-12)  # avoid division by zero
    return vectors / norms


def load_catalog(csv_path: Path = PRODUCTS_CSV) -> pd.DataFrame:
    """Load the product catalog CSV, generating the sample dataset if missing."""
    if not csv_path.exists():
        return generate_catalog()
    return pd.read_csv(csv_path)


def load_model(
    model_name: str = DEFAULT_MODEL_NAME,
    device: Optional[str] = None,
) -> Tuple[AutoModel, AutoProcessor, str]:
    """
    Load a vision-language embedding model and its processor.

    Supports both `openai/clip-vit-base-patch32` and `google/siglip-base-patch16-224`.
    Automatically falls back to CPU if CUDA is not available.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    processor = AutoProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()
    return model, processor, device


def _extract_feature_tensor(output: Union[torch.Tensor, object]) -> torch.Tensor:
    """Handle differences across transformers versions when extracting feature tensors."""
    if torch.is_tensor(output):
        return output
    if hasattr(output, "pooler_output"):
        return output.pooler_output
    return output[0]


def embed_image(
    image: Union[Image.Image, str, Path],
    model: AutoModel,
    processor: AutoProcessor,
    device: str,
) -> np.ndarray:
    """Compute a single L2-normalized embedding vector for a PIL image or file path."""
    if not isinstance(image, Image.Image):
        image = Image.open(image).convert("RGB")
    else:
        image = image.convert("RGB")

    inputs = processor(images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        features = _extract_feature_tensor(model.get_image_features(**inputs))
    return l2_normalize(features.cpu().numpy()[0])


def embed_text(
    text: str,
    model: AutoModel,
    processor: AutoProcessor,
    device: str,
) -> np.ndarray:
    """Compute a single L2-normalized embedding vector for a text query."""
    is_siglip = "siglip" in model.config.model_type.lower()
    padding_mode = "max_length" if is_siglip else True

    inputs = processor(
        text=[text],
        return_tensors="pt",
        padding=padding_mode,
        truncation=True,
    ).to(device)

    with torch.no_grad():
        features = _extract_feature_tensor(model.get_text_features(**inputs))
    return l2_normalize(features.cpu().numpy()[0])


def build_and_cache_embeddings(
    products_df: pd.DataFrame,
    model: AutoModel,
    processor: AutoProcessor,
    device: str,
    cache_path: Path = EMBEDDINGS_CACHE_PATH,
    batch_size: int = 32,
    force_rebuild: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute L2-normalized image embeddings and description text embeddings for
    all products in `products_df`, and cache them to `data/embeddings.npz`.

    If a valid cache already exists for the current product IDs, it is loaded
    directly from disk so repeated runs are near-instant.
    """
    catalog_ids = products_df["id"].astype(str).tolist()

    if cache_path.exists() and not force_rebuild:
        cached = np.load(cache_path, allow_pickle=False)
        if "product_ids" in cached and cached["product_ids"].tolist() == catalog_ids:
            return cached["image_embeddings"], cached["text_embeddings"]

    image_vecs = []
    text_vecs = []
    is_siglip = "siglip" in model.config.model_type.lower()
    padding_mode = "max_length" if is_siglip else True

    for start in range(0, len(products_df), batch_size):
        batch = products_df.iloc[start : start + batch_size]

        # 1. Batch image embeddings
        images = [
            Image.open(PROJECT_ROOT / rel_path).convert("RGB")
            for rel_path in batch["image_path"]
        ]
        img_inputs = processor(images=images, return_tensors="pt").to(device)
        with torch.no_grad():
            img_feats = _extract_feature_tensor(model.get_image_features(**img_inputs))
        image_vecs.append(img_feats.cpu().numpy())

        # 2. Batch description text embeddings
        captions = (
            batch["title"].fillna("") + ". " + batch["description"].fillna("")
        ).tolist()
        txt_inputs = processor(
            text=captions,
            return_tensors="pt",
            padding=padding_mode,
            truncation=True,
        ).to(device)
        with torch.no_grad():
            txt_feats = _extract_feature_tensor(model.get_text_features(**txt_inputs))
        text_vecs.append(txt_feats.cpu().numpy())

    image_embeddings = l2_normalize(np.vstack(image_vecs))
    text_embeddings = l2_normalize(np.vstack(text_vecs))

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        product_ids=np.array(catalog_ids),
        image_embeddings=image_embeddings,
        text_embeddings=text_embeddings,
    )
    return image_embeddings, text_embeddings


def apply_filters(
    products_df: pd.DataFrame,
    category: Optional[str] = None,
    color: Optional[str] = None,
    max_price: Optional[float] = None,
) -> np.ndarray:
    """
    Build a boolean mask for metadata filtering BEFORE similarity ranking.
    Pass `None` or `"All"` to skip a filter.
    """
    mask = np.ones(len(products_df), dtype=bool)

    if category and category != "All":
        mask &= (products_df["category"] == category).to_numpy()

    if color and color != "All":
        mask &= (products_df["color"] == color).to_numpy()

    if max_price is not None and max_price > 0:
        mask &= (products_df["price"] <= max_price).to_numpy()

    return mask


def _build_match_reason(
    row: pd.Series,
    score: float,
    reason_prefix: str,
    query_text: Optional[str] = None,
) -> str:
    """Create a concise, human-readable explanation of why a product matched."""
    reasons = []
    if query_text:
        q_words = {w.lower() for w in query_text.split() if len(w) > 2}
        haystack = f"{row.get('title', '')} {row.get('category', '')} {row.get('color', '')}".lower()
        matched_words = [w for w in sorted(q_words) if w in haystack]
        if matched_words:
            reasons.append(f"Matched terms: {', '.join(matched_words[:3])}")

    reasons.append(f"{row.get('category', '')} • {row.get('color', '')}")
    reasons.append(f"{reason_prefix} ({score * 100:.1f}%)")
    return " | ".join(reasons)


def _rank_by_query_vector(
    query_vec: np.ndarray,
    products_df: pd.DataFrame,
    catalog_embeddings: np.ndarray,
    top_k: int = 9,
    category: Optional[str] = None,
    color: Optional[str] = None,
    max_price: Optional[float] = None,
    reason_prefix: str = "Visual match",
    query_text: Optional[str] = None,
) -> pd.DataFrame:
    """Filter catalog first, then rank remaining items by cosine similarity."""
    mask = apply_filters(products_df, category=category, color=color, max_price=max_price)
    if not np.any(mask):
        return products_df.iloc[0:0].copy()

    filtered_df = products_df.loc[mask].copy()
    filtered_embs = catalog_embeddings[mask]

    # Since both query_vec and filtered_embs are L2-normalized, dot product == cosine similarity
    scores = filtered_embs @ query_vec
    filtered_df["similarity"] = scores
    filtered_df["match_reason"] = [
        _build_match_reason(row, float(score), reason_prefix, query_text=query_text)
        for (_, row), score in zip(filtered_df.iterrows(), scores)
    ]

    return filtered_df.sort_values(by="similarity", ascending=False).head(top_k).reset_index(drop=True)


def search_by_text(
    query_text: str,
    products_df: pd.DataFrame,
    image_embeddings: np.ndarray,
    model: AutoModel,
    processor: AutoProcessor,
    device: str,
    top_k: int = 9,
    category: Optional[str] = None,
    color: Optional[str] = None,
    max_price: Optional[float] = None,
) -> pd.DataFrame:
    """Search product images using a natural-language text query."""
    query_vec = embed_text(query_text, model, processor, device)
    return _rank_by_query_vector(
        query_vec=query_vec,
        products_df=products_df,
        catalog_embeddings=image_embeddings,
        top_k=top_k,
        category=category,
        color=color,
        max_price=max_price,
        reason_prefix=f"Matches '{query_text}'",
        query_text=query_text,
    )


def search_by_image(
    query_image: Union[Image.Image, str, Path],
    products_df: pd.DataFrame,
    image_embeddings: np.ndarray,
    model: AutoModel,
    processor: AutoProcessor,
    device: str,
    top_k: int = 9,
    category: Optional[str] = None,
    color: Optional[str] = None,
    max_price: Optional[float] = None,
) -> pd.DataFrame:
    """Search product images using an uploaded reference photo."""
    query_vec = embed_image(query_image, model, processor, device)
    return _rank_by_query_vector(
        query_vec=query_vec,
        products_df=products_df,
        catalog_embeddings=image_embeddings,
        top_k=top_k,
        category=category,
        color=color,
        max_price=max_price,
        reason_prefix="Visually similar to uploaded photo",
    )


def search_combined(
    query_image: Union[Image.Image, str, Path],
    query_text: str,
    products_df: pd.DataFrame,
    image_embeddings: np.ndarray,
    model: AutoModel,
    processor: AutoProcessor,
    device: str,
    image_weight: float = 0.6,
    top_k: int = 9,
    category: Optional[str] = None,
    color: Optional[str] = None,
    max_price: Optional[float] = None,
) -> pd.DataFrame:
    """
    Search using a weighted blend of an uploaded image and a text refinement query.
    Both vectors are L2-normalized before blending, and the blended vector is
    re-normalized before computing cosine similarity.
    """
    img_vec = embed_image(query_image, model, processor, device)
    txt_vec = embed_text(query_text, model, processor, device)

    text_weight = 1.0 - image_weight
    blended = l2_normalize(image_weight * img_vec + text_weight * txt_vec)

    return _rank_by_query_vector(
        query_vec=blended,
        products_df=products_df,
        catalog_embeddings=image_embeddings,
        top_k=top_k,
        category=category,
        color=color,
        max_price=max_price,
        reason_prefix=f"Photo + '{query_text}' blend",
        query_text=query_text,
    )


def find_similar_cheaper(
    product_id: str,
    products_df: pd.DataFrame,
    image_embeddings: np.ndarray,
    top_k: int = 5,
) -> pd.DataFrame:
    """
    Find visually similar products in the SAME category that cost LESS than the
    selected product, with a human-readable explanation for each match.
    """
    match_rows = products_df.index[products_df["id"] == product_id].tolist()
    if not match_rows:
        return products_df.iloc[0:0].copy()

    anchor_idx = match_rows[0]
    anchor = products_df.iloc[anchor_idx]
    anchor_vec = image_embeddings[anchor_idx]

    # Filter to same category, strictly lower price, and exclude the item itself
    mask = (
        (products_df["category"] == anchor["category"])
        & (products_df["price"] < anchor["price"])
        & (products_df["id"] != product_id)
    ).to_numpy()

    if not np.any(mask):
        return products_df.iloc[0:0].copy()

    candidates_df = products_df.loc[mask].copy()
    candidate_embs = image_embeddings[mask]

    scores = candidate_embs @ anchor_vec
    candidates_df["similarity"] = scores

    reasons = []
    for _, row in candidates_df.iterrows():
        savings = int(anchor["price"] - row["price"])
        parts = [f"Same category ({row['category']})"]
        if row["color"] == anchor["color"]:
            parts.append(f"same color ({row['color']})")
        parts.append(f"{row['similarity'] * 100:.0f}% visual match")
        parts.append(f"save ₹{savings:,}")
        reasons.append(" • ".join(parts))

    candidates_df["match_reason"] = reasons
    return candidates_df.sort_values(by="similarity", ascending=False).head(top_k).reset_index(drop=True)


def search_by_caption(
    query_text: str,
    products_df: pd.DataFrame,
    top_k: int = 9,
    category: Optional[str] = None,
    color: Optional[str] = None,
    max_price: Optional[float] = None,
) -> pd.DataFrame:
    """
    Simple caption-search baseline using TF-IDF over product text fields
    (title + category + color + description).

    Useful as a benchmark against joint image-text embeddings: TF-IDF relies on
    exact keyword overlap, whereas CLIP/SigLIP captures visual semantics.
    """
    mask = apply_filters(products_df, category=category, color=color, max_price=max_price)
    if not np.any(mask):
        return products_df.iloc[0:0].copy()

    filtered_df = products_df.loc[mask].copy()
    corpus = (
        filtered_df["title"].fillna("")
        + " "
        + filtered_df["category"].fillna("")
        + " "
        + filtered_df["color"].fillna("")
        + " "
        + filtered_df["description"].fillna("")
    ).tolist()

    vectorizer = TfidfVectorizer(stop_words="english")
    doc_matrix = vectorizer.fit_transform(corpus)
    query_vec = vectorizer.transform([query_text])

    scores = cosine_similarity(query_vec, doc_matrix).flatten()
    filtered_df["similarity"] = scores
    filtered_df["match_reason"] = [
        f"Caption keyword match ({score * 100:.1f}%)" for score in scores
    ]

    return filtered_df.sort_values(by="similarity", ascending=False).head(top_k).reset_index(drop=True)


def generate_caption(
    image: Union[Image.Image, str, Path],
    model: AutoModel,
    processor: AutoProcessor,
    device: str,
) -> str:
    """
    Generate a lightweight descriptive caption for a product image using
    zero-shot CLIP/SigLIP attribute matching (useful when a catalog image
    has no existing text description).
    """
    colors = ["Black", "White", "Navy", "Red", "Olive", "Tan", "Grey", "Blue"]
    categories = ["Footwear", "Apparel", "Bags", "Watches", "Eyewear", "Accessories", "Electronics"]

    img_vec = embed_image(image, model, processor, device)
    best_color = max(colors, key=lambda c: float(img_vec @ embed_text(f"a {c.lower()} product", model, processor, device)))
    best_cat = max(categories, key=lambda cat: float(img_vec @ embed_text(f"a photo of {cat.lower()}", model, processor, device)))
    return f"{best_color} {best_cat.lower()} item"
