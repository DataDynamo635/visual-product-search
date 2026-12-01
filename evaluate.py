"""
evaluate.py
-----------
Runnable evaluation script comparing:
1. Joint image-text embedding search (CLIP/SigLIP text query -> product image embeddings)
2. Caption/description text search (TF-IDF baseline over product text fields)

Metrics computed:
- Recall@5 : Fraction of queries where at least one ground-truth product appears in the top 5.
- MRR      : Mean Reciprocal Rank (1 / rank of the first relevant product in top K, else 0).

Usage:
    python evaluate.py
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from search_engine import (
    build_and_cache_embeddings,
    load_catalog,
    load_model,
    search_by_caption,
    search_by_text,
)


def build_benchmark_queries(products_df: pd.DataFrame) -> List[Dict]:
    """
    Create a small, reproducible benchmark of natural-language queries paired with
    ground-truth relevant product IDs from the catalog.

    Includes both direct attribute queries (e.g., "black backpack") and
    paraphrased/visual queries (e.g., "crimson athletic footwear") to highlight
    where joint image-text embeddings outperform exact keyword matching.
    """
    specs = [
        ("red running sneakers", lambda df: (df["category"] == "Footwear") & (df["color"] == "Red")),
        ("crimson athletic footwear", lambda df: (df["category"] == "Footwear") & (df["color"] == "Red")),
        ("black leather watch", lambda df: (df["category"] == "Watches") & (df["color"] == "Black")),
        ("navy travel backpack", lambda df: (df["category"] == "Bags") & (df["color"] == "Navy")),
        ("white casual t-shirt", lambda df: (df["category"] == "Apparel") & (df["color"] == "White")),
        ("olive outdoor jacket or hoodie", lambda df: (df["category"] == "Apparel") & (df["color"] == "Olive")),
        ("tan sunglasses for driving", lambda df: (df["category"] == "Eyewear") & (df["color"] == "Tan")),
        ("blue everyday cap or accessory", lambda df: (df["category"] == "Accessories") & (df["color"] == "Blue")),
        ("grey minimalist wristwatch", lambda df: (df["category"] == "Watches") & (df["color"] == "Grey")),
        ("black canvas tote or bag", lambda df: (df["category"] == "Bags") & (df["color"] == "Black")),
    ]

    benchmark = []
    for query, predicate in specs:
        relevant_ids = products_df.loc[predicate(products_df), "id"].astype(str).tolist()
        if relevant_ids:
            benchmark.append({"query": query, "relevant_ids": relevant_ids})
    return benchmark


def compute_recall_at_k(ranked_ids: List[str], relevant_ids: List[str], k: int = 5) -> float:
    """Return 1.0 if any relevant ID appears in the top-k results, else 0.0."""
    top_k = set(ranked_ids[:k])
    return 1.0 if any(rid in top_k for rid in relevant_ids) else 0.0


def compute_reciprocal_rank(ranked_ids: List[str], relevant_ids: List[str], k: int = 10) -> float:
    """Return 1 / (1-based rank) of the first relevant item within top-k, else 0.0."""
    relevant_set = set(relevant_ids)
    for rank, pid in enumerate(ranked_ids[:k], start=1):
        if pid in relevant_set:
            return 1.0 / rank
    return 0.0


def run_evaluation(
    products_df: pd.DataFrame | None = None,
    image_embeddings: np.ndarray | None = None,
    model=None,
    processor=None,
    device: str | None = None,
    top_k: int = 10,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run the benchmark comparing Joint Image-Text Search vs. Caption Search.

    Returns:
        summary_df : Aggregate Recall@5 and MRR for each method.
        details_df : Per-query breakdown.
    """
    if products_df is None:
        products_df = load_catalog()

    if model is None or processor is None or device is None:
        model, processor, device = load_model()

    if image_embeddings is None:
        image_embeddings, _ = build_and_cache_embeddings(
            products_df, model, processor, device
        )

    benchmark = build_benchmark_queries(products_df)
    detail_rows = []

    for item in benchmark:
        query = item["query"]
        relevant_ids = item["relevant_ids"]

        # 1. Joint image-text embedding search
        joint_results = search_by_text(
            query_text=query,
            products_df=products_df,
            image_embeddings=image_embeddings,
            model=model,
            processor=processor,
            device=device,
            top_k=top_k,
        )
        joint_ids = joint_results["id"].astype(str).tolist()
        joint_r5 = compute_recall_at_k(joint_ids, relevant_ids, k=5)
        joint_mrr = compute_reciprocal_rank(joint_ids, relevant_ids, k=top_k)

        # 2. Caption / description TF-IDF baseline
        caption_results = search_by_caption(
            query_text=query,
            products_df=products_df,
            top_k=top_k,
        )
        caption_ids = caption_results["id"].astype(str).tolist()
        caption_r5 = compute_recall_at_k(caption_ids, relevant_ids, k=5)
        caption_mrr = compute_reciprocal_rank(caption_ids, relevant_ids, k=top_k)

        detail_rows.append(
            {
                "Query": query,
                "Relevant Count": len(relevant_ids),
                "Joint Recall@5": joint_r5,
                "Joint MRR": round(joint_mrr, 3),
                "Caption Recall@5": caption_r5,
                "Caption MRR": round(caption_mrr, 3),
            }
        )

    details_df = pd.DataFrame(detail_rows)

    summary_df = pd.DataFrame(
        [
            {
                "Method": "Joint Image-Text Search (CLIP)",
                "Recall@5": round(float(details_df["Joint Recall@5"].mean()), 3),
                "MRR": round(float(details_df["Joint MRR"].mean()), 3),
            },
            {
                "Method": "Caption / Description Search (TF-IDF)",
                "Recall@5": round(float(details_df["Caption Recall@5"].mean()), 3),
                "MRR": round(float(details_df["Caption MRR"].mean()), 3),
            },
        ]
    )

    return summary_df, details_df


if __name__ == "__main__":
    print("Running retrieval evaluation...")
    summary, details = run_evaluation()

    print("\n=== Evaluation Summary ===")
    print(summary.to_string(index=False))

    print("\n=== Per-Query Breakdown ===")
    print(details.to_string(index=False))
