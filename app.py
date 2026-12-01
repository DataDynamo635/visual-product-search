"""
app.py
------
Streamlit web application for Visual Product Search.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st
from PIL import Image

from data_setup import PROJECT_ROOT
from evaluate import run_evaluation
from search_engine import (
    build_and_cache_embeddings,
    find_similar_cheaper,
    load_catalog,
    load_model,
    search_by_caption,
    search_by_image,
    search_by_text,
    search_combined,
)

st.set_page_config(
    page_title="Visual Product Search",
    page_icon="🔍",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading vision-language model...")
def get_model_bundle():
    """Load and cache the CLIP/SigLIP model and processor across reruns."""
    return load_model()


@st.cache_resource(show_spinner="Loading product catalog & embeddings...")
def get_catalog_and_embeddings():
    """Load catalog CSV and cached embeddings (building them if needed)."""
    products_df = load_catalog()
    model, processor, device = get_model_bundle()
    image_embeddings, text_embeddings = build_and_cache_embeddings(
        products_df, model, processor, device
    )
    return products_df, image_embeddings, text_embeddings


def render_product_grid(df: pd.DataFrame, key_prefix: str = "main") -> None:
    """Render product cards in a 3-column grid with a 'Similar but cheaper' button."""
    if df.empty:
        st.info("No products matched your search and filters. Try broadening your criteria.")
        return

    cols_per_row = 3
    for start in range(0, len(df), cols_per_row):
        cols = st.columns(cols_per_row)
        for col_idx, (_, row) in enumerate(df.iloc[start : start + cols_per_row].iterrows()):
            with cols[col_idx]:
                with st.container(border=True):
                    img_path = PROJECT_ROOT / str(row["image_path"])
                    if img_path.exists():
                        st.image(Image.open(img_path))
                    else:
                        st.warning(f"Image not found: {row['image_path']}")

                    st.subheader(row["title"], anchor=False)
                    st.caption(f"{row['category']} • {row['color']} • ID: `{row['id']}`")

                    best_store = row.get("best_store", "Store")
                    product_url = row.get("product_url", "")
                    if product_url:
                        st.markdown(
                            f"**₹{int(row['price']):,}** · Best on **{best_store}** · "
                            f"[Visit {best_store} ↗]({product_url})"
                        )
                    else:
                        st.markdown(f"**₹{int(row['price']):,}**")

                    # Multi-site price comparison
                    raw_offers = row.get("store_offers", "")
                    if isinstance(raw_offers, str) and raw_offers.strip():
                        try:
                            offers = json.loads(raw_offers)
                            if len(offers) > 1:
                                with st.expander(f"Compare prices ({len(offers)} sites)"):
                                    for offer in offers:
                                        st.markdown(
                                            f"- **{offer['store']}**: ₹{int(offer['price']):,} "
                                            f"([Buy ↗]({offer['url']}))"
                                        )
                        except json.JSONDecodeError:
                            pass

                    if "similarity" in row:
                        st.progress(
                            min(max(float(row["similarity"]), 0.0), 1.0),
                            text=f"Similarity: {float(row['similarity']) * 100:.1f}%",
                        )

                    if "match_reason" in row:
                        st.caption(row["match_reason"])

                    if st.button(
                        "Similar but cheaper",
                        key=f"{key_prefix}_cheaper_{row['id']}",
                        use_container_width=True,
                    ):
                        st.session_state["selected_cheaper_id"] = row["id"]


def main() -> None:
    st.title("🔍 Visual Product Search")
    st.caption(
        "Multimodal e-commerce search powered by local vision-language embeddings "
        "(Text, Photo Upload, or Photo + Text)."
    )

    model, processor, device = get_model_bundle()
    products_df, image_embeddings, _ = get_catalog_and_embeddings()

    # --- Sidebar Filters ---
    st.sidebar.header("Filters")
    categories = ["All"] + sorted(products_df["category"].unique().tolist())
    colors = ["All"] + sorted(products_df["color"].unique().tolist())
    max_catalog_price = int(products_df["price"].max())

    selected_category = st.sidebar.selectbox("Category", categories)
    selected_color = st.sidebar.selectbox("Color", colors)
    selected_max_price = st.sidebar.slider(
        "Max Price (₹)",
        min_value=300,
        max_value=max_catalog_price,
        value=max_catalog_price,
        step=100,
    )
    top_k = st.sidebar.slider("Max Results", min_value=3, max_value=18, value=9, step=3)

    st.sidebar.divider()
    st.sidebar.caption(f"Catalog size: **{len(products_df)}** products | Device: `{device}`")

    # --- Main Tabs ---
    tab_search, tab_eval = st.tabs(["🔎 Product Search", "📊 Evaluation Summary"])

    with tab_search:
        search_mode = st.radio(
            "Search Mode",
            options=["Text", "Photo Upload", "Photo + Text"],
            horizontal=True,
        )

        query_text = ""
        uploaded_image = None
        image_weight = 0.6

        compare_caption = False
        if search_mode in ("Text", "Photo + Text"):
            query_text = st.text_input(
                "Describe what you're looking for",
                placeholder="e.g., red running sneakers, black leather watch, navy backpack...",
            )
        if search_mode == "Text":
            compare_caption = st.checkbox(
                "Compare with Caption Search (TF-IDF baseline)",
                value=False,
                help="Show Joint Image-Text Search side-by-side with keyword-based Caption Search.",
            )

        if search_mode in ("Photo Upload", "Photo + Text"):
            uploaded_file = st.file_uploader(
                "Upload a reference product photo",
                type=["png", "jpg", "jpeg", "webp"],
            )
            if uploaded_file is not None:
                uploaded_image = Image.open(uploaded_file).convert("RGB")
                st.image(uploaded_image, caption="Query Image", width=180)

        if search_mode == "Photo + Text":
            image_weight = st.slider(
                "Photo vs. Text Weight",
                min_value=0.1,
                max_value=0.9,
                value=0.6,
                step=0.1,
                help="Higher values prioritize visual similarity to the photo; lower values prioritize the text.",
            )

        # Execute search based on mode
        results_df = pd.DataFrame()
        if search_mode == "Text":
            if query_text.strip():
                results_df = search_by_text(
                    query_text=query_text.strip(),
                    products_df=products_df,
                    image_embeddings=image_embeddings,
                    model=model,
                    processor=processor,
                    device=device,
                    top_k=top_k,
                    category=selected_category,
                    color=selected_color,
                    max_price=selected_max_price,
                )
            else:
                st.info("Enter a text query above to search the catalog.")
        elif search_mode == "Photo Upload":
            if uploaded_image is not None:
                results_df = search_by_image(
                    query_image=uploaded_image,
                    products_df=products_df,
                    image_embeddings=image_embeddings,
                    model=model,
                    processor=processor,
                    device=device,
                    top_k=top_k,
                    category=selected_category,
                    color=selected_color,
                    max_price=selected_max_price,
                )
            else:
                st.info("Upload a product image above to find visually similar items.")
        else:  # Photo + Text
            if uploaded_image is not None and query_text.strip():
                results_df = search_combined(
                    query_image=uploaded_image,
                    query_text=query_text.strip(),
                    products_df=products_df,
                    image_embeddings=image_embeddings,
                    model=model,
                    processor=processor,
                    device=device,
                    image_weight=image_weight,
                    top_k=top_k,
                    category=selected_category,
                    color=selected_color,
                    max_price=selected_max_price,
                )
            else:
                st.info("Provide both an uploaded photo and a text refinement query.")

        # Show "Similar but cheaper" drawer if triggered
        selected_id = st.session_state.get("selected_cheaper_id")
        if selected_id:
            anchor_rows = products_df[products_df["id"] == selected_id]
            if not anchor_rows.empty:
                anchor = anchor_rows.iloc[0]
                with st.expander(
                    f"💸 Similar but cheaper alternatives for: {anchor['title']} (₹{int(anchor['price']):,})",
                    expanded=True,
                ):
                    if st.button("Close alternatives", key="close_cheaper"):
                        st.session_state["selected_cheaper_id"] = None
                        st.rerun()

                    cheaper_df = find_similar_cheaper(
                        product_id=selected_id,
                        products_df=products_df,
                        image_embeddings=image_embeddings,
                        top_k=3,
                    )
                    if cheaper_df.empty:
                        st.warning("No lower-priced items found in the same category.")
                    else:
                        render_product_grid(cheaper_df, key_prefix="cheaper")

        if not results_df.empty:
            if search_mode == "Text" and compare_caption and query_text.strip():
                caption_df = search_by_caption(
                    query_text=query_text.strip(),
                    products_df=products_df,
                    top_k=top_k,
                    category=selected_category,
                    color=selected_color,
                    max_price=selected_max_price,
                )
                col_joint, col_cap = st.columns(2)
                with col_joint:
                    st.subheader(f"Joint Image-Text Search ({len(results_df)})")
                    render_product_grid(results_df, key_prefix="joint_cmp")
                with col_cap:
                    st.subheader(f"Caption / Description Search ({len(caption_df)})")
                    render_product_grid(caption_df, key_prefix="cap_cmp")
            else:
                st.subheader(f"Top {len(results_df)} Results")
                render_product_grid(results_df, key_prefix="search")

    with tab_eval:
        st.subheader("Retrieval Benchmark: Joint Image-Text vs. Caption Search")
        st.write(
            "Compares **CLIP Joint Image-Text Search** against a **TF-IDF Caption Baseline** "
            "on 10 sample queries using **Recall@5** and **MRR**."
        )

        if st.button("Run Benchmark Now", type="primary"):
            with st.spinner("Evaluating queries..."):
                summary_df, details_df = run_evaluation(
                    products_df=products_df,
                    image_embeddings=image_embeddings,
                    model=model,
                    processor=processor,
                    device=device,
                )
                st.session_state["eval_summary"] = summary_df
                st.session_state["eval_details"] = details_df

        if "eval_summary" in st.session_state:
            st.dataframe(st.session_state["eval_summary"], use_container_width=True, hide_index=True)
            with st.expander("Per-Query Breakdown"):
                st.dataframe(st.session_state["eval_details"], use_container_width=True, hide_index=True)
        else:
            st.info("Click **Run Benchmark Now** to compute live Recall@5 and MRR metrics.")


if __name__ == "__main__":
    main()
