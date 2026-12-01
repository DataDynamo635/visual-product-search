# Visual Product Search

A clean, lightweight, local-first **multimodal product search** app built with Python, CLIP/SigLIP (`transformers`), `numpy`, `scikit-learn`, and `streamlit`.

Shoppers can search an e-commerce catalog by **Text**, **Photo Upload**, or **Photo + Text** (e.g., *"like this shoe, but in black"*), filter by **Category**, **Color**, and **Max Price (₹)**, and discover **Similar but cheaper** alternatives with human-readable match explanations.

---

## Why This Project Is Useful

- **Solves the vocabulary gap:** Users often know *what* something looks like without knowing the exact product title or keywords.
- **Multimodal refinement:** Combining a reference photo with a short text modifier (`image_weight * img_vec + (1 - image_weight) * txt_vec`) lets users steer visual search with natural language.
- **Zero external infrastructure:** Runs completely locally on a standard laptop (CPU or GPU) using `numpy` cosine similarity and disk-cached embeddings (`data/embeddings.npz`)—no Docker, vector DB servers, or background daemons required.

---

## Architecture Overview

The pipeline is split into two simple stages:

### 1. Offline Indexing & Caching (`data_setup.py` + `search_engine.py`)
1. `data_setup.py` generates a 120-item sample catalog (`data/products.csv`) with category-styled placeholder images (`data/images/*.png`).
2. `build_and_cache_embeddings()` encodes every product image and description with a pretrained vision-language model (`openai/clip-vit-base-patch32` by default, or `google/siglip-base-patch16-224`), L2-normalizes the vectors, and saves them to `data/embeddings.npz`.
3. Subsequent startups load the cached `.npz` file directly from disk in milliseconds.

### 2. Online Multimodal Search & Filtering (`search_engine.py` + `app.py`)
1. **Encode Query:** Encode the user's text query, uploaded photo, or weighted blend of both into an L2-normalized vector.
2. **Pre-Filter Metadata:** Apply `category`, `color`, and `max_price` filters *before* ranking so results always respect user constraints.
3. **Rank by Cosine Similarity:** Since all vectors are L2-normalized, cosine similarity reduces to a fast matrix-vector dot product (`filtered_embs @ query_vec`).
4. **Explain & Compare:** `find_similar_cheaper()` finds lower-priced items in the same category and generates a concise match reason (shared category, color, visual similarity %, and ₹ savings).

---

## Project Structure

```text
visual-product-search/
├── requirements.txt   # Lightweight Python dependencies
├── data_setup.py      # Generates sample catalog (data/products.csv + data/images/)
├── search_engine.py   # Model loading, embedding cache, multimodal search, TF-IDF baseline
├── evaluate.py        # Computes Recall@5 and MRR comparing Joint vs. Caption search
├── app.py             # Streamlit web UI
└── README.md          # Project documentation
```

---

## Setup & Run Commands

1. **Install dependencies** (recommended inside a virtual environment):
   ```bash
   pip install -r requirements.txt
   ```

2. **Generate the sample product catalog & images:**
   ```bash
   python data_setup.py
   ```

3. **Launch the Streamlit web app:**
   ```bash
   streamlit run app.py
   ```

4. **Run the retrieval evaluation benchmark:**
   ```bash
   python evaluate.py
   ```

---

## Joint Image-Text Search vs. Caption Search

| Dimension | Joint Image-Text Search (CLIP / SigLIP) | Caption / Description Search (TF-IDF) |
| :--- | :--- | :--- |
| **How it works** | Maps images and text into a shared embedding space and compares vectors via cosine similarity. | Matches exact keywords/n-grams between the query and product text fields (`title`, `description`). |
| **Visual queries** | Supports photo-only and photo + text search natively. | Cannot search using an uploaded photo. |
| **Synonyms & phrasing** | Understands semantic similarity (e.g., *"crimson athletic footwear"* matches red running sneakers). | Fails when the query uses different words than the catalog description. |
| **Speed & compute** | Requires a neural forward pass for the query (fast on CPU for single queries; catalog is cached). | Very fast lexical lookup, zero neural model needed. |
