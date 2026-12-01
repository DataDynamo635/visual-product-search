"""
data_setup.py
-------------
Generates a local sample product catalog (300 synthetic products) with metadata,
multi-store price comparisons, clickable store URLs, and category-styled product
images saved to `data/images/`.

How to swap in a real dataset (e.g., Kaggle Fashion Product Images or your own catalog):
1. Prepare a CSV file at `data/products.csv` with these columns:
   - id           : unique product identifier (e.g. "PROD-001")
   - title        : short product name
   - category     : product category (e.g. "Footwear", "Apparel", "Bags")
   - price        : best (lowest) numeric price in INR (integer or float)
   - best_store   : store offering the lowest price (e.g. "Amazon", "Flipkart")
   - product_url  : direct URL to the product or store search page
   - store_offers : JSON string list of {"store": str, "price": int, "url": str}
   - color        : primary color name (e.g. "Black", "Navy")
   - description  : natural-language product description / caption
   - image_path   : path to the product image relative to the project root
2. Place your product images in `data/images/` matching `image_path`.
3. Delete `data/embeddings.npz` (if it exists) so `search_engine.py` recomputes
   embeddings for your new catalog on the next run.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Tuple
from urllib.parse import quote_plus

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

# Directory layout relative to project root
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
IMAGES_DIR = DATA_DIR / "images"
PRODUCTS_CSV = DATA_DIR / "products.csv"

# Supported e-commerce stores for multi-site price comparison
STORES: Dict[str, str] = {
    "Amazon": "https://www.amazon.in/s?k={query}",
    "Flipkart": "https://www.flipkart.com/search?q={query}",
    "Myntra": "https://www.myntra.com/{slug}",
    "Ajio": "https://www.ajio.com/search/?text={query}",
}

# Color palette: name -> (main RGB, accent RGB)
COLORS: Dict[str, Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = {
    "Black": ((34, 34, 38), (90, 90, 98)),
    "White": ((238, 238, 242), (190, 192, 200)),
    "Navy": ((28, 48, 88), (74, 106, 160)),
    "Red": ((188, 42, 48), (230, 98, 102)),
    "Olive": ((85, 102, 58), (132, 148, 96)),
    "Tan": ((186, 138, 92), (220, 180, 136)),
    "Grey": ((124, 128, 134), (176, 180, 186)),
    "Blue": ((48, 112, 198), (106, 162, 230)),
}

# Product templates per category: (style_name, price_range_inr, materials, use_cases)
CATALOG_TEMPLATES: Dict[str, List[Tuple[str, Tuple[int, int], List[str], List[str]]]] = {
    "Footwear": [
        ("Running Sneakers", (1499, 5999), ["breathable mesh", "knit fabric"], ["daily jogging", "gym workouts", "marathon training"]),
        ("Canvas Low-Tops", (899, 2499), ["cotton canvas", "vulcanized rubber"], ["casual outings", "college wear", "weekend walks"]),
        ("Leather Loafers", (2199, 6499), ["full-grain leather", "suede"], ["office wear", "formal events", "smart casual looks"]),
        ("Trail Boots", (2999, 7999), ["waterproof nubuck", "rugged rubber"], ["hiking", "outdoor treks", "monsoon travel"]),
        ("Slip-On Trainers", (1199, 3999), ["stretch knit", "EVA foam"], ["walking", "travel", "everyday errands"]),
    ],
    "Apparel": [
        ("Crewneck T-Shirt", (499, 1499), ["combed cotton", "organic jersey"], ["everyday comfort", "layering", "summer wear"]),
        ("Zip-Up Hoodie", (1299, 3499), ["fleece cotton", "french terry"], ["evening walks", "travel", "cool weather"]),
        ("Denim Jacket", (1999, 4999), ["washed denim", "heavy twill"], ["streetwear", "road trips", "casual layering"]),
        ("Polo Shirt", (799, 2299), ["pique cotton", "stretch knit"], ["smart casual", "workdays", "weekend outings"]),
        ("Chino Trousers", (1299, 3299), ["stretch cotton", "twill weave"], ["office wear", "dinners", "smart casual"]),
    ],
    "Bags": [
        ("Laptop Backpack", (1299, 4499), ["water-resistant nylon", "ripstop polyester"], ["daily commute", "college", "business travel"]),
        ("Tote Bag", (799, 2999), ["heavy canvas", "faux leather"], ["shopping", "work essentials", "day trips"]),
        ("Crossbody Sling", (699, 2499), ["ballistic nylon", "matte PU"], ["city errands", "concerts", "hands-free travel"]),
        ("Weekender Duffel", (1899, 5499), ["waxed canvas", "pebbled leather"], ["weekend getaways", "gym sessions", "short flights"]),
    ],
    "Watches": [
        ("Minimalist Analog Watch", (1499, 5999), ["stainless steel", "mineral glass"], ["office attire", "daily wear", "gifting"]),
        ("Chronograph Sport Watch", (2499, 8999), ["brushed steel", "silicone strap"], ["sports timing", "outdoor use", "active lifestyles"]),
        ("Digital Field Watch", (999, 3999), ["resin case", "nylon strap"], ["trekking", "daily utility", "rugged wear"]),
        ("Smart Fitness Watch", (2999, 9999), ["aluminum alloy", "fluoroelastomer"], ["step tracking", "workouts", "notifications"]),
    ],
    "Eyewear": [
        ("Aviator Sunglasses", (799, 3499), ["metal frame", "polarized lenses"], ["driving", "sunny days", "beach vacations"]),
        ("Wayfarer Sunglasses", (699, 2999), ["acetate frame", "UV400 lenses"], ["everyday sun protection", "city walks", "festivals"]),
        ("Round Retro Glasses", (899, 3299), ["lightweight alloy", "tinted glass"], ["casual styling", "outdoor cafes", "travel"]),
    ],
    "Accessories": [
        ("Baseball Cap", (399, 1199), ["brushed cotton", "twill fabric"], ["sunny afternoons", "running", "casual outfits"]),
        ("Reversible Belt", (599, 1999), ["genuine leather", "textured PU"], ["formal trousers", "jeans", "daily office wear"]),
        ("Bifold Wallet", (499, 2199), ["full-grain leather", "RFID-blocking lining"], ["everyday carry", "travel", "gifting"]),
    ],
    "Electronics": [
        ("Wireless Headphones", (1999, 8999), ["matte ABS", "memory foam"], ["commuting", "focus work", "music"]),
        ("Bluetooth Speaker", (1299, 5499), ["woven fabric", "silicone bumper"], ["home audio", "picnics", "travel"]),
        ("Desk Lamp", (899, 3299), ["anodized aluminum", "diffused LED"], ["reading", "study desks", "late-night work"]),
    ],
}


def _build_store_url(store_name: str, title: str) -> str:
    """Build a clickable e-commerce search URL for the given store and product title."""
    template = STORES[store_name]
    query = quote_plus(title)
    slug = "-".join(title.lower().split())
    return template.format(query=query, slug=slug)


def _draw_product_silhouette(
    draw: ImageDraw.ImageDraw,
    category: str,
    main_rgb: Tuple[int, int, int],
    accent_rgb: Tuple[int, int, int],
    size: int = 224,
) -> None:
    """Draw a clean, recognizable silhouette for each product category."""
    outline = (45, 45, 50)
    cx, cy = size // 2, size // 2

    if category == "Footwear":
        draw.rounded_rectangle([38, 108, 186, 152], radius=18, fill=main_rgb, outline=outline, width=3)
        draw.polygon([(64, 108), (96, 72), (144, 78), (168, 112)], fill=main_rgb, outline=outline)
        draw.rounded_rectangle([36, 146, 190, 164], radius=6, fill=accent_rgb, outline=outline, width=2)
        for x in (102, 118, 134):
            draw.line([(x, 86), (x + 8, 98)], fill=(245, 245, 245), width=3)

    elif category == "Apparel":
        draw.polygon(
            [(68, 52), (156, 52), (192, 92), (168, 116), (152, 98), (152, 178), (72, 178), (72, 98), (56, 116), (32, 92)],
            fill=main_rgb,
            outline=outline,
        )
        draw.arc([92, 42, 132, 70], start=0, end=180, fill=accent_rgb, width=5)
        draw.line([(cx, 72), (cx, 174)], fill=accent_rgb, width=3)

    elif category == "Bags":
        draw.arc([84, 34, 140, 82], start=180, end=360, fill=outline, width=5)
        draw.rounded_rectangle([58, 60, 166, 178], radius=22, fill=main_rgb, outline=outline, width=3)
        draw.rounded_rectangle([74, 112, 150, 162], radius=12, fill=accent_rgb, outline=outline, width=2)
        draw.line([(74, 126), (150, 126)], fill=outline, width=2)

    elif category == "Watches":
        draw.rectangle([94, 28, 130, 196], fill=accent_rgb, outline=outline, width=2)
        draw.ellipse([64, 64, 160, 160], fill=main_rgb, outline=outline, width=4)
        draw.ellipse([76, 76, 148, 148], fill=(245, 246, 248), outline=outline, width=2)
        draw.line([(cx, cy), (cx, cy - 24)], fill=outline, width=3)
        draw.line([(cx, cy), (cx + 20, cy + 8)], fill=main_rgb, width=3)

    elif category == "Eyewear":
        draw.line([(36, 98), (62, 98)], fill=outline, width=4)
        draw.line([(162, 98), (188, 98)], fill=outline, width=4)
        draw.line([(104, 98), (120, 98)], fill=outline, width=4)
        draw.rounded_rectangle([46, 86, 106, 136], radius=16, fill=main_rgb, outline=outline, width=4)
        draw.rounded_rectangle([118, 86, 178, 136], radius=16, fill=main_rgb, outline=outline, width=4)
        draw.line([(56, 98), (74, 98)], fill=accent_rgb, width=3)
        draw.line([(128, 98), (146, 98)], fill=accent_rgb, width=3)

    elif category == "Electronics":
        # Over-ear headphones / speaker geometric silhouette
        draw.arc([56, 42, 168, 146], start=180, end=360, fill=outline, width=8)
        draw.rounded_rectangle([46, 102, 74, 158], radius=12, fill=main_rgb, outline=outline, width=3)
        draw.rounded_rectangle([150, 102, 178, 158], radius=12, fill=main_rgb, outline=outline, width=3)
        draw.rounded_rectangle([54, 114, 68, 146], radius=6, fill=accent_rgb)
        draw.rounded_rectangle([156, 114, 170, 146], radius=6, fill=accent_rgb)

    else:  # Accessories
        draw.chord([44, 62, 180, 166], start=180, end=360, fill=main_rgb, outline=outline, width=3)
        draw.rounded_rectangle([38, 112, 186, 136], radius=10, fill=accent_rgb, outline=outline, width=3)
        draw.ellipse([104, 54, 120, 70], fill=accent_rgb, outline=outline, width=2)


def generate_product_image(
    save_path: Path,
    category: str,
    color_name: str,
    product_id: str,
    size: int = 224,
) -> None:
    """Create a 224x224 placeholder product image with a distinct silhouette and color."""
    main_rgb, accent_rgb = COLORS[color_name]

    img = Image.new("RGB", (size, size), color=(246, 247, 250))
    draw = ImageDraw.Draw(img)
    draw.ellipse([48, 172, 176, 192], fill=(226, 228, 234))

    _draw_product_silhouette(draw, category, main_rgb, accent_rgb, size=size)

    font = ImageFont.load_default()
    draw.text((10, size - 20), f"{product_id} | {color_name}", fill=(120, 124, 132), font=font)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(save_path, format="PNG")


def generate_catalog(num_products: int = 300, seed: int = 42, force: bool = False) -> pd.DataFrame:
    """
    Generate a synthetic product catalog with multi-store price comparisons
    and save `data/products.csv` + `data/images/*.png`.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    if PRODUCTS_CSV.exists() and not force:
        return pd.read_csv(PRODUCTS_CSV)

    rng = random.Random(seed)
    color_names = list(COLORS.keys())
    categories = list(CATALOG_TEMPLATES.keys())
    store_names = list(STORES.keys())

    rows = []
    for idx in range(1, num_products + 1):
        product_id = f"PROD-{idx:03d}"
        category = categories[(idx - 1) % len(categories)]
        style_name, (min_p, max_p), materials, use_cases = rng.choice(CATALOG_TEMPLATES[category])
        color = rng.choice(color_names)
        material = rng.choice(materials)
        use_case = rng.choice(use_cases)

        raw_price = rng.randint(min_p, max_p)
        base_price = max(299, (raw_price // 50) * 50 - 1)

        adjectives = ["Classic", "Urban", "Essential", "Pro", "Everyday", "Signature", "Lightweight", "Studio", "Apex", "Metro"]
        adj = rng.choice(adjectives)
        title = f"{color} {adj} {style_name}"

        description = (
            f"{color} {style_name.lower()} crafted from {material}. "
            f"Designed for {use_case} with a clean {adj.lower()} finish."
        )

        # Generate multi-store offers (3 to 4 stores per product)
        selected_stores = rng.sample(store_names, k=rng.randint(3, len(store_names)))
        offers = []
        for store in selected_stores:
            # Vary price by -5% to +18% across sites
            multiplier = rng.uniform(0.95, 1.18)
            store_price = max(249, int((base_price * multiplier) // 50) * 50 - 1)
            offers.append(
                {
                    "store": store,
                    "price": store_price,
                    "url": _build_store_url(store, title),
                }
            )

        offers.sort(key=lambda o: o["price"])
        best_offer = offers[0]

        rel_image_path = f"data/images/{product_id}.png"
        abs_image_path = PROJECT_ROOT / rel_image_path
        generate_product_image(abs_image_path, category, color, product_id)

        rows.append(
            {
                "id": product_id,
                "title": title,
                "category": category,
                "price": int(best_offer["price"]),
                "best_store": best_offer["store"],
                "product_url": best_offer["url"],
                "store_offers": json.dumps(offers),
                "color": color,
                "description": description,
                "image_path": rel_image_path,
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(PRODUCTS_CSV, index=False)
    return df


if __name__ == "__main__":
    catalog_df = generate_catalog(num_products=300, force=True)
    print(f"Generated {len(catalog_df)} products in {PRODUCTS_CSV}")
    print(f"Saved product images to {IMAGES_DIR}")
    print("\nSample rows:")
    print(catalog_df[["id", "title", "category", "price", "best_store", "product_url"]].head(5).to_string(index=False))
