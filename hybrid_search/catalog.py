"""Synthetic home-goods catalog generator.

Everything here is invented: collection names are generic words, there are no
real brands, and prices/stock/margins are drawn from seeded random ranges.
The generator deliberately varies vocabulary (e.g. "navy" vs "blue",
"couch" vs "sofa") so that pure keyword matching is not trivially perfect.
"""
from __future__ import annotations

import csv
import random
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Dict, List

# category -> configuration. `nouns` are the title words used for the category.
CATEGORIES: Dict[str, dict] = {
    "sofa": dict(nouns=["Sofa", "Couch", "Settee"], dept="Furniture", room="living room",
                 price=(299, 1499), materials=["velvet", "linen", "leather", "cotton"]),
    "armchair": dict(nouns=["Armchair", "Accent Chair", "Lounge Chair"], dept="Furniture",
                     room="living room", price=(149, 699), materials=["velvet", "linen", "leather", "rattan"]),
    "coffee table": dict(nouns=["Coffee Table", "Cocktail Table"], dept="Furniture", room="living room",
                         price=(89, 599), materials=["oak", "glass", "marble", "metal"]),
    "dining chair": dict(nouns=["Dining Chair", "Side Chair"], dept="Furniture", room="dining room",
                         price=(49, 299), materials=["oak", "metal", "rattan", "velvet"]),
    "bookshelf": dict(nouns=["Bookshelf", "Bookcase", "Shelving Unit"], dept="Furniture", room="study",
                      price=(79, 499), materials=["oak", "pine", "metal"]),
    "desk": dict(nouns=["Desk", "Writing Desk", "Work Table"], dept="Furniture", room="home office",
                 price=(119, 649), materials=["oak", "pine", "metal", "glass"]),
    "bed frame": dict(nouns=["Bed Frame", "Platform Bed"], dept="Furniture", room="bedroom",
                      price=(249, 1199), materials=["oak", "pine", "metal", "velvet", "linen"]),
    "floor lamp": dict(nouns=["Floor Lamp", "Standing Lamp", "Floor Light"], dept="Lighting",
                       room="living room", price=(39, 249), materials=["metal", "brass", "rattan"]),
    "table lamp": dict(nouns=["Table Lamp", "Desk Lamp", "Bedside Lamp"], dept="Lighting", room="bedroom",
                       price=(19, 159), materials=["ceramic", "metal", "brass", "glass"]),
    "rug": dict(nouns=["Rug", "Area Rug", "Carpet"], dept="Textiles", room="living room",
                price=(39, 699), materials=["wool", "jute", "cotton", "polyester"]),
    "curtain": dict(nouns=["Curtain", "Drape", "Window Panel"], dept="Textiles", room="bedroom",
                    price=(19, 149), materials=["linen", "cotton", "velvet", "polyester"]),
    "duvet cover": dict(nouns=["Duvet Cover", "Comforter Cover"], dept="Bedding", room="bedroom",
                        price=(39, 229), materials=["cotton", "linen", "bamboo"]),
    "throw blanket": dict(nouns=["Throw Blanket", "Throw", "Blanket"], dept="Textiles", room="living room",
                          price=(19, 149), materials=["wool", "cotton", "fleece"]),
    "throw pillow": dict(nouns=["Throw Pillow", "Cushion", "Accent Pillow"], dept="Textiles",
                         room="living room", price=(12, 79), materials=["velvet", "linen", "cotton", "wool"]),
    "bath towel": dict(nouns=["Bath Towel", "Towel Set"], dept="Bath", room="bathroom",
                       price=(9, 89), materials=["cotton", "bamboo"]),
    "mug": dict(nouns=["Mug", "Coffee Cup"], dept="Kitchen", room="kitchen",
                price=(6, 39), materials=["ceramic", "stoneware", "glass"]),
    "dinner plate": dict(nouns=["Dinner Plate", "Plate Set"], dept="Kitchen", room="dining room",
                         price=(12, 119), materials=["ceramic", "stoneware", "porcelain"]),
    "frying pan": dict(nouns=["Frying Pan", "Skillet", "Saute Pan"], dept="Kitchen", room="kitchen",
                       price=(19, 189), materials=["cast iron", "stainless steel", "aluminum"]),
    "knife set": dict(nouns=["Knife Set", "Knife Block"], dept="Kitchen", room="kitchen",
                      price=(29, 249), materials=["stainless steel", "oak"]),
    "storage basket": dict(nouns=["Storage Basket", "Storage Bin", "Hamper"], dept="Storage",
                           room="bedroom", price=(9, 89), materials=["rattan", "jute", "cotton", "plastic"]),
    "wall mirror": dict(nouns=["Wall Mirror", "Mirror"], dept="Decor", room="hallway",
                        price=(29, 349), materials=["metal", "oak", "brass", "rattan"]),
    "vase": dict(nouns=["Vase", "Flower Vase"], dept="Decor", room="living room",
                 price=(9, 119), materials=["glass", "ceramic", "stoneware"]),
    "scented candle": dict(nouns=["Scented Candle", "Candle"], dept="Decor", room="living room",
                           price=(8, 59), materials=["soy wax", "beeswax"]),
    "wall clock": dict(nouns=["Wall Clock", "Clock"], dept="Decor", room="kitchen",
                       price=(15, 129), materials=["oak", "metal", "brass"]),
}

# canonical colour -> shade names that appear in titles
COLORS: Dict[str, List[str]] = {
    "blue": ["blue", "navy", "cobalt"],
    "green": ["green", "sage", "olive"],
    "grey": ["grey", "charcoal", "slate"],
    "white": ["white", "ivory", "cream"],
    "black": ["black", "onyx"],
    "red": ["red", "terracotta", "rust"],
    "yellow": ["yellow", "mustard", "ochre"],
    "pink": ["pink", "blush"],
    "brown": ["brown", "walnut", "tan"],
    "beige": ["beige", "oatmeal", "sand"],
}

STYLES = ["modern", "rustic", "scandinavian", "industrial", "boho", "minimalist", "farmhouse", "coastal"]

# Generic invented collection names (common English words, not brands).
COLLECTIONS = ["Aster", "Harbor", "Meadow", "Juniper", "Willow", "Cedar", "Pebble", "Linden",
               "Hollow", "Saffron", "Tidal", "Ember", "Clover", "Marlow", "Quill", "Fable"]

FEATURES = {
    "Furniture": ["solid frame", "easy assembly", "scratch-resistant finish", "rounded edges",
                  "removable cushions", "adjustable feet"],
    "Lighting": ["warm white bulb included", "dimmable", "fabric shade", "inline switch",
                 "energy-efficient LED", "weighted base"],
    "Textiles": ["machine washable", "soft hand feel", "fade-resistant dye", "hidden zipper",
                 "non-slip backing", "pre-washed for softness"],
    "Bedding": ["breathable weave", "button closure", "corner ties", "machine washable",
                "pre-washed for softness"],
    "Bath": ["quick-dry", "highly absorbent", "plush loops", "machine washable"],
    "Kitchen": ["dishwasher safe", "microwave safe", "oven safe", "induction compatible",
                "ergonomic handle", "even heat distribution"],
    "Storage": ["foldable", "reinforced handles", "removable liner", "stackable"],
    "Decor": ["ready to hang", "hand finished", "gift ready", "long burn time", "silent movement"],
}


@dataclass
class Product:
    id: str
    title: str
    description: str
    category: str
    department: str
    color: str
    color_shade: str
    material: str
    style: str
    price: float
    stock: int
    margin: float
    rating: float
    review_count: int
    collection: str

    @property
    def in_stock(self) -> bool:
        return self.stock > 0

    def search_text(self) -> str:
        """Text indexed for retrieval. Title is repeated to act as a field boost."""
        attrs = f"{self.category} {self.material} {self.style} {self.color_shade}"
        return f"{self.title} {self.title} {self.description} {attrs}"


def _make_product(rng: random.Random, idx: int) -> Product:
    category = rng.choice(list(CATEGORIES))
    cfg = CATEGORIES[category]
    noun = rng.choice(cfg["nouns"])
    color = rng.choice(list(COLORS))
    shade = rng.choice(COLORS[color])
    material = rng.choice(cfg["materials"])
    style = rng.choice(STYLES)
    collection = rng.choice(COLLECTIONS)

    parts = [collection]
    if rng.random() < 0.5:
        parts.append(style.title())
    parts.append(shade.title())
    material_in_title = rng.random() < 0.7
    if material_in_title:
        parts.append(material.title())
    parts.append(noun)
    title = " ".join(parts)

    lo, hi = cfg["price"]
    # log-uniform-ish price, rounded to .99
    price = round(lo * (hi / lo) ** rng.random()) - 0.01
    price = max(price, 4.99)

    feats = rng.sample(FEATURES[cfg["dept"]], k=min(2, len(FEATURES[cfg["dept"]])))
    sentences = [
        f"A {style} {noun.lower()} for the {cfg['room']}.",
        f"Features {feats[0]} and {feats[1]}.",
    ]
    if not material_in_title:
        sentences.append(f"Made from {material}.")
    if shade != color and rng.random() < 0.5:
        sentences.append(f"A {color}-toned shade that pairs well with neutral decor.")
    if rng.random() < 0.3:
        sentences.append("Part of the " + collection + " collection.")
    description = " ".join(sentences)

    stock = 0 if rng.random() < 0.15 else rng.randint(1, 120)
    margin = round(rng.uniform(0.08, 0.55), 2)
    rating = round(min(5.0, max(1.5, rng.gauss(4.1, 0.5))), 1)
    review_count = int(rng.expovariate(1 / 80))
    return Product(
        id=f"P{idx:05d}", title=title, description=description, category=category,
        department=cfg["dept"], color=color, color_shade=shade, material=material, style=style,
        price=float(price), stock=stock, margin=margin, rating=rating,
        review_count=review_count, collection=collection,
    )


def generate_catalog(n: int = 1500, seed: int = 7) -> List[Product]:
    rng = random.Random(seed)
    return [_make_product(rng, i + 1) for i in range(n)]


_FIELD_TYPES = {f.name: f.type for f in fields(Product)}


def save_catalog(products: List[Product], path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(_FIELD_TYPES))
        writer.writeheader()
        for p in products:
            writer.writerow(asdict(p))


def load_catalog(path: Path | str) -> List[Product]:
    out = []
    with Path(path).open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            row["price"] = float(row["price"])
            row["stock"] = int(row["stock"])
            row["margin"] = float(row["margin"])
            row["rating"] = float(row["rating"])
            row["review_count"] = int(row["review_count"])
            out.append(Product(**row))
    return out
