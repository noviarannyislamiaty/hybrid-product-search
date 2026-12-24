from hybrid_search.catalog import CATEGORIES, COLORS, generate_catalog, load_catalog, save_catalog
from hybrid_search.text import stem, tokenize


def test_catalog_is_deterministic():
    a = generate_catalog(50, seed=3)
    b = generate_catalog(50, seed=3)
    assert [p.title for p in a] == [p.title for p in b]


def test_catalog_fields_valid(products):
    assert len(products) == 1500
    assert len({p.id for p in products}) == 1500
    for p in products:
        assert p.category in CATEGORIES
        assert p.color_shade in COLORS[p.color]
        assert p.material in CATEGORIES[p.category]["materials"]
        lo, hi = CATEGORIES[p.category]["price"]
        assert lo - 1 <= p.price <= hi
        assert p.stock >= 0 and 0 < p.margin < 1


def test_catalog_has_out_of_stock_items(products):
    oos = sum(p.stock == 0 for p in products) / len(products)
    assert 0.05 < oos < 0.3


def test_csv_roundtrip(tmp_path):
    prods = generate_catalog(20, seed=1)
    path = tmp_path / "c.csv"
    save_catalog(prods, path)
    assert load_catalog(path) == prods


def test_stem_plurals():
    assert stem("lamps") == "lamp"
    assert stem("bookcases") == "bookcase"
    assert stem("glass") == "glass"
    assert stem("berries") == "berry"


def test_tokenize_drops_stopwords():
    assert tokenize("A Lamp for the Bedroom") == ["lamp", "bedroom"]
