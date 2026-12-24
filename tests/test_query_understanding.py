import pytest

from hybrid_search.query import detect_categories, edit_distance, expand_terms, parse_filters
from hybrid_search.text import tokenize


@pytest.mark.parametrize("a,b,d", [("kitten", "sitting", 3), ("velvet", "velvat", 1),
                                   ("ab", "ba", 1), ("", "abc", 3), ("same", "same", 0)])
def test_edit_distance(a, b, d):
    assert edit_distance(a, b) == d


def test_edit_distance_early_exit():
    assert edit_distance("abcdefgh", "zzzzzzzz", max_dist=2) == 3


def test_spell_correction(engine):
    corrected, changes = engine.parser.spell.correct("cofee tabel marbel")
    assert corrected == "coffee table marble"
    assert changes == {"cofee": "coffee", "tabel": "table", "marbel": "marble"}


def test_spell_keeps_known_and_numbers(engine):
    assert engine.parser.spell.correct("rug 120")[0] == "rug 120"


def test_synonym_expansion_downweights():
    terms = expand_terms(["couch"], weight=0.5)
    assert terms["couch"] == 1.0 and terms["sofa"] == 0.5 and terms["settee"] == 0.5


def test_parse_max_price_and_stock():
    f, text = parse_filters("rug under $100 in stock")
    assert f.max_price == 100 and f.in_stock and text == "rug"


def test_parse_price_range():
    f, _ = parse_filters("desk between $200 and $400")
    assert (f.min_price, f.max_price) == (200, 400)
    f2, _ = parse_filters("lamp $20-$60")
    assert (f2.min_price, f2.max_price) == (20, 60)


def test_parse_min_price():
    f, _ = parse_filters("bed frame over 700")
    assert f.min_price == 700 and f.max_price is None


def test_parse_colors_and_materials():
    f, _ = parse_filters("navy cast iron skillet gray")
    assert f.colors == ["blue", "grey"]
    assert "cast iron" in f.materials


def test_category_detection_phrases():
    assert detect_categories(tokenize("bedside lamp")) == ["table lamp"]
    assert detect_categories(tokenize("navy couch")) == ["sofa"]
    assert set(detect_categories(tokenize("chair"))) == {"armchair", "dining chair"}


def test_full_parse(engine):
    p = engine.parser.parse("bleu velvat couch under $900")
    assert p.corrections == {"bleu": "blue", "velvat": "velvet"}
    assert p.filters.max_price == 900
    assert p.filters.colors == ["blue"] and p.filters.materials == ["velvet"]
    assert p.categories == ["sofa"]
