import pytest

from hybrid_search.engine import MODES
from hybrid_search.facets import price_bucket
from hybrid_search.query import Filters
from hybrid_search.rerank import RerankConfig, rerank


@pytest.mark.parametrize("mode", MODES)
def test_every_mode_returns_k(engine, mode):
    r = engine.search("oak coffee table", k=10, mode=mode)
    assert len(r.hits) == 10
    assert [h.rank for h in r.hits] == list(range(1, 11))


def test_unknown_mode_raises(engine):
    with pytest.raises(ValueError):
        engine.search("sofa", mode="nope")


def test_filters_are_enforced(engine):
    r = engine.search("rug under $100 in stock", k=20, mode="full")
    assert r.relaxed_filters == []
    for h in r.hits:
        assert h.price <= 100 and h.in_stock


def test_filter_relaxation_when_too_strict(engine):
    r = engine.search("pink marble sofa under $10", k=10, mode="full")
    assert r.relaxed_filters  # something had to be relaxed
    assert len(r.hits) == 10


def test_synonym_query_finds_category(engine):
    r = engine.search("navy couch", k=10, mode="full")
    # the catalogue holds 6 in-stock blue sofas; all of them must lead the list
    assert all(h.category == "sofa" and h.in_stock for h in r.hits[:6])
    assert all(h.color == "blue" for h in r.hits)  # "navy" parsed as colour filter


def test_typo_query_recovers(engine):
    r = engine.search("rattn armchiar", k=5, mode="full")
    assert all(h.category == "armchair" and h.material == "rattan" for h in r.hits)


def test_extra_filters_merge(engine):
    r = engine.search("lamp", k=10, mode="full", extra_filters=Filters(max_price=30))
    assert all(h.price <= 30 for h in r.hits)


def test_rerank_demotes_out_of_stock(products):
    oos = next(i for i, p in enumerate(products) if p.stock == 0)
    ok = next(i for i, p in enumerate(products) if p.stock > 0 and p.category == products[oos].category)
    out = rerank([(oos, 1.0), (ok, 0.95)], products, None, RerankConfig())
    assert out[0][0] == ok


def test_rerank_pin_boost(products):
    cfg = RerankConfig(boost_skus=(products[1].id,), pin_boost=1.0)
    out = rerank([(0, 1.0), (1, 0.9)], products, None, cfg)
    assert out[0][0] == 1


def test_full_mode_improves_in_stock_rate(engine):
    q = ["blue velvet sofa", "wool area rug", "ceramic mug", "oak desk"]
    def rate(mode):
        hits = [h for s in q for h in engine.search(s, k=10, mode=mode).hits]
        return sum(h.in_stock for h in hits) / len(hits)
    assert rate("full") >= rate("hybrid_qu")


def test_facets_counts(engine):
    r = engine.search("sofa", k=10, mode="full")
    assert sum(f["count"] for f in r.facets["availability"]) == min(100, r.total_candidates)
    assert r.facets["category"][0]["value"] == "sofa"


def test_price_bucket():
    assert price_bucket(10) == "$0-25"
    assert price_bucket(25) == "$25-50"
    assert price_bucket(999) == "$500+"


def test_autocomplete(engine):
    s = engine.suggest("cast ir")
    assert s and all(x["suggestion"].startswith("cast ir") for x in s)
    assert engine.suggest("") == []
    counts = [x["count"] for x in engine.suggest("s", k=8)]
    assert counts == sorted(counts, reverse=True)
