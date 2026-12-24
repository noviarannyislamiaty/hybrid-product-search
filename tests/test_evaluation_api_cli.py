import io

import pytest
from fastapi.testclient import TestClient

from hybrid_search import api
from hybrid_search.cli import main as cli_main
from hybrid_search.evaluation import (QUERIES, build_qrels, evaluate, grade, latency_benchmark, mrr,
                                      ndcg_at_k, recall_at_k)


def test_ndcg_perfect_and_zero():
    rels = {"a": 3, "b": 2}
    assert ndcg_at_k(["a", "b"], rels) == pytest.approx(1.0)
    assert ndcg_at_k(["x", "y"], rels) == 0.0
    assert 0 < ndcg_at_k(["b", "a"], rels) < 1


def test_mrr_and_recall():
    rels = {"a": 3, "b": 3, "c": 1}
    assert mrr(["c", "x", "b"], rels) == pytest.approx(1 / 3)
    assert recall_at_k(["a", "c"], rels, k=20) == 0.5
    assert recall_at_k(["a"], {f"d{i}": 3 for i in range(30)} | {"a": 3}, k=20) == pytest.approx(1 / 20)


def test_grading_rules(products):
    sofa = next(p for p in products if p.category == "sofa" and p.stock > 0)
    assert grade(sofa, {"category": "rug"}) == 0
    assert grade(sofa, {"category": "sofa", "color": sofa.color}) == 3
    other = next(c for c in ("blue", "red") if c != sofa.color)
    assert grade(sofa, {"category": "sofa", "color": other}) == 2
    assert grade(sofa, {"category": "sofa", "max_price": sofa.price - 1}) == 1


def test_every_query_has_an_exact_match(products):
    qrels = build_qrels(products)
    assert len(QUERIES) == 60
    for q in QUERIES:
        assert any(g == 3 for g in qrels[q.qid].values()), q.text


def test_pipeline_beats_bm25_offline(engine, products):
    qrels = build_qrels(products)
    bm = evaluate(lambda s: engine.ranked_ids(s, 20, "bm25"), qrels)
    full = evaluate(lambda s: engine.ranked_ids(s, 20, "full"), qrels)
    assert full.ndcg10 > bm.ndcg10
    assert set(full.by_type()) == {"exact", "synonym", "typo", "filter", "descriptive"}


def test_latency_benchmark_shape(engine):
    lat = latency_benchmark(lambda s: engine.search(s, k=5, mode="bm25"), ["sofa", "rug"], repeats=2)
    assert lat["n"] == 4 and lat["p95_ms"] >= lat["p50_ms"] > 0


@pytest.fixture(scope="module")
def client(engine):
    api.get_engine.cache_clear()
    api.app.dependency_overrides = {}
    orig = api.get_engine
    api.get_engine = lambda: engine  # reuse the session engine
    yield TestClient(api.app)
    api.get_engine = orig


def test_api_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["products"] == 1500


def test_api_search(client):
    r = client.get("/search", params={"q": "grey carpet under $200", "k": 5})
    body = r.json()
    assert r.status_code == 200 and len(body["hits"]) == 5
    assert body["parsed"]["filters"]["max_price"] == 200
    assert all(h["price"] <= 200 for h in body["hits"])


def test_api_search_query_params_filters(client):
    r = client.get("/search", params={"q": "mug", "in_stock": "true", "color": ["green"]})
    assert all(h["in_stock"] and h["color"] == "green" for h in r.json()["hits"])


def test_api_validation(client):
    assert client.get("/search", params={"q": "sofa", "mode": "bad"}).status_code == 422
    assert client.get("/search", params={"q": ""}).status_code == 422


def test_api_autocomplete_and_product(client, products):
    r = client.get("/autocomplete", params={"q": "lin"})
    assert r.status_code == 200 and r.json()["suggestions"]
    assert client.get(f"/products/{products[0].id}").json()["title"] == products[0].title
    assert client.get("/products/NOPE").status_code == 404


def test_cli_search_and_suggest(tmp_path):
    from hybrid_search.catalog import generate_catalog, save_catalog
    path = tmp_path / "c.csv"
    save_catalog(generate_catalog(300, seed=2), path)
    out = io.StringIO()
    assert cli_main(["--catalog", str(path), "search", "blue sofa", "-k", "3"], out=out) == 0
    assert out.getvalue().count("\n") >= 4
    out = io.StringIO()
    cli_main(["--catalog", str(path), "suggest", "so"], out=out)
    assert "so" in out.getvalue()
