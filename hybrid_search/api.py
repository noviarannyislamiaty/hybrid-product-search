"""FastAPI service.

Run:  uvicorn hybrid_search.api:app --port 8000
Env:  CATALOG_PATH (default data/catalog.csv; generated on the fly if missing)
"""
from __future__ import annotations

import os
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Query

from .catalog import generate_catalog, load_catalog
from .engine import MODES, SearchEngine
from .query import Filters

DEFAULT_CATALOG = Path(__file__).resolve().parent.parent / "data" / "catalog.csv"


@lru_cache(maxsize=1)
def get_engine() -> SearchEngine:
    path = Path(os.environ.get("CATALOG_PATH", DEFAULT_CATALOG))
    products = load_catalog(path) if path.exists() else generate_catalog()
    return SearchEngine(products)


app = FastAPI(title="Hybrid Product Search", version="1.0.0",
              description="BM25 + LSA vectors + RRF + query understanding + business-rule rerank")


@app.get("/health")
def health():
    eng = get_engine()
    return {"status": "ok", "products": len(eng.products), "index_build_seconds": round(eng.build_seconds, 3)}


@app.get("/search")
def search(q: str = Query(..., min_length=1, max_length=200),
           k: int = Query(10, ge=1, le=100),
           mode: str = Query("full"),
           min_price: Optional[float] = Query(None, ge=0),
           max_price: Optional[float] = Query(None, ge=0),
           in_stock: bool = False,
           color: Optional[List[str]] = Query(None),
           material: Optional[List[str]] = Query(None)):
    if mode not in MODES:
        raise HTTPException(status_code=422, detail=f"mode must be one of {list(MODES)}")
    extra = Filters(min_price=min_price, max_price=max_price, in_stock=in_stock,
                    colors=[c.lower() for c in color or []], materials=[m.lower() for m in material or []])
    resp = get_engine().search(q, k=k, mode=mode, extra_filters=None if extra.is_empty() else extra)
    out = asdict(resp)
    out["took_ms"] = round(out["took_ms"], 3)
    return out


@app.get("/autocomplete")
def autocomplete(q: str = Query(..., min_length=1, max_length=100), k: int = Query(8, ge=1, le=20)):
    return {"prefix": q, "suggestions": get_engine().suggest(q, k)}


@app.get("/products/{pid}")
def product(pid: str):
    try:
        return asdict(get_engine().product(pid))
    except KeyError:
        raise HTTPException(status_code=404, detail="product not found")
