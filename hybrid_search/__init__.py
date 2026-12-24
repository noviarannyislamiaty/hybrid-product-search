"""Hybrid product search: BM25 + dense vectors + RRF + query understanding + rerank."""
from .catalog import Product, generate_catalog, load_catalog, save_catalog
from .engine import MODES, SearchEngine, SearchResponse

__all__ = ["Product", "generate_catalog", "load_catalog", "save_catalog", "MODES", "SearchEngine",
           "SearchResponse"]
__version__ = "1.0.0"
