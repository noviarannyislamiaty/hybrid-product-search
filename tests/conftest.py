import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hybrid_search.catalog import generate_catalog  # noqa: E402
from hybrid_search.engine import SearchEngine  # noqa: E402


@pytest.fixture(scope="session")
def products():
    return generate_catalog(1500, seed=7)


@pytest.fixture(scope="session")
def engine(products):
    return SearchEngine(products)
