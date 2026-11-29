from pathlib import Path

import pytest

from qcinspect.specs import load_products

PRODUCTS_DIR = Path(__file__).resolve().parents[2] / "products"


@pytest.fixture(scope="session")
def specs():
    return load_products(PRODUCTS_DIR)
