import os, sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[3]                     # repo root
sys.path.insert(0, str(ROOT / "cnn" / "src"))                   # nbacnn.frozen / nbacnn.schema (NumPy only)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # app
os.environ.setdefault("DATA_DIR", str(ROOT / "data" / "processed"))
os.environ.setdefault("MODEL_DIR", str(Path(__file__).resolve().parents[1] / "model"))

@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient
    from app.main import app
    with TestClient(app) as c:
        yield c
