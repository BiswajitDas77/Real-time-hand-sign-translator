"""Load the API with stand-ins for torch so tests need no model files."""
import json
import sys
from unittest.mock import MagicMock

import pytest


@pytest.fixture
def api(monkeypatch, tmp_path):
    index = tmp_path / "class_indices.json"
    index.write_text(json.dumps({"A": 0, "B": 1}))
    monkeypatch.setenv("ASL_CLASS_INDEX_PATH", str(index))
    for name in ("torch", "torch.nn", "torchvision", "transformers", "pyttsx3"):
        monkeypatch.setitem(sys.modules, name, MagicMock())
    monkeypatch.delitem(sys.modules, "app", raising=False)
    import app
    return app


@pytest.fixture
def client(api):
    return api.app.test_client()
