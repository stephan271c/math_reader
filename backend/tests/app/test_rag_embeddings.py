from __future__ import annotations

import numpy as np

from app.rag import embeddings


def test_embed_query_does_not_normalize_model_output(monkeypatch) -> None:
    class _FakeModel:
        def encode(self, value, *, convert_to_numpy):
            assert convert_to_numpy is True
            return np.asarray([3.0, 4.0], dtype=np.float32)

    monkeypatch.setattr(embeddings, "_load_model", lambda: _FakeModel())

    assert embeddings.embed_query("sample") == [3.0, 4.0]


def test_embed_texts_does_not_normalize_model_output(monkeypatch) -> None:
    class _FakeModel:
        def encode(self, value, *, convert_to_numpy):
            assert convert_to_numpy is True
            return np.asarray([[3.0, 4.0]], dtype=np.float32)

    monkeypatch.setattr(embeddings, "_load_model", lambda: _FakeModel())

    assert embeddings.embed_texts(["sample"]) == [[3.0, 4.0]]
