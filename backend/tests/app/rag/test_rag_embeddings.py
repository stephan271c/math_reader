from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from app.rag import embeddings


def test_embed_query_uses_configured_prompt_name_and_does_not_normalize_model_output(
    monkeypatch,
) -> None:
    class _FakeModel:
        def encode(self, value, *, prompt_name, convert_to_numpy):
            assert value == "sample"
            assert prompt_name == "web_search_query"
            assert convert_to_numpy is True
            return np.asarray([3.0, 4.0], dtype=np.float32)

    monkeypatch.setattr(embeddings, "_load_model", lambda: _FakeModel())
    monkeypatch.setattr(
        embeddings,
        "get_settings",
        lambda: SimpleNamespace(embedding_query_prompt_name="web_search_query"),
    )

    assert embeddings.embed_query("sample") == [3.0, 4.0]


def test_embed_query_omits_prompt_name_when_blank(monkeypatch) -> None:
    class _FakeModel:
        def encode(self, value, **kwargs):
            assert value == "sample"
            assert kwargs == {"convert_to_numpy": True}
            return np.asarray([3.0, 4.0], dtype=np.float32)

    monkeypatch.setattr(embeddings, "_load_model", lambda: _FakeModel())
    monkeypatch.setattr(
        embeddings,
        "get_settings",
        lambda: SimpleNamespace(embedding_query_prompt_name=" "),
    )

    assert embeddings.embed_query("sample") == [3.0, 4.0]


def test_embed_texts_does_not_normalize_model_output(monkeypatch) -> None:
    class _FakeModel:
        def encode(self, value, *, convert_to_numpy, **kwargs):
            assert kwargs == {}
            assert convert_to_numpy is True
            return np.asarray([[3.0, 4.0]], dtype=np.float32)

    monkeypatch.setattr(embeddings, "_load_model", lambda: _FakeModel())

    assert embeddings.embed_texts(["sample"]) == [[3.0, 4.0]]
