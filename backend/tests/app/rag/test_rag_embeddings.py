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

    def fake_load_model(model_name: str | None = None) -> _FakeModel:
        assert model_name is None
        return _FakeModel()

    monkeypatch.setattr(embeddings, "_load_model", fake_load_model)

    assert embeddings.embed_texts(["sample"]) == [[3.0, 4.0]]


def test_load_model_uses_same_cache_key_for_default_model(monkeypatch) -> None:
    loaded_model_names: list[str] = []

    class _FakeModel:
        pass

    def fake_sentence_transformer(model_name: str) -> _FakeModel:
        loaded_model_names.append(model_name)
        return _FakeModel()

    monkeypatch.setattr(
        embeddings,
        "get_settings",
        lambda: SimpleNamespace(embedding_model_name="configured-model"),
    )
    monkeypatch.setattr(
        embeddings,
        "_create_sentence_transformer",
        fake_sentence_transformer,
    )
    embeddings._load_model_cached.cache_clear()

    try:
        default_model = embeddings._load_model()
        explicit_default_model = embeddings._load_model("configured-model")
    finally:
        embeddings._load_model_cached.cache_clear()

    assert explicit_default_model is default_model
    assert loaded_model_names == ["configured-model"]
