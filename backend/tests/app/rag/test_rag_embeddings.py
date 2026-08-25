from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import logging
from threading import Event, Lock
from typing import Any, cast

import numpy as np
import pytest

import app.rag.embeddings as embeddings_module
from app.core.config import Settings
from app.rag.embeddings import (
    EmbeddingModelCache,
    EmbeddingModelFactory,
    EmbeddingTemporarilyUnavailableError,
)


def _settings(**overrides: object) -> Settings:
    settings = Settings(
        _env_file=None,
        embedding_model_name="configured-model",
        embedding_device="cpu",
        embedding_backend="torch",
        embedding_batch_size=32,
        embedding_query_prompt_name="web_search_query",
    )
    return settings.model_copy(update=overrides)


def _factory(value: object) -> EmbeddingModelFactory:
    return cast(EmbeddingModelFactory, lambda *_args: value)


def test_embed_query_uses_configured_prompt_name_and_preserves_model_output() -> None:
    class _FakeModel:
        def encode(self, value, *, prompt_name, convert_to_numpy):
            assert value == "sample"
            assert prompt_name == "web_search_query"
            assert convert_to_numpy is True
            return np.asarray([3.0, 4.0], dtype=np.float32)

    runtime = EmbeddingModelCache(_settings(), model_factory=_factory(_FakeModel()))

    assert runtime.embed_query("sample") == [3.0, 4.0]


def test_embed_query_omits_prompt_name_when_blank() -> None:
    class _FakeModel:
        def encode(self, value, **kwargs):
            assert value == "sample"
            assert kwargs == {"convert_to_numpy": True}
            return np.asarray([3.0, 4.0], dtype=np.float32)

    runtime = EmbeddingModelCache(
        _settings(embedding_query_prompt_name=" "),
        model_factory=_factory(_FakeModel()),
    )

    assert runtime.embed_query("sample") == [3.0, 4.0]


@pytest.mark.parametrize("failure_type", (TimeoutError, ConnectionRefusedError))
def test_embedding_load_declares_transient_builtin_failures(
    failure_type: type[OSError],
) -> None:
    failure = failure_type("private provider location")

    def fail_load(*_args: object) -> Any:
        raise failure

    runtime = EmbeddingModelCache(
        _settings(),
        model_factory=cast(EmbeddingModelFactory, fail_load),
    )

    with pytest.raises(EmbeddingTemporarilyUnavailableError) as exc_info:
        runtime.load_model()

    assert exc_info.value.__cause__ is failure
    assert "private provider location" not in str(exc_info.value)


@pytest.mark.parametrize("failure_type", (TimeoutError, ConnectionResetError))
def test_embedding_inference_declares_transient_builtin_failures(
    failure_type: type[OSError],
) -> None:
    failure = failure_type("private provider location")

    class _FailingModel:
        def encode(self, _value, **_kwargs):
            raise failure

    runtime = EmbeddingModelCache(
        _settings(),
        model_factory=_factory(_FailingModel()),
    )

    with pytest.raises(EmbeddingTemporarilyUnavailableError) as exc_info:
        runtime.embed_query("sample")

    assert exc_info.value.__cause__ is failure
    assert "private provider location" not in str(exc_info.value)


@pytest.mark.parametrize("failure_type", (FileNotFoundError, PermissionError))
def test_embedding_load_preserves_non_transient_os_failures(
    failure_type: type[OSError],
) -> None:
    failure = failure_type("private local model path")

    def fail_load(*_args: object) -> Any:
        raise failure

    runtime = EmbeddingModelCache(
        _settings(),
        model_factory=cast(EmbeddingModelFactory, fail_load),
    )

    with pytest.raises(failure_type) as exc_info:
        runtime.load_model()

    assert exc_info.value is failure


@pytest.mark.parametrize("failure_type", (FileNotFoundError, PermissionError))
def test_embedding_inference_preserves_non_transient_os_failures(
    failure_type: type[OSError],
) -> None:
    failure = failure_type("private local model path")

    class _FailingModel:
        def encode(self, _value, **_kwargs):
            raise failure

    runtime = EmbeddingModelCache(
        _settings(),
        model_factory=_factory(_FailingModel()),
    )

    with pytest.raises(failure_type) as exc_info:
        runtime.embed_query("sample")

    assert exc_info.value is failure


def test_embed_texts_uses_configuration_and_preserves_model_output() -> None:
    loaded_keys: list[tuple[str, str, str]] = []

    class _FakeModel:
        def encode(self, value, *, convert_to_numpy, **kwargs):
            assert value == ["sample"]
            assert kwargs == {"batch_size": 32, "show_progress_bar": False}
            assert convert_to_numpy is True
            return np.asarray([[3.0, 4.0]], dtype=np.float32)

    def load(model_name: str, device: str, backend: str) -> Any:
        loaded_keys.append((model_name, device, backend))
        return _FakeModel()

    runtime = EmbeddingModelCache(
        _settings(),
        model_factory=cast(EmbeddingModelFactory, load),
    )

    assert runtime.embed_texts(["sample"]) == [[3.0, 4.0]]
    assert loaded_keys == [("configured-model", "cpu", "torch")]


def test_standard_embedding_batch_omits_completion_diagnostics(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class _FakeModel:
        def encode(self, _value, **_kwargs):
            return np.asarray([[3.0, 4.0]], dtype=np.float32)

    runtime = EmbeddingModelCache(
        _settings(),
        model_factory=_factory(_FakeModel()),
    )
    runtime.load_model()

    with caplog.at_level(logging.INFO, logger=embeddings_module.__name__):
        assert runtime.embed_texts(["sample"]) == [[3.0, 4.0]]

    assert not [
        record
        for record in caplog.records
        if record.message.startswith("Embedding encode completed.")
    ]


def test_verbose_embedding_emits_memory_and_completion_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    class _FakeModel:
        def encode(self, _value, **_kwargs):
            return np.asarray([[3.0, 4.0]], dtype=np.float32)

    monkeypatch.setattr(embeddings_module, "_proc_memory_mb", lambda *_args: 1)
    runtime = EmbeddingModelCache(
        _settings(),
        model_factory=_factory(_FakeModel()),
    )

    with caplog.at_level(logging.INFO, logger=embeddings_module.__name__):
        assert runtime.embed_texts(["sample"], collect_diagnostics=True) == [[3.0, 4.0]]
    assert any(
        "process_rss_mb=1 system_available_memory_mb=1" in record.message
        for record in caplog.records
    )
    assert any(
        record.message.startswith("Embedding encode completed.")
        and "model=configured-model" in record.message
        and "text_count=1" in record.message
        for record in caplog.records
    )


def test_load_model_reuses_same_resolved_key() -> None:
    loaded_keys: list[tuple[str, str, str]] = []

    def load(model_name: str, device: str, backend: str) -> Any:
        loaded_keys.append((model_name, device, backend))
        return object()

    runtime = EmbeddingModelCache(
        _settings(),
        model_factory=cast(EmbeddingModelFactory, load),
    )
    default_model = runtime.load_model()
    explicit_default_model = runtime.load_model("configured-model")

    assert explicit_default_model is default_model
    assert loaded_keys == [("configured-model", "cpu", "torch")]


def test_load_model_cache_is_bounded_to_latest_execution_key() -> None:
    loaded_keys: list[tuple[str, str, str]] = []

    def load(model_name: str, device: str, backend: str) -> Any:
        loaded_keys.append((model_name, device, backend))
        return object()

    runtime = EmbeddingModelCache(
        _settings(),
        model_factory=cast(EmbeddingModelFactory, load),
    )
    first_default = runtime.load_model()
    cuda_model = runtime.load_model(device="cuda")
    second_default = runtime.load_model()

    assert first_default is not cuda_model
    assert second_default is not first_default
    assert loaded_keys == [
        ("configured-model", "cpu", "torch"),
        ("configured-model", "cuda", "torch"),
        ("configured-model", "cpu", "torch"),
    ]


def test_independent_cache_owners_do_not_share_models() -> None:
    loaded_models: list[object] = []

    def load(*_args: object) -> Any:
        model = object()
        loaded_models.append(model)
        return model

    first = EmbeddingModelCache(
        _settings(),
        model_factory=cast(EmbeddingModelFactory, load),
    )
    second = EmbeddingModelCache(
        _settings(),
        model_factory=cast(EmbeddingModelFactory, load),
    )

    assert first.load_model() is not second.load_model()
    assert len(loaded_models) == 2


def test_load_model_concurrent_cold_callers_construct_once() -> None:
    shared_model = object()
    constructor_calls = 0
    constructor_started = Event()
    release_constructor = Event()
    second_caller_started = Event()

    def load(*_args: object) -> Any:
        nonlocal constructor_calls
        constructor_calls += 1
        constructor_started.set()
        assert release_constructor.wait(timeout=10)
        return shared_model

    runtime = EmbeddingModelCache(
        _settings(),
        model_factory=cast(EmbeddingModelFactory, load),
    )

    def second_load() -> object:
        second_caller_started.set()
        return runtime.load_model()

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(runtime.load_model)
        assert constructor_started.wait(timeout=10)
        second = executor.submit(second_load)
        try:
            assert second_caller_started.wait(timeout=10)
            assert not second.done()
        finally:
            release_constructor.set()
        results = [first.result(timeout=10), second.result(timeout=10)]

    assert constructor_calls == 1
    assert results == [shared_model, shared_model]


def test_load_model_constructor_failure_can_retry() -> None:
    shared_model = object()
    constructor_calls = 0

    def load(*_args: object) -> Any:
        nonlocal constructor_calls
        constructor_calls += 1
        if constructor_calls == 1:
            raise RuntimeError("cold load failed")
        return shared_model

    runtime = EmbeddingModelCache(
        _settings(),
        model_factory=cast(EmbeddingModelFactory, load),
    )
    with pytest.raises(RuntimeError, match="cold load failed"):
        runtime.load_model()

    assert runtime.load_model() is shared_model
    assert runtime.load_model() is shared_model
    assert constructor_calls == 2


def test_embed_query_and_embed_texts_share_inference_lock() -> None:
    query_encode_started = Event()
    release_query_encode = Event()
    text_caller_started = Event()
    active_encode_calls = 0
    max_active_encode_calls = 0
    state_lock = Lock()

    class _FakeModel:
        def encode(self, value, **kwargs):
            nonlocal active_encode_calls, max_active_encode_calls
            del kwargs
            with state_lock:
                active_encode_calls += 1
                max_active_encode_calls = max(
                    max_active_encode_calls, active_encode_calls
                )
            try:
                if value == "query":
                    query_encode_started.set()
                    assert release_query_encode.wait(timeout=10)
                    return np.asarray([1.0, 2.0], dtype=np.float32)
                return np.asarray([[3.0, 4.0]], dtype=np.float32)
            finally:
                with state_lock:
                    active_encode_calls -= 1

    runtime = EmbeddingModelCache(
        _settings(),
        model_factory=_factory(_FakeModel()),
    )

    def embed_text_after_signal() -> list[list[float]]:
        text_caller_started.set()
        return runtime.embed_texts(["text"])

    with ThreadPoolExecutor(max_workers=2) as executor:
        query = executor.submit(runtime.embed_query, "query")
        assert query_encode_started.wait(timeout=10)
        texts = executor.submit(embed_text_after_signal)
        try:
            assert text_caller_started.wait(timeout=10)
            assert not texts.done()
            assert max_active_encode_calls == 1
        finally:
            release_query_encode.set()
        assert query.result(timeout=10) == [1.0, 2.0]
        assert texts.result(timeout=10) == [[3.0, 4.0]]

    assert max_active_encode_calls == 1


def test_embed_query_failure_releases_inference_ownership() -> None:
    encode_calls = 0

    class _FakeModel:
        def encode(self, value, **kwargs):
            nonlocal encode_calls
            del value, kwargs
            encode_calls += 1
            if encode_calls == 1:
                raise RuntimeError("encode failed")
            return np.asarray([1.0, 2.0], dtype=np.float32)

    runtime = EmbeddingModelCache(_settings(), model_factory=_factory(_FakeModel()))
    with pytest.raises(RuntimeError, match="encode failed"):
        runtime.embed_query("first")

    assert runtime.embed_query("second") == [1.0, 2.0]
    assert encode_calls == 2
