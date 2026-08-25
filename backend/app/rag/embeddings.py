"""SentenceTransformer embedding helpers for RAG indexing and retrieval."""

from __future__ import annotations

import logging
from os import getpid
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import TYPE_CHECKING, Callable, Protocol

from app.core.config import EmbeddingBackend, Settings

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


logger = logging.getLogger(__name__)


class EmbeddingTemporarilyUnavailableError(RuntimeError):
    """Raised when embedding load or inference hits a declared transient failure."""


_TRANSIENT_EMBEDDING_ERRORS = (TimeoutError, ConnectionError)


type EmbeddingModelFactory = Callable[
    [str, str, EmbeddingBackend],
    "SentenceTransformer",
]


class EmbeddingRuntime(Protocol):
    """Application boundary for process-owned embedding inference."""

    def embed_texts(
        self,
        texts: list[str],
        *,
        model_name: str | None = None,
        device: str | None = None,
        backend: EmbeddingBackend | None = None,
        batch_size: int | None = None,
        collect_diagnostics: bool = False,
    ) -> list[list[float]]: ...

    def embed_query(self, query: str) -> list[float]: ...


def _create_sentence_transformer(
    model_name: str,
    device: str,
    backend: EmbeddingBackend,
) -> SentenceTransformer:
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name, device=device, backend=backend)


class EmbeddingModelCache:
    """Own one process-local model cache and its load/inference locks."""

    def __init__(
        self,
        settings: Settings,
        *,
        model_factory: EmbeddingModelFactory = _create_sentence_transformer,
    ) -> None:
        self.settings = settings
        self._model_factory = model_factory
        self._load_lock = Lock()
        self._inference_lock = Lock()
        self._cached_key: tuple[str, str, EmbeddingBackend] | None = None
        self._cached_model: SentenceTransformer | None = None

    def load_model(
        self,
        model_name: str | None = None,
        *,
        device: str | None = None,
        backend: EmbeddingBackend | None = None,
        collect_diagnostics: bool = False,
    ) -> SentenceTransformer:
        """Resolve one model/device/backend key through a bounded single-flight cache."""

        resolved_model_name = (
            self.settings.embedding_model_name if model_name is None else model_name
        )
        resolved_device = self.settings.embedding_device if device is None else device
        resolved_backend = (
            self.settings.embedding_backend if backend is None else backend
        )
        key = (resolved_model_name, resolved_device, resolved_backend)
        _log_memory_diagnostics(
            enabled=collect_diagnostics,
            message="Embedding model resolution started.",
        )
        model_load_started_at: float | None = None
        model_loaded = False
        with self._load_lock:
            if key != self._cached_key or self._cached_model is None:
                if collect_diagnostics:
                    model_load_started_at = perf_counter()
                try:
                    model = self._model_factory(*key)
                except _TRANSIENT_EMBEDDING_ERRORS as exc:
                    raise EmbeddingTemporarilyUnavailableError(
                        "Embedding model loading is temporarily unavailable."
                    ) from exc
                self._cached_key = key
                self._cached_model = model
                model_loaded = True
            else:
                model = self._cached_model
        if model_loaded and model_load_started_at is not None:
            logger.info(
                "Embedding model loaded. pid=%d model=%s device=%s backend=%s "
                "duration_ms=%d",
                getpid(),
                resolved_model_name,
                resolved_device,
                resolved_backend,
                _duration_ms(model_load_started_at),
            )
        _log_memory_diagnostics(
            enabled=collect_diagnostics,
            message="Embedding model resolution completed.",
        )
        return model

    def embed_texts(
        self,
        texts: list[str],
        *,
        model_name: str | None = None,
        device: str | None = None,
        backend: EmbeddingBackend | None = None,
        batch_size: int | None = None,
        collect_diagnostics: bool = False,
    ) -> list[list[float]]:
        """Embed persisted chunk text for vector storage."""

        resolved_device = self.settings.embedding_device if device is None else device
        resolved_backend = (
            self.settings.embedding_backend if backend is None else backend
        )
        resolved_batch_size = (
            self.settings.embedding_batch_size if batch_size is None else batch_size
        )
        resolved_model_name = (
            self.settings.embedding_model_name if model_name is None else model_name
        )
        model = self.load_model(
            resolved_model_name,
            device=resolved_device,
            backend=resolved_backend,
            collect_diagnostics=collect_diagnostics,
        )
        _log_memory_diagnostics(
            enabled=collect_diagnostics,
            message="Embedding encode started.",
        )
        started_at = perf_counter() if collect_diagnostics else None
        with self._inference_lock:
            try:
                embeddings = model.encode(
                    texts,
                    batch_size=resolved_batch_size,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                )
            except _TRANSIENT_EMBEDDING_ERRORS as exc:
                raise EmbeddingTemporarilyUnavailableError(
                    "Embedding inference is temporarily unavailable."
                ) from exc
        if started_at is not None:
            logger.info(
                "Embedding encode completed. model=%s device=%s backend=%s "
                "batch_size=%d text_count=%d duration_ms=%d",
                resolved_model_name,
                resolved_device,
                resolved_backend,
                resolved_batch_size,
                len(texts),
                _duration_ms(started_at),
            )
        _log_memory_diagnostics(
            enabled=collect_diagnostics,
            message="Embedding encode completed.",
        )
        return embeddings.tolist()

    def embed_query(self, query: str) -> list[float]:
        """Embed a query using the configured model-bundled query prompt."""

        model = self.load_model()
        prompt_name = self.settings.embedding_query_prompt_name
        prompt_name = prompt_name.strip() if prompt_name is not None else None
        # Sentence Transformers prompt_name selects a model-bundled prompt. Custom
        # free-form prompts use prompt= instead; Harrier recommends query-only prompts.
        with self._inference_lock:
            try:
                if prompt_name:
                    embedding = model.encode(
                        query,
                        prompt_name=prompt_name,
                        convert_to_numpy=True,
                    )
                else:
                    embedding = model.encode(query, convert_to_numpy=True)
            except _TRANSIENT_EMBEDDING_ERRORS as exc:
                raise EmbeddingTemporarilyUnavailableError(
                    "Embedding inference is temporarily unavailable."
                ) from exc
        return embedding.tolist()


def _duration_ms(started_at: float) -> int:
    return max(0, round((perf_counter() - started_at) * 1000))


def _log_memory_diagnostics(*, enabled: bool, message: str) -> None:
    if not enabled:
        return
    process_rss_mb = _proc_memory_mb(Path("/proc/self/status"), "VmRSS:")
    system_available_mb = _proc_memory_mb(Path("/proc/meminfo"), "MemAvailable:")
    logger.info(
        "%s process_rss_mb=%s system_available_memory_mb=%s",
        message,
        process_rss_mb,
        system_available_mb,
    )


def _proc_memory_mb(path: Path, field: str) -> int | None:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for line in lines:
        if not line.startswith(field):
            continue
        parts = line.split()
        if len(parts) >= 2 and parts[1].isdigit():
            return round(int(parts[1]) / 1024)
    return None
