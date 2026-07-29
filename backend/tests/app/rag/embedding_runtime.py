from __future__ import annotations

from collections.abc import Callable

from app.core.config import EmbeddingBackend


class StubEmbeddingRuntime:
    """Deterministic embedding boundary for service/composition tests."""

    def __init__(
        self,
        *,
        embed_texts: Callable[..., list[list[float]]] | None = None,
        embed_query: Callable[[str], list[float]] | None = None,
    ) -> None:
        self._embed_texts = embed_texts or (
            lambda texts, **_kwargs: [[0.1] * 1024 for _ in texts]
        )
        self._embed_query = embed_query or (lambda _query: [0.1, 0.2])

    def embed_texts(
        self,
        texts: list[str],
        *,
        model_name: str | None = None,
        device: str | None = None,
        backend: EmbeddingBackend | None = None,
        batch_size: int | None = None,
        verbose_diagnostics: bool | None = None,
    ) -> list[list[float]]:
        return self._embed_texts(
            texts,
            model_name=model_name,
            device=device,
            backend=backend,
            batch_size=batch_size,
            verbose_diagnostics=verbose_diagnostics,
        )

    def embed_query(self, query: str) -> list[float]:
        return self._embed_query(query)
