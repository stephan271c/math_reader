"""Resolve saved vector-embedding modes to concrete process devices."""

from __future__ import annotations

from typing import Literal

from app.settings.application_preferences import VectorEmbeddingPreference


def resolve_vector_embedding_device(
    preference: VectorEmbeddingPreference,
) -> Literal["cpu", "cuda"]:
    """Map the saved CPU/GPU mode onto the PyTorch runtime available now."""

    if preference.device == "cpu":
        return "cpu"

    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


__all__ = ["resolve_vector_embedding_device"]
