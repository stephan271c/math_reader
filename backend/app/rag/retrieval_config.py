"""Normalize retrieval database tuning settings."""

from __future__ import annotations


def normalize_hnsw_iterative_scan(value: str | None) -> str | None:
    """Return a pgvector iterative_scan mode or None for the disabled state."""

    if value is None:
        return None
    normalized = value.strip().lower()
    if normalized in {"", "none", "off", "disabled", "false"}:
        return None
    if normalized not in {"strict_order", "relaxed_order"}:
        raise ValueError(
            "rag_hnsw_iterative_scan must be strict_order, relaxed_order, or disabled."
        )
    return normalized
