from __future__ import annotations

import pytest

from app.rag.retrieval_config import normalize_hnsw_iterative_scan


def test_hnsw_iterative_scan_setting_is_whitelisted() -> None:
    assert normalize_hnsw_iterative_scan("strict_order") == "strict_order"
    assert normalize_hnsw_iterative_scan("relaxed_order") == "relaxed_order"
    assert normalize_hnsw_iterative_scan("disabled") is None
    assert normalize_hnsw_iterative_scan(None) is None


def test_hnsw_iterative_scan_setting_rejects_unknown_values() -> None:
    with pytest.raises(ValueError, match="rag_hnsw_iterative_scan"):
        normalize_hnsw_iterative_scan("nearest_order")
