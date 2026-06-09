from __future__ import annotations

from app.observability.safe_payload import project_safe_payload


def test_safe_payload_projection_preserves_operational_fields() -> None:
    payload = {
        "chunk_id": "chunk_123",
        "llm_call_id": "llm_abc",
        "parent_request_id": "req_parent",
        "block_count": 3,
        "chunk_count": 4,
        "duration_ms": 125,
        "status_code": 200,
        "status": "completed",
        "stage": "ocr",
        "provider": "openrouter",
        "model": "glm-4.5",
        "content_hash": "0123456789abcdef",
        "source_hash": "abcdef0123456789",
        "cached_chunk_ids": ["chunk_a", "chunk_b"],
        "failed": False,
        "slow": True,
        "path": "/api/v1/documents/123",
    }

    assert project_safe_payload(payload) == payload


def test_safe_payload_projection_drops_unsafe_or_unregistered_fields() -> None:
    projected = project_safe_payload(
        {
            "prompt": "raw prompt",
            "completion": "raw completion",
            "ocr_markdown": "# raw OCR markdown",
            "source_pdf": "%PDF raw bytes",
            "api_key": "secret",
            "authorization": "Bearer secret-token",
            "raw_response_metadata_json": {"completion": "raw"},
            "status": "Solve x^2 + 2x + 1 = 0 and explain each step.",
            "stage": "completion leaked through allowed key",
            "provider": "openrouter",
        }
    )

    assert projected == {"provider": "openrouter"}
