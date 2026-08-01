from __future__ import annotations

from decimal import Decimal
from uuid import uuid4

import pytest

from app.observability.safe_payload import (
    SAFE_PAYLOAD_FIELDS,
    keep_bounded_diagnostic_records,
    keep_boolean,
    keep_hash,
    keep_non_negative_number,
    keep_path,
    keep_token,
    keep_token_count_mapping,
    keep_token_list,
    project_safe_payload,
)

_TOKEN_UUID = uuid4()


def test_safe_payload_fields_use_named_policy_functions() -> None:
    allowed_policies = {
        keep_bounded_diagnostic_records,
        keep_boolean,
        keep_hash,
        keep_non_negative_number,
        keep_path,
        keep_token,
        keep_token_count_mapping,
        keep_token_list,
    }

    assert set(SAFE_PAYLOAD_FIELDS.values()) <= allowed_policies
    assert all(
        policy.__name__.startswith("keep_") for policy in SAFE_PAYLOAD_FIELDS.values()
    )


@pytest.mark.parametrize(
    ("policy", "safe_value", "expected_value", "unsafe_value"),
    [
        (keep_boolean, True, True, "true"),
        (keep_non_negative_number, 42, 42, -1),
        (keep_non_negative_number, 12.5, 12.5, float("inf")),
        (keep_token, "openrouter:model-1", "openrouter:model-1", "raw prompt"),
        (keep_token, _TOKEN_UUID, str(_TOKEN_UUID), {"id": "nested"}),
        (keep_token, Decimal("1.23"), "1.23", ["not", "a", "token"]),
        (keep_path, "/api/v1/documents/123", "/api/v1/documents/123", "https://x.test"),
        (keep_hash, "abcdef0123456789", "abcdef0123456789", "not-a-hash"),
        (
            keep_token_list,
            ["chunk_a", "chunk-b"],
            ["chunk_a", "chunk-b"],
            ["chunk_a", "raw prompt"],
        ),
    ],
    ids=[
        "boolean",
        "non-negative-int",
        "non-negative-float",
        "token-string",
        "token-uuid",
        "token-decimal",
        "path",
        "hash",
        "token-list",
    ],
)
def test_safe_payload_named_policies_accept_only_expected_shapes(
    policy,
    safe_value,
    expected_value,
    unsafe_value,
) -> None:
    assert policy(safe_value) == expected_value
    assert policy(unsafe_value) != unsafe_value


def test_safe_payload_projection_preserves_operational_fields() -> None:
    payload = {
        "chunk_id": "chunk_123",
        "llm_call_id": "llm_abc",
        "parent_request_id": "req_parent",
        "block_count": 3,
        "chunk_count": 4,
        "embedding_backend": "torch",
        "embedding_batch_size": 32,
        "embedding_device": "cpu",
        "embedding_verbose_diagnostics": False,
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


def test_tex_pipeline_payload_allows_counts_and_drops_raw_artifacts() -> None:
    projected = project_safe_payload(
        {
            "canonical_arxiv_id": "2012.40013v2",
            "remote_pdf_byte_count": 1024,
            "remote_pdf_sha256": "a" * 64,
            "tex_source_status": "unavailable",
            "tex_statement_count": 22,
            "aux_status": "timed_out",
            "aux_available": False,
            "aux_attempt_count": 2,
            "aux_successful_engine": None,
            "aux_had_errors": True,
            "aux_compilation_profile": "historical-aux-v1",
            "aux_runner_profile": "trusted_arxiv_local_profile",
            "aux_runner_policy_version": "trusted-arxiv-local-v1",
            "matched_statement_count": 20,
            "recovered_statement_count": 1,
            "ambiguous_statement_count": 1,
            "proof_before_owner_rejection_count": 2,
            "reference_projected_count": 3,
            "reference_corroborated_count": 4,
            "label_identity_conflict_count": 1,
            "statement_no_link_reason_counts": {"label_identity_conflict": 1},
            "merged_row_detected_count": 1,
            "merged_row_split_recovered_count": 1,
            "merged_row_abstained_count": 0,
            "merged_row_recovery_examples": [
                {
                    "llm_stable_id": "part.json#7",
                    "action": "split_recovered",
                    "segments": [
                        {
                            "tex_id": "statement:7.8",
                            "start_offset": 100,
                            "end_offset": 200,
                        }
                    ],
                }
            ],
            "raw_submitted_url": "https://arxiv.org/pdf/2012.40013",
            "raw_tex": "\\begin{theorem}secret source\\end{theorem}",
            "ocr_markdown": "# private OCR",
            "latex_label": "thm:secret",
            "compiler_log": "api_key=secret",
            "aux_compiler_version": "host-texlive-2026",
            "aux_engine": "lualatex",
            "source_path": "/tmp/private/main.tex",
        }
    )

    assert projected == {
        "canonical_arxiv_id": "2012.40013v2",
        "remote_pdf_byte_count": 1024,
        "remote_pdf_sha256": "a" * 64,
        "tex_source_status": "unavailable",
        "tex_statement_count": 22,
        "aux_status": "timed_out",
        "aux_available": False,
        "aux_attempt_count": 2,
        "aux_successful_engine": None,
        "aux_had_errors": True,
        "aux_compilation_profile": "historical-aux-v1",
        "aux_runner_profile": "trusted_arxiv_local_profile",
        "aux_runner_policy_version": "trusted-arxiv-local-v1",
        "matched_statement_count": 20,
        "recovered_statement_count": 1,
        "ambiguous_statement_count": 1,
        "proof_before_owner_rejection_count": 2,
        "reference_projected_count": 3,
        "reference_corroborated_count": 4,
        "label_identity_conflict_count": 1,
        "statement_no_link_reason_counts": {"label_identity_conflict": 1},
        "merged_row_detected_count": 1,
        "merged_row_split_recovered_count": 1,
        "merged_row_abstained_count": 0,
        "merged_row_recovery_examples": [
            {
                "llm_stable_id": "part.json#7",
                "action": "split_recovered",
                "segments": [
                    {
                        "tex_id": "statement:7.8",
                        "start_offset": 100,
                        "end_offset": 200,
                    }
                ],
            }
        ],
    }
