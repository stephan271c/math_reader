from __future__ import annotations

import json

import pytest


def test_canonical_builder_requires_all_causal_statement_fields(
    paper_artifacts,
) -> None:
    with pytest.raises(ValueError, match="author_label"):
        paper_artifacts.write_canonical_llm_part(
            paper_artifacts.root / "llm_output" / "GLM-5",
            "paper_part_001.json",
            [{"type": "Theorem", "statement": "A theorem."}],
        )


@pytest.mark.parametrize(
    "raw_response",
    [None, {"statements": []}, "not-json-domain-data", ["not-a-statement"]],
)
def test_raw_builder_preserves_malformed_provider_payloads(
    paper_artifacts, raw_response: object
) -> None:
    path = paper_artifacts.write_raw_llm_part(
        paper_artifacts.root / "llm_output" / "GLM-5",
        "paper_part_001.json",
        raw_response,
    )
    assert json.loads(path.read_text(encoding="utf-8"))["response"] == raw_response
