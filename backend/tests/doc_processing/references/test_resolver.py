from __future__ import annotations

from collections import UserDict
import json
from typing import Any

import pytest

from doc_processing.extraction.parts import ExtractionPartPayloadError
from doc_processing.references.contracts import (
    RESOLVER_STATEMENT_FIELDS,
    ReferenceResolverStatementPayload,
    build_reference_resolver_statements,
)
from doc_processing.references.resolver import (
    attach_used_by_links,
    load_flattened_statements,
    resolve_directory,
    resolve_references,
)


def _resolver_statement(**overrides: Any) -> ReferenceResolverStatementPayload:
    payload: dict[str, Any] = {
        "index": 0,
        "type": "Lemma",
        "author_label": "1",
        "system_number": "1",
        "inferred": False,
        "statement": "Lemma statement.",
        "proof": None,
        "equations": [],
        "references": [],
    }
    payload.update(overrides)
    return payload


def test_resolver_loading_rejects_invalid_normalized_extraction_artifact(
    tmp_path,
) -> None:
    part_file = tmp_path / "paper_part_001.json"
    part_file.write_text(
        json.dumps(
            {
                "source_file": "paper.md",
                "response": [
                    {
                        "type": "Theorem",
                        "author_label": "1",
                        "system_number": "1",
                        "statement": "Theorem 1. Missing inferred.",
                        "proof": None,
                        "equations": [],
                        "references": [],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="inferred"):
        load_flattened_statements([part_file])


def test_resolver_loading_preserves_file_boundary_tolerance(tmp_path) -> None:
    invalid_json = tmp_path / "paper_part_000.json"
    invalid_json.write_text("{", encoding="utf-8")
    non_object = tmp_path / "paper_part_001.json"
    non_object.write_text(json.dumps([]), encoding="utf-8")
    valid_part = tmp_path / "paper_part_004.json"
    valid_part.write_text(
        json.dumps(
            {
                "source_file": "valid.md",
                "response": [
                    {
                        "type": "Theorem",
                        "author_label": "1",
                        "system_number": "1",
                        "inferred": False,
                        "statement": "Theorem 1. Valid.",
                        "proof": None,
                        "equations": [],
                        "references": [],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    statements, processed, skipped, source_files = load_flattened_statements(
        [invalid_json, non_object, valid_part]
    )

    assert len(statements) == 1
    assert statements[0]["statement"] == "Theorem 1. Valid."
    assert processed == 1
    assert skipped == 2
    assert source_files == ["valid.md"]


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (
            {"source_file": "missing.md"},
            r"paper_part_001\.json.*payload\['response'\].*got missing",
        ),
        (
            {"source_file": "object.md", "response": {}},
            r"paper_part_001\.json.*payload\['response'\].*got dict",
        ),
        (
            {"source_file": "bad_item.md", "response": ["bad"]},
            r"paper_part_001\.json response\[0\].*got str",
        ),
    ],
)
def test_resolver_loading_rejects_accepted_artifact_schema_failures(
    tmp_path,
    payload: dict[str, Any],
    message: str,
) -> None:
    part_file = tmp_path / "paper_part_001.json"
    part_file.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ExtractionPartPayloadError, match=message):
        load_flattened_statements([part_file])


def test_reference_resolver_statement_projection_uses_shared_allowlist() -> None:
    debug_payload = {"kept": True}
    references: list[dict[str, Any]] = []
    pdf_region = {
        "page_index": 0,
        "bbox_2d": [1, 2, 3, 4],
        "coordinate_space": "pdf_page",
    }
    proof_pdf_region = {
        "page_index": 1,
        "bbox_2d": [5, 6, 7, 8],
        "coordinate_space": "pdf_page",
    }
    line_region = {"page_index": 0, "global_line_index": 3}
    statement: dict[str, Any] = {
        "type": "Theorem",
        "author_label": "1",
        "system_number": "1",
        "inferred": False,
        "statement": "Theorem 1.",
        "proof": None,
        "equations": [],
        "references": references,
        "index": 0,
        "pdf_regions": [pdf_region],
        "line_regions": [line_region],
        "proof_pdf_regions": [proof_pdf_region],
        "proof_line_regions": [line_region],
        "part_file": "paper_part_001.json",
        "part_statement_index": 0,
        "source_chunk": "Theorem 1.",
        "source_offsets": [0, 10],
        "proof_source_offsets": [11, 20],
        "debug_payload": debug_payload,
    }

    resolver_statements = build_reference_resolver_statements([statement])

    assert len(resolver_statements) == 1
    assert resolver_statements[0] is not statement
    assert resolver_statements[0]["references"] is references
    assert resolver_statements[0]["pdf_regions"] == [pdf_region]
    assert resolver_statements[0]["pdf_regions"][0] is not pdf_region
    assert resolver_statements[0]["line_regions"] == [line_region]
    assert resolver_statements[0]["line_regions"][0] is not line_region
    assert resolver_statements[0]["proof_pdf_regions"] == [proof_pdf_region]
    assert resolver_statements[0]["proof_pdf_regions"][0] is not proof_pdf_region
    assert resolver_statements[0]["proof_line_regions"] == [line_region]
    assert "debug_payload" not in resolver_statements[0]
    assert "part_file" not in resolver_statements[0]
    assert "part_statement_index" not in resolver_statements[0]
    assert "source_chunk" not in resolver_statements[0]
    assert "source_offsets" not in resolver_statements[0]
    assert "proof_source_offsets" not in resolver_statements[0]


@pytest.mark.parametrize("field_name", ["pdf_regions", "proof_pdf_regions"])
def test_reference_resolver_statement_projection_rejects_ocr_regions(
    field_name: str,
) -> None:
    statement = {
        "index": 0,
        "statement": "Theorem 1.",
        field_name: [
            {
                "page_index": 0,
                "bbox_2d": [1, 2, 3, 4],
                "coordinate_space": "ocr_1000",
            }
        ],
    }

    with pytest.raises(ValueError, match=field_name):
        build_reference_resolver_statements([statement])


def test_resolver_preserves_validated_resolver_statement_fields(
    tmp_path,
) -> None:
    part_file = tmp_path / "paper_part_001.json"
    part_file.write_text(
        json.dumps(
            {
                "source_file": "paper.md",
                "response": [
                    {
                        "type": "Theorem",
                        "author_label": "1",
                        "system_number": "1",
                        "inferred": False,
                        "statement": "Theorem 1. By Lemma 2, the claim follows.",
                        "proof": None,
                        "equations": ["1.1"],
                        "references": [
                            {
                                "raw": "Lemma 2",
                                "kind": "absolute",
                                "citation": None,
                                "target": "2",
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    statements, *_ = load_flattened_statements([part_file])
    original_statement = statements[0]
    result = resolve_references(
        statements,
        bbox_index=None,
        link_equation_bboxes=False,
        bbox_near_window=40,
        bbox_global_fallback=True,
        bbox_anchor_topk=3,
    )

    statement = result.statements[0]
    assert result.stats["references_total"] == 1
    assert statement is not original_statement
    assert "used_by" not in original_statement
    assert statement["type"] == "Theorem"
    assert statement["author_label"] == "1"
    assert statement["system_number"] == "1"
    assert statement["inferred"] is False
    assert statement["statement"].startswith("Theorem 1")
    assert statement["proof"] is None
    assert statement["equations"] == ["1.1"]
    assert statement["index"] == 0
    assert "part_file" not in statement
    assert "part_statement_index" not in statement
    assert "references" in statement
    assert "used_by" in statement


def test_resolve_references_projects_raw_extraction_shape_at_entrypoint() -> None:
    raw_statements: list[dict[str, Any]] = [
        {
            "index": 0,
            "part_file": "paper_part_001.json",
            "part_statement_index": 0,
            "source_chunk": "Lemma 1. Lemma statement.",
            "source_offsets": [0, 24],
            "proof_source_offsets": None,
            "programmatic_references": [],
            "reference_audit": {"status": "debug"},
            "debug_payload": {"ignored": True},
            "type": "Lemma",
            "author_label": "1",
            "system_number": "1",
            "inferred": False,
            "statement": "Lemma statement.",
            "proof": None,
            "equations": [],
            "references": [],
        },
        {
            "index": 1,
            "part_file": "paper_part_001.json",
            "part_statement_index": 1,
            "source_chunk": "Theorem 2. By Lemma 1.",
            "source_offsets": [25, 48],
            "proof_source_offsets": [39, 48],
            "programmatic_references": [
                {"raw": "Lemma 1", "kind": "absolute", "target": "1"}
            ],
            "reference_audit": {"status": "debug"},
            "debug_payload": {"ignored": True},
            "type": "Theorem",
            "author_label": "2",
            "system_number": "2",
            "inferred": False,
            "statement": "Theorem statement.",
            "proof": "By Lemma 1.",
            "equations": [],
            "references": [
                {
                    "raw": "Lemma 1",
                    "kind": "absolute",
                    "citation": None,
                    "target": "1",
                }
            ],
        },
    ]

    result = resolve_references(
        raw_statements,
        bbox_index=None,
        link_equation_bboxes=False,
        bbox_near_window=40,
        bbox_global_fallback=True,
        bbox_anchor_topk=3,
    )

    allowed_output_fields = set(RESOLVER_STATEMENT_FIELDS) | {"used_by"}
    forbidden_fields = {
        "part_file",
        "part_statement_index",
        "source_chunk",
        "source_offsets",
        "proof_source_offsets",
        "programmatic_references",
        "reference_audit",
        "debug_payload",
    }
    assert result.statements[1]["references"][0]["resolved_index"] == 0
    for statement in result.statements:
        assert set(statement) <= allowed_output_fields
        assert forbidden_fields.isdisjoint(statement)
        assert "references" in statement
        assert "used_by" in statement


def test_resolve_references_keeps_structured_refs_and_projects_shared_fields() -> None:
    statements = [
        _resolver_statement(
            markdown_start_offset=12,
            debug_payload={"source": "test"},
        ),
        _resolver_statement(
            index=1,
            type="Theorem",
            author_label="2",
            system_number="2",
            statement="The theorem uses Lemma 1.",
            references=[
                {
                    "raw": "Lemma 1",
                    "kind": "absolute",
                    "citation": None,
                    "target": "1",
                }
            ],
            markdown_start_offset=80,
            debug_payload={"source": "test"},
        ),
    ]

    result = resolve_references(
        statements,
        bbox_index=None,
        link_equation_bboxes=False,
        bbox_near_window=40,
        bbox_global_fallback=True,
        bbox_anchor_topk=3,
    )

    resolved_ref = result.statements[1]["references"][0]
    assert resolved_ref["resolved_index"] == 0
    assert result.statements[0]["used_by"] == [
        {
            "statement_index": 1,
            "references": [
                {
                    "raw": "Lemma 1",
                    "kind": "absolute",
                    "resolved_type": "Lemma",
                    "resolution_method": "absolute_target_registry",
                    "resolution_confidence": "high",
                }
            ],
        }
    ]
    assert result.statements[0]["markdown_start_offset"] == 12
    for statement in result.statements:
        assert "debug_payload" not in statement


def test_resolve_references_rejects_missing_references_at_entrypoint() -> None:
    statement = _resolver_statement()
    del statement["references"]

    with pytest.raises(
        ValueError,
        match="resolver statement at position 0 is missing required field 'references'",
    ):
        resolve_references(
            [statement],
            bbox_index=None,
            link_equation_bboxes=False,
            bbox_near_window=40,
            bbox_global_fallback=True,
            bbox_anchor_topk=3,
        )


def test_resolve_references_rejects_non_list_references_at_entrypoint() -> None:
    statement = _resolver_statement(references={"raw": "Lemma 1"})

    with pytest.raises(
        ValueError,
        match=r"resolver statement at position 0 field 'references' must be a list",
    ):
        resolve_references(
            [statement],
            bbox_index=None,
            link_equation_bboxes=False,
            bbox_near_window=40,
            bbox_global_fallback=True,
            bbox_anchor_topk=3,
        )


def test_resolve_references_rejects_non_object_reference_items() -> None:
    statement = _resolver_statement(references=["bad"])

    with pytest.raises(
        ValueError,
        match="resolver statement at position 0 reference 0 is not an object",
    ):
        resolve_references(
            [statement],
            bbox_index=None,
            link_equation_bboxes=False,
            bbox_near_window=40,
            bbox_global_fallback=True,
            bbox_anchor_topk=3,
        )


def test_resolve_references_rejects_empty_reference_payload() -> None:
    statement = _resolver_statement(references=[{}])

    with pytest.raises(
        ValueError,
        match=(
            r"resolver statement at position 0 reference 0 must contain "
            "a supported reference identity field"
        ),
    ):
        resolve_references(
            [statement],
            bbox_index=None,
            link_equation_bboxes=False,
            bbox_near_window=40,
            bbox_global_fallback=True,
            bbox_anchor_topk=3,
        )


def test_resolve_references_rejects_malformed_reference_kind() -> None:
    statement = _resolver_statement(references=[{"raw": "Lemma 1", "kind": 3}])

    with pytest.raises(
        ValueError,
        match=(
            r"resolver statement at position 0 reference 0 field 'kind' "
            "must be a string"
        ),
    ):
        resolve_references(
            [statement],
            bbox_index=None,
            link_equation_bboxes=False,
            bbox_near_window=40,
            bbox_global_fallback=True,
            bbox_anchor_topk=3,
        )


def test_resolve_references_rejects_unsupported_reference_root_key() -> None:
    statement = _resolver_statement(
        references=[{"raw": "Lemma 1", "unexpected": object()}]
    )

    with pytest.raises(
        ValueError,
        match=r"resolver statement at position 0 reference 0 "
        r"has unsupported reference key\(s\): \['unexpected'\]",
    ):
        resolve_references(
            [statement],
            bbox_index=None,
            link_equation_bboxes=False,
            bbox_near_window=40,
            bbox_global_fallback=True,
            bbox_anchor_topk=3,
        )


def test_resolve_references_rejects_malformed_candidate_resolution_field() -> None:
    statement = _resolver_statement(
        references=[{"raw": "Lemma 1", "candidate_resolutions": [{"index": True}]}]
    )

    with pytest.raises(
        ValueError,
        match=r"candidate_resolutions\[0\] field 'index' must be an integer",
    ):
        resolve_references(
            [statement],
            bbox_index=None,
            link_equation_bboxes=False,
            bbox_near_window=40,
            bbox_global_fallback=True,
            bbox_anchor_topk=3,
        )


def test_resolve_references_rejects_malformed_equation_link_field() -> None:
    statement = _resolver_statement(
        references=[{"raw": "Lemma 1", "equation_link": {"status": 3}}]
    )

    with pytest.raises(
        ValueError,
        match=r"equation_link field 'status' must be a string",
    ):
        resolve_references(
            [statement],
            bbox_index=None,
            link_equation_bboxes=False,
            bbox_near_window=40,
            bbox_global_fallback=True,
            bbox_anchor_topk=3,
        )


def test_resolve_references_accepts_mapping_like_reference_items() -> None:
    statements = [
        _resolver_statement(index=10, author_label="1", system_number="1"),
        _resolver_statement(
            index=20,
            type="Theorem",
            author_label="2",
            system_number="2",
            references=[
                UserDict(
                    {
                        "raw": "Lemma 1",
                        "kind": "absolute",
                        "citation": None,
                        "target": "1",
                    }
                )
            ],
        ),
    ]

    result = resolve_references(
        statements,
        bbox_index=None,
        link_equation_bboxes=False,
        bbox_near_window=40,
        bbox_global_fallback=True,
        bbox_anchor_topk=3,
    )

    resolved_ref = result.statements[1]["references"][0]
    assert type(resolved_ref) is dict
    assert resolved_ref["resolved_index"] == 10


def test_resolve_references_keeps_structured_unresolved_references_as_domain_outcome() -> (
    None
):
    statement = _resolver_statement(
        references=[
            {
                "raw": "Lemma 99",
                "kind": "absolute",
                "citation": None,
                "target": "99",
            }
        ]
    )

    result = resolve_references(
        [statement],
        bbox_index=None,
        link_equation_bboxes=False,
        bbox_near_window=40,
        bbox_global_fallback=True,
        bbox_anchor_topk=3,
    )

    resolved_ref = result.statements[0]["references"][0]
    assert resolved_ref["raw"] == "Lemma 99"
    assert resolved_ref["resolved_index"] is None
    assert result.unresolved


def test_attach_used_by_links_rejects_missing_source_statement_index() -> None:
    statement = _resolver_statement()
    del statement["index"]

    with pytest.raises(
        ValueError, match="resolver statement at position 0 is missing integer index"
    ):
        attach_used_by_links([statement])


def test_attach_used_by_links_rejects_bool_source_statement_index() -> None:
    statement = _resolver_statement(index=True)

    with pytest.raises(
        ValueError, match="resolver statement at position 0 is missing integer index"
    ):
        attach_used_by_links([statement])


def test_attach_used_by_links_rejects_duplicate_statement_index() -> None:
    statements = [_resolver_statement(index=2), _resolver_statement(index=2)]

    with pytest.raises(
        ValueError, match="resolver statement index 2 appears more than once"
    ):
        attach_used_by_links(statements)


def test_attach_used_by_links_rejects_missing_references() -> None:
    statement = _resolver_statement()
    del statement["references"]

    with pytest.raises(
        ValueError,
        match="resolver statement at position 0 is missing required field 'references'",
    ):
        attach_used_by_links([statement])


def test_attach_used_by_links_rejects_non_list_references() -> None:
    statement = _resolver_statement(references={"raw": "Lemma 1"})

    with pytest.raises(
        ValueError,
        match=r"resolver statement at position 0 field 'references' must be a list",
    ):
        attach_used_by_links([statement])


def test_attach_used_by_links_rejects_non_object_reference_items() -> None:
    statement = _resolver_statement(references=["bad"])

    with pytest.raises(
        ValueError,
        match="resolver statement at position 0 reference 0 is not an object",
    ):
        attach_used_by_links([statement])


def test_attach_used_by_links_rejects_malformed_reference_items() -> None:
    statement = _resolver_statement(references=[{"raw": "Lemma 1", "kind": 3}])

    with pytest.raises(
        ValueError,
        match=(
            r"resolver statement at position 0 reference 0 field 'kind' "
            "must be a string"
        ),
    ):
        attach_used_by_links([statement])


def test_attach_used_by_links_skips_unresolved_structured_reference() -> None:
    statements = [
        _resolver_statement(index=10),
        _resolver_statement(
            index=20,
            references=[
                {
                    "raw": "Lemma 99",
                    "kind": "absolute",
                    "target": "99",
                    "citation": None,
                    "resolved_index": None,
                }
            ],
        ),
    ]

    attach_used_by_links(statements)

    assert statements[0]["used_by"] == []
    assert statements[1]["used_by"] == []


def test_attach_used_by_links_accepts_mapping_like_reference_items() -> None:
    statements = [
        _resolver_statement(index=10),
        _resolver_statement(
            index=20,
            references=[
                UserDict(
                    {
                        "raw": "Lemma 10",
                        "kind": "absolute",
                        "resolved_index": 10,
                        "citation": None,
                    }
                )
            ],
        ),
    ]

    attach_used_by_links(statements)

    assert statements[0]["used_by"] == [
        {
            "statement_index": 20,
            "references": [{"raw": "Lemma 10", "kind": "absolute"}],
        }
    ]


def test_attach_used_by_links_rejects_unknown_resolved_target() -> None:
    statements = [
        _resolver_statement(index=10),
        _resolver_statement(
            index=20,
            references=[
                {
                    "raw": "Lemma 99",
                    "kind": "absolute",
                    "resolved_index": 99,
                    "citation": None,
                }
            ],
        ),
    ]

    with pytest.raises(
        ValueError,
        match="resolved reference from statement 20 points to unknown statement index 99",
    ):
        attach_used_by_links(statements)


def test_attach_used_by_links_rejects_bool_resolved_target() -> None:
    statements = [
        _resolver_statement(index=10),
        _resolver_statement(
            index=20,
            references=[
                {
                    "raw": "Lemma true",
                    "kind": "absolute",
                    "resolved_index": True,
                    "citation": None,
                }
            ],
        ),
    ]

    with pytest.raises(
        ValueError,
        match=(
            r"resolver statement at position 1 reference 0 field "
            r"'resolved_index' must be integer\|null"
        ),
    ):
        attach_used_by_links(statements)


def test_attach_used_by_links_keeps_existing_used_by_when_later_target_invalid() -> (
    None
):
    existing_target_used_by = [
        {
            "statement_index": 99,
            "references": [{"raw": "existing target reference"}],
        }
    ]
    existing_source_used_by = [
        {
            "statement_index": 98,
            "references": [{"raw": "existing source reference"}],
        }
    ]
    statements = [
        _resolver_statement(index=10, used_by=existing_target_used_by),
        _resolver_statement(
            index=20,
            references=[
                {
                    "raw": "Lemma 10",
                    "kind": "absolute",
                    "resolved_index": 10,
                    "citation": None,
                },
                {
                    "raw": "Lemma 99",
                    "kind": "absolute",
                    "resolved_index": 99,
                    "citation": None,
                },
            ],
            used_by=existing_source_used_by,
        ),
    ]

    with pytest.raises(
        ValueError,
        match="resolved reference from statement 20 points to unknown statement index 99",
    ):
        attach_used_by_links(statements)

    assert statements[0]["used_by"] == existing_target_used_by
    assert statements[1]["used_by"] == existing_source_used_by


def test_attach_used_by_links_uses_non_dense_statement_identity() -> None:
    statements = [
        _resolver_statement(index=10),
        _resolver_statement(
            index=20,
            references=[
                {
                    "raw": "Lemma 10",
                    "kind": "absolute",
                    "resolved_index": 10,
                    "citation": None,
                }
            ],
        ),
    ]

    attach_used_by_links(statements)

    assert statements[0]["used_by"] == [
        {
            "statement_index": 20,
            "references": [{"raw": "Lemma 10", "kind": "absolute"}],
        }
    ]
    assert statements[1]["used_by"] == []


def test_resolve_references_rejects_missing_statement_index_at_entrypoint() -> None:
    statement = _resolver_statement()
    del statement["index"]

    with pytest.raises(
        ValueError, match="resolver statement at position 0 is missing integer index"
    ):
        resolve_references(
            [statement],
            bbox_index=None,
            link_equation_bboxes=False,
            bbox_near_window=40,
            bbox_global_fallback=True,
            bbox_anchor_topk=3,
        )


def test_resolve_references_rejects_bool_resolved_index_before_status() -> None:
    statements = [
        _resolver_statement(index=10),
        _resolver_statement(
            index=20,
            references=[
                {
                    "raw": "previous result",
                    "kind": "relative",
                    "resolved_index": True,
                    "citation": None,
                }
            ],
        ),
    ]

    with pytest.raises(
        ValueError,
        match=(
            r"resolver statement at position 1 reference 0 field "
            r"'resolved_index' must be integer\|null"
        ),
    ):
        resolve_references(
            statements,
            bbox_index=None,
            link_equation_bboxes=False,
            bbox_near_window=40,
            bbox_global_fallback=True,
            bbox_anchor_topk=3,
        )


def test_resolve_references_uses_non_dense_statement_identity() -> None:
    statements = [
        _resolver_statement(
            index=10,
            author_label="1",
            system_number="1",
            statement="Lemma 1. Non-dense identity.",
            markdown_start_offset=10,
        ),
        _resolver_statement(
            index=20,
            type="Theorem",
            author_label="2",
            system_number="2",
            statement="The theorem uses Lemma 1.",
            markdown_start_offset=100,
            references=[
                {
                    "raw": "Lemma 1",
                    "kind": "absolute",
                    "citation": None,
                    "target": "1",
                }
            ],
        ),
    ]

    result = resolve_references(
        statements,
        bbox_index=None,
        link_equation_bboxes=False,
        bbox_near_window=40,
        bbox_global_fallback=True,
        bbox_anchor_topk=3,
    )

    resolved_ref = result.statements[1]["references"][0]
    assert resolved_ref["resolved_index"] == 10
    assert resolved_ref["resolved_type"] == "Lemma"
    assert result.statements[0]["used_by"] == [
        {
            "statement_index": 20,
            "references": [
                {
                    "raw": "Lemma 1",
                    "kind": "absolute",
                    "resolved_type": "Lemma",
                    "resolution_method": "absolute_target_registry",
                    "resolution_confidence": "high",
                }
            ],
        }
    ]


def test_resolve_references_prefers_closest_markdown_offset_over_index() -> None:
    statements = [
        _resolver_statement(
            index=0, statement="Nearby lemma.", markdown_start_offset=990
        ),
        _resolver_statement(
            index=1,
            statement="Index-near but document-far lemma.",
            markdown_start_offset=10,
        ),
        _resolver_statement(
            index=2,
            type="Theorem",
            author_label="2",
            system_number="2",
            statement="The theorem uses Lemma 1.",
            markdown_start_offset=1000,
            references=[
                {
                    "raw": "Lemma 1",
                    "kind": "absolute",
                    "citation": None,
                    "target": "1",
                }
            ],
        ),
    ]

    result = resolve_references(
        statements,
        bbox_index=None,
        link_equation_bboxes=False,
        bbox_near_window=40,
        bbox_global_fallback=True,
        bbox_anchor_topk=3,
    )

    assert result.statements[2]["references"][0]["resolved_index"] == 0


def test_resolve_references_prefers_closest_markdown_offset_without_ambiguity() -> None:
    statements = [
        _resolver_statement(
            index=0,
            statement="Closest lemma.",
            markdown_start_offset=900,
        ),
        _resolver_statement(
            index=1,
            statement="Nearby but farther lemma.",
            markdown_start_offset=800,
        ),
        _resolver_statement(
            index=2,
            type="Theorem",
            author_label="2",
            system_number="2",
            statement="The theorem uses Lemma 1.",
            markdown_start_offset=1000,
            references=[
                {
                    "raw": "Lemma 1",
                    "kind": "absolute",
                    "citation": None,
                    "target": "1",
                }
            ],
        ),
    ]

    result = resolve_references(
        statements,
        bbox_index=None,
        link_equation_bboxes=False,
        bbox_near_window=40,
        bbox_global_fallback=True,
        bbox_anchor_topk=3,
    )

    resolved_ref = result.statements[2]["references"][0]
    assert resolved_ref["resolved_index"] == 0
    assert resolved_ref["resolution_method"] == "absolute_target_registry"
    assert "candidate_resolutions" not in resolved_ref


def test_ambiguous_candidate_diagnostics_use_neutral_locality_fields() -> None:
    statements = [
        _resolver_statement(
            index=0, statement="First lemma.", markdown_start_offset=100
        ),
        _resolver_statement(
            index=1,
            statement="Second lemma.",
            markdown_start_offset=300,
        ),
        _resolver_statement(
            index=2,
            type="Theorem",
            author_label="2",
            system_number="2",
            statement="The theorem uses Lemma 1.",
            markdown_start_offset=200,
            references=[
                {
                    "raw": "Lemma 1",
                    "kind": "absolute",
                    "citation": None,
                    "target": "1",
                }
            ],
        ),
    ]

    result = resolve_references(
        statements,
        bbox_index=None,
        link_equation_bboxes=False,
        bbox_near_window=40,
        bbox_global_fallback=True,
        bbox_anchor_topk=3,
    )

    resolved_ref = result.statements[2]["references"][0]
    assert resolved_ref["resolution_method"] == "absolute_ambiguous_candidates"
    assert resolved_ref["candidate_resolutions"]
    for candidate in resolved_ref["candidate_resolutions"]:
        assert candidate["locality_field"] == "markdown_start_offset"
        assert candidate["locality_distance"] == 100
        assert "same_part" not in candidate


def test_resolve_directory_projects_shared_statement_fields(tmp_path) -> None:
    part_path = tmp_path / "paper_part_001.json"
    part_path.write_text(
        json.dumps(
            {
                "source_file": "paper_part_001.md",
                "model": "glm-5",
                "usage": {},
                "reasoning": [],
                "response": [
                    {
                        "type": "Lemma",
                        "author_label": "1",
                        "system_number": "1",
                        "inferred": False,
                        "statement": "Lemma statement.",
                        "proof": None,
                        "equations": [],
                        "references": [],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    result = resolve_directory(tmp_path, link_equation_bboxes=False)

    statement = result["statements"][0]
    assert statement["references"] == []
    assert statement["used_by"] == []
    assert "part_file" not in statement
    assert "part_statement_index" not in statement


def test_resolve_directory_print_unresolved_omits_part_metadata(
    tmp_path, capsys
) -> None:
    part_path = tmp_path / "paper_part_001.json"
    part_path.write_text(
        json.dumps(
            {
                "source_file": "paper_part_001.md",
                "model": "glm-5",
                "usage": {},
                "reasoning": [],
                "response": [
                    {
                        "type": "Theorem",
                        "author_label": "1",
                        "system_number": "1",
                        "inferred": False,
                        "statement": "Theorem statement.",
                        "proof": None,
                        "equations": [],
                        "references": [
                            {
                                "raw": "Lemma 99",
                                "kind": "absolute",
                                "citation": None,
                                "target": "99",
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    resolve_directory(tmp_path, print_unresolved=True, link_equation_bboxes=False)

    output = capsys.readouterr().out
    assert "idx=0" in output
    assert "raw='Lemma 99'" in output
    assert "part=" not in output
    assert "stmt_local=" not in output
