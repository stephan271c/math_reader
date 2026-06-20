from __future__ import annotations

import inspect
from collections import UserDict
from typing import Any

import pytest

from doc_processing.references import contracts, structured_payloads
from doc_processing.references.contracts import ReferenceResolverStatementPayload
from doc_processing.references.resolver import attach_used_by_links, resolve_references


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
        match=r"resolver statement at position 0 reference 0 field 'raw' "
        "must be a non-empty string",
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


def test_resolve_references_rejects_malformed_kind_before_identity_check() -> None:
    statement = _resolver_statement(references=[{"kind": 3}])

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


def test_resolve_references_rejects_unsupported_reference_kind() -> None:
    statement = _resolver_statement(references=[{"raw": "Lemma 1", "kind": "nonsense"}])

    with pytest.raises(
        ValueError,
        match=(
            r"resolver statement at position 0 reference 0 field 'kind' "
            "must be one of"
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


@pytest.mark.parametrize("kind", ["raw_text", "raw-text"])
def test_resolve_references_rejects_raw_text_as_reference_kind(kind: str) -> None:
    statement = _resolver_statement(references=[{"raw": "plain text", "kind": kind}])

    with pytest.raises(
        ValueError,
        match=(
            r"resolver statement at position 0 reference 0 field 'kind' "
            "must be one of"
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


def test_validate_structured_reference_fields_accepts_explicit_variants() -> None:
    assert structured_payloads.validate_structured_reference_fields(
        {"raw": "unclassified reference"},
        context="reference",
        mode="resolver",
    ) == {"raw": "unclassified reference"}

    assert structured_payloads.validate_structured_reference_fields(
        {"raw": "Lemma 1", "kind": "absolute", "citation": None, "target": "1"},
        context="reference",
        mode="resolver",
    ) == {"raw": "Lemma 1", "kind": "absolute", "citation": None, "target": "1"}

    assert (
        structured_payloads.validate_structured_reference_fields(
            {
                "raw": "[Theorem 2.1, AB16]",
                "kind": "semantic",
                "citation": "[AB16]",
                "target": None,
                "citation_items": ["AB16"],
                "citation_statement_type": "theorem",
                "citation_statement_number": "2.1",
            },
            context="reference",
            mode="resolver",
        )["kind"]
        == "semantic"
    )

    assert (
        structured_payloads.validate_structured_reference_fields(
            {
                "raw": "the previous lemma",
                "kind": "relative",
                "citation": None,
                "target": None,
            },
            context="reference",
            mode="resolver",
        )["kind"]
        == "relative"
    )

    assert (
        structured_payloads.validate_structured_reference_fields(
            {"kind": "candidate", "candidate_resolutions": [{"index": 12}]},
            context="reference",
            mode="resolver",
        )["kind"]
        == "candidate"
    )

    assert (
        structured_payloads.validate_structured_reference_fields(
            {
                "raw": "missing reference",
                "kind": "unresolved",
                "resolution_status": "unlinked",
                "target_collection": None,
                "target_index": None,
            },
            context="reference",
            mode="resolver",
        )["kind"]
        == "unresolved"
    )


def test_validate_structured_reference_fields_rejects_contradictory_shapes() -> None:
    with pytest.raises(ValueError, match="must be one of"):
        structured_payloads.validate_structured_reference_fields(
            {
                "raw": "Theorems 1 and 2",
                "kind": "grouped",
                "citation": None,
                "target": None,
            },
            context="reference",
            mode="resolver",
        )

    with pytest.raises(ValueError, match="unsupported reference key"):
        structured_payloads.validate_structured_reference_fields(
            {"raw": "Lemma 1", "candidate_resolutions": [{"index": 1}]},
            context="reference",
            mode="resolver",
        )

    with pytest.raises(ValueError, match="unsupported reference key"):
        structured_payloads.validate_structured_reference_fields(
            {
                "raw": "Lemma 1",
                "kind": "absolute",
                "citation": None,
                "target": "1",
                "citation_statement_type": "lemma",
            },
            context="reference",
            mode="resolver",
        )

    with pytest.raises(ValueError, match="requires resolution_method"):
        structured_payloads.validate_structured_reference_fields(
            {
                "raw": "Lemma 1",
                "kind": "absolute",
                "citation": None,
                "target": "1",
                "candidate_resolutions": [{"index": 1}],
                "analysis_status": "failure",
            },
            context="reference",
            mode="resolver",
        )


def test_resolve_references_rejects_malformed_candidate_resolution_field() -> None:
    statement = _resolver_statement(
        references=[{"kind": "candidate", "candidate_resolutions": [{"index": True}]}]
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
        references=[
            {
                "raw": "Equation (1)",
                "kind": "absolute",
                "citation": None,
                "target": None,
                "resolution_method": "equation_bbox",
                "equation_link": {"status": 3},
            }
        ]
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


def test_resolve_references_rejects_malformed_comparison_identity() -> None:
    statement = _resolver_statement(
        references=[
            {
                "raw": "Lemma 1",
                "kind": "absolute",
                "citation": None,
                "target": "1",
                "comparison_identities": [
                    {
                        "category": "statement",
                        "signature": "statement:lemma|2",
                        "statement_type": "lemma",
                        "locator": "1",
                    }
                ],
            }
        ]
    )

    with pytest.raises(
        ValueError,
        match=(
            r"comparison_identities\[0\] signature must match canonical "
            r"identity 'statement:lemma\|1'"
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


def test_resolve_references_keeps_no_kind_raw_text_as_domain_outcome() -> None:
    statement = _resolver_statement(references=[{"raw": "unclassified reference"}])

    result = resolve_references(
        [statement],
        bbox_index=None,
        link_equation_bboxes=False,
        bbox_near_window=40,
        bbox_global_fallback=True,
        bbox_anchor_topk=3,
    )

    resolved_ref = result.statements[0]["references"][0]
    assert resolved_ref["raw"] == "unclassified reference"
    assert resolved_ref["resolution_method"] == "non_absolute_unresolved"


def test_resolve_references_keeps_valid_candidate_reference_as_domain_outcome() -> None:
    statement = _resolver_statement(
        references=[
            {
                "kind": "candidate",
                "candidate_resolutions": [
                    {
                        "index": 12,
                        "type": "Lemma",
                        "labels": ["1"],
                    }
                ],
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
    assert resolved_ref["kind"] == "candidate"
    assert resolved_ref["candidate_resolutions"][0]["index"] == 12
    assert resolved_ref["resolution_method"] == "non_absolute_unresolved"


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


def test_resolver_reference_boundary_returns_canonical_validation_result() -> None:
    source = inspect.getsource(contracts._validate_resolver_reference_payload)

    assert "validate_structured_reference_fields" in source
    assert "return cast(" not in source


def test_structured_reference_validator_dispatches_without_broad_cast() -> None:
    source = inspect.getsource(structured_payloads.validate_structured_reference_fields)

    assert "cast(" not in source
    assert "return _validate_absolute_reference" in source
    assert "return _validate_semantic_reference" in source


def test_structured_identity_validation_delegates_to_identity_module() -> None:
    source = inspect.getsource(structured_payloads._validate_reference_identity_dict)

    assert "reference_identity_from_payload" in source
    assert "statement:" not in source
    assert "semantic_locator:" not in source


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
                        "target": "10",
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
                    "target": "99",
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
                    "target": None,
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
                    "target": "10",
                    "resolved_index": 10,
                    "citation": None,
                },
                {
                    "raw": "Lemma 99",
                    "kind": "absolute",
                    "target": "99",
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
                    "target": "10",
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
                    "target": None,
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
