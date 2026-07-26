from __future__ import annotations

from collections import UserDict
from typing import Any

import pytest

from doc_processing.references.contracts import (
    ReferenceResolverStatementPayload,
    has_complete_semantic_locator_payload,
)
from doc_processing.references.identity import AbsoluteReferenceIdentity
from doc_processing.references.resolution_state import ReferenceResolutionState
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


class _IndexReadCountingStatement(dict[str, Any]):
    def __init__(self, statement: ReferenceResolverStatementPayload) -> None:
        super().__init__(statement)
        self.index_reads = 0

    def get(self, key: str, default: Any = None) -> Any:
        if key == "index":
            self.index_reads += 1
        return super().get(key, default)


@pytest.mark.parametrize(
    ("reference", "expected"),
    [
        (
            {
                "kind": "semantic",
                "citation_statement_type": "Theorem",
                "citation_statement_number": "2.1",
            },
            True,
        ),
        (
            {
                "kind": "semantic",
                "citation_statement_type": "Theorem",
                "citation_locator": "2.1",
            },
            True,
        ),
        (
            {
                "kind": "absolute",
                "citation_statement_type": "Theorem",
                "citation_statement_number": "2.1",
            },
            False,
        ),
        (
            {
                "kind": "semantic",
                "citation_statement_type": "Theorem",
                "citation_statement_number": "2.1(a)",
            },
            True,
        ),
        (
            {
                "kind": "semantic",
                "citation_statement_type": "Theorem",
                "citation_statement_number": "2.1.",
            },
            True,
        ),
        (
            {
                "kind": "semantic",
                "citation_statement_type": "Theorem",
                "citation_statement_number": ".",
            },
            False,
        ),
    ],
)
def test_has_complete_semantic_locator_payload(
    reference: dict[str, Any],
    expected: bool,
) -> None:
    assert has_complete_semantic_locator_payload(reference) is expected


@pytest.mark.parametrize(
    ("statement", "match"),
    [
        (
            {
                key: value
                for key, value in _resolver_statement().items()
                if key != "references"
            },
            "resolver statement at position 0 is missing required field 'references'",
        ),
        (
            _resolver_statement(references={"raw": "Lemma 1"}),
            r"resolver statement at position 0 field 'references' must be a list",
        ),
        (
            _resolver_statement(references=["bad"]),
            "resolver statement at position 0 reference 0 is not an object",
        ),
        (
            _resolver_statement(references=[{}]),
            r"resolver statement at position 0 reference 0 must contain a "
            "supported reference identity field",
        ),
    ],
)
def test_resolve_references_rejects_malformed_reference_lists_at_entrypoint(
    statement: ReferenceResolverStatementPayload,
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        resolve_references(
            [statement],
            bbox_index=None,
            link_equation_bboxes=False,
            bbox_near_window=40,
            bbox_global_fallback=True,
            bbox_anchor_topk=3,
        )


def test_resolve_references_rejects_malformed_structured_target_identity() -> None:
    statement = _resolver_statement(
        references=[
            {
                "raw": "Lemma 1",
                "kind": "absolute",
                "target": "1",
                "target_identity": {
                    "namespace": "system_number",
                    "source_part": "part.json",
                    "source_statement_index": 0,
                    "source_system_number": "1",
                    "status": "resolved",
                    "statement_index": 0,
                },
            }
        ]
    )

    with pytest.raises(ValueError, match="namespace must be 'chunk_system_number'"):
        resolve_references(
            [statement],
            bbox_index=None,
            link_equation_bboxes=False,
            bbox_near_window=40,
            bbox_global_fallback=True,
            bbox_anchor_topk=3,
        )


@pytest.mark.parametrize(
    "reference",
    [
        {"candidate_resolutions": [{"index": 12}]},
        {"kind": "candidate", "candidate_resolutions": [{"index": 12}]},
        {"resolved_indices": [12]},
        {"citation_items": ["AB12"]},
        {"kind": "semantic", "citation_items": ["AB12"]},
        {"equation_labels": ["eq:main"]},
        {"kind": "absolute", "equation_labels": ["eq:main"]},
        {
            "kind": "absolute",
            "equation_reference": False,
            "equation_labels": ["eq:main"],
        },
        {
            "comparison_identities": [
                {
                    "category": "statement",
                    "signature": "statement:lemma|1",
                    "statement_type": "lemma",
                    "locator": "1",
                }
            ]
        },
        {"equation_link": {"status": "linked_bbox_only"}},
        {"unexpected": {"audit": "metadata"}},
    ],
)
def test_resolve_references_rejects_provenance_only_reference_payloads(
    reference: dict[str, Any],
) -> None:
    statement = _resolver_statement(references=[reference])

    with pytest.raises(
        ValueError,
        match=r"resolver statement at position 0 reference 0 must contain a "
        "supported reference identity field",
    ):
        resolve_references(
            [statement],
            bbox_index=None,
            link_equation_bboxes=False,
            bbox_near_window=40,
            bbox_global_fallback=True,
            bbox_anchor_topk=3,
        )


@pytest.mark.parametrize(
    "reference",
    [
        {"citation_statement_type": "Theorem"},
        {"citation_statement_number": "2.1"},
        {"citation_locator": "2.1"},
    ],
)
def test_resolve_references_rejects_lone_citation_locator_fields(
    reference: dict[str, Any],
) -> None:
    statement = _resolver_statement(references=[reference])

    with pytest.raises(
        ValueError,
        match=r"resolver statement at position 0 reference 0 must contain a "
        "supported reference identity field",
    ):
        resolve_references(
            [statement],
            bbox_index=None,
            link_equation_bboxes=False,
            bbox_near_window=40,
            bbox_global_fallback=True,
            bbox_anchor_topk=3,
        )


@pytest.mark.parametrize(
    "reference",
    [
        {
            "kind": "semantic",
            "citation_statement_type": "Theorem",
            "citation_statement_number": "2.1",
        },
        {
            "kind": "semantic",
            "citation_statement_type": "Theorem",
            "citation_locator": "2.1",
        },
    ],
)
def test_resolve_references_accepts_complete_semantic_locator_payload(
    reference: dict[str, Any],
) -> None:
    statement = _resolver_statement(references=[reference])

    result = resolve_references(
        [statement],
        bbox_index=None,
        link_equation_bboxes=False,
        bbox_near_window=40,
        bbox_global_fallback=True,
        bbox_anchor_topk=3,
    )

    resolved_ref = result.statements[0]["references"][0]
    assert resolved_ref["resolution_method"] == "semantic_locator_deferred"
    assert resolved_ref["resolution_confidence"] == "medium"


def test_resolve_references_accepts_semantic_locator_with_citation_items() -> None:
    statement = _resolver_statement(
        references=[
            {
                "kind": "semantic",
                "citation_statement_type": "Theorem",
                "citation_statement_number": "2.1",
                "citation_items": ["AB12"],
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
    assert resolved_ref["citation_items"] == ["AB12"]
    assert resolved_ref["resolution_method"] == "semantic_locator_deferred"
    assert resolved_ref["resolution_confidence"] == "high"


def test_resolve_references_rejects_non_normalizable_semantic_locator_type() -> None:
    statement = _resolver_statement(
        references=[
            {
                "kind": "semantic",
                "citation_statement_type": "???",
                "citation_statement_number": "!!!",
                "citation_items": ["AB12"],
            }
        ]
    )

    with pytest.raises(
        ValueError,
        match=r"resolver statement at position 0 reference 0 must contain a "
        "supported reference identity field",
    ):
        resolve_references(
            [statement],
            bbox_index=None,
            link_equation_bboxes=False,
            bbox_near_window=40,
            bbox_global_fallback=True,
            bbox_anchor_topk=3,
        )


def test_resolve_references_rejects_non_semantic_locator_payload() -> None:
    statement = _resolver_statement(
        references=[
            {
                "kind": "absolute",
                "citation_statement_type": "Theorem",
                "citation_statement_number": "2.1",
                "citation_items": ["AB12"],
            }
        ]
    )

    with pytest.raises(
        ValueError,
        match=r"resolver statement at position 0 reference 0 must contain a "
        "supported reference identity field",
    ):
        resolve_references(
            [statement],
            bbox_index=None,
            link_equation_bboxes=False,
            bbox_near_window=40,
            bbox_global_fallback=True,
            bbox_anchor_topk=3,
        )


def test_resolve_references_accepts_strict_equation_reference_payload() -> None:
    statement = _resolver_statement(
        references=[
            {
                "kind": "absolute",
                "equation_reference": True,
                "equation_labels": ["eq:main"],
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
    assert resolved_ref["equation_reference"] is True
    assert resolved_ref["equation_labels"] == ["eq:main"]


@pytest.mark.parametrize("equation_reference", [1, "true", None])
def test_resolve_references_rejects_non_bool_equation_reference(
    equation_reference: object,
) -> None:
    statement = _resolver_statement(
        references=[
            {
                "raw": "Equation (1)",
                "kind": "absolute",
                "equation_reference": equation_reference,
                "equation_labels": ["eq:main"],
            }
        ]
    )

    with pytest.raises(
        ValueError,
        match=(
            r"resolver statement at position 0 reference 0 field "
            r"'equation_reference' must be a boolean"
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


def test_resolve_references_preserves_unknown_reference_provenance_fields() -> None:
    statement = _resolver_statement(
        references=[
            {
                "raw": "Lemma 1",
                "kind": "absolute",
                "citation": None,
                "target": "1",
                "unexpected": {"audit": "metadata"},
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

    assert result.statements[0]["references"][0]["unexpected"] == {"audit": "metadata"}


def test_resolve_references_preserves_nested_reference_provenance() -> None:
    statement = _resolver_statement(
        references=[
            {
                "raw": "candidate from audit",
                "kind": "candidate",
                "candidate_resolutions": [{"index": True}],
            },
            {
                "raw": "Equation (1)",
                "kind": "absolute",
                "citation": None,
                "target": None,
                "resolution_method": "equation_bbox",
                "equation_link": {"status": 3},
                "comparison_identities": [
                    {
                        "category": "statement",
                        "signature": "statement:lemma|2",
                        "statement_type": "lemma",
                        "locator": "1",
                    }
                ],
            },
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

    candidate_ref = result.statements[0]["references"][0]
    absolute_ref = result.statements[0]["references"][1]
    assert candidate_ref["candidate_resolutions"] == [{"index": True}]
    equation_link = absolute_ref["equation_link"]
    assert equation_link["status"] == "unresolved"
    assert equation_link["equation_labels"] == ["1"]
    assert equation_link["semantic_resolution"]["method"] == (
        "semantic_owner_not_found"
    )
    assert equation_link["geometry_resolution"]["method"] == "geometry_disabled"
    assert absolute_ref["comparison_identities"][0]["signature"] == "statement:lemma|2"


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


def test_resolve_references_keeps_candidate_provenance_with_identity() -> None:
    statement = _resolver_statement(
        references=[
            {
                "raw": "candidate reference",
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
    assert resolved_ref["raw"] == "candidate reference"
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
    assert [record.as_dict() for record in result.unresolved] == [
        {
            "index": 0,
            "raw": "Lemma 99",
            "target": "99",
            "resolution_method": "not_found",
            "resolution_confidence": None,
            "candidate_resolutions": None,
        }
    ]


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


def test_attach_used_by_links_rejects_malformed_reference_without_mutating() -> None:
    existing_used_by = [{"statement_index": 99, "references": [{"raw": "existing"}]}]
    statement = _resolver_statement(
        references=[{"raw": "Lemma 1", "kind": 3}],
        used_by=existing_used_by,
    )

    with pytest.raises(
        ValueError,
        match=(
            r"resolver statement at position 0 reference 0 field 'kind' "
            "must be a string"
        ),
    ):
        attach_used_by_links([statement])

    assert statement["used_by"] == existing_used_by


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


def test_attach_used_by_links_skips_resolved_citation_without_citation_text() -> None:
    statements = [
        _resolver_statement(index=10),
        _resolver_statement(
            index=20,
            references=[
                {
                    "raw": "Theorem 1 in the cited work",
                    "kind": "semantic",
                    "citation": None,
                    "citation_reference": True,
                    "citation_items": ["AB12"],
                    "resolved_index": 10,
                }
            ],
        ),
    ]

    attach_used_by_links(statements)

    assert statements[0]["used_by"] == []
    assert statements[1]["used_by"] == []


def test_attach_used_by_links_parses_state_but_never_locator_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_calls: list[str] = []
    original_state = ReferenceResolutionState.from_payload

    def spy_state(
        cls: type[ReferenceResolutionState], reference: dict[str, object]
    ) -> ReferenceResolutionState:
        del cls
        state_calls.append(str(reference.get("raw")))
        return original_state(reference)

    def unexpected_identity(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise AssertionError("ordinary reverse links do not need locator identity")

    monkeypatch.setattr(
        ReferenceResolutionState,
        "from_payload",
        classmethod(spy_state),
    )
    monkeypatch.setattr(
        AbsoluteReferenceIdentity,
        "from_reference_payload",
        classmethod(unexpected_identity),
    )
    citation = {
        "raw": "Theorem 1 in [AB12]",
        "kind": "semantic",
        "citation_reference": True,
        "citation_items": ["AB12"],
        "resolved_index": 10,
    }
    equation = {
        "raw": "Equation (1)",
        "kind": "absolute",
        "equation_reference": True,
        "equation_labels": ["1"],
        "resolved_index": 10,
    }
    absolute = {
        "raw": "Lemma 10",
        "kind": "absolute",
        "target": "10",
        "resolved_index": 10,
    }
    statements = [
        _resolver_statement(index=10),
        _resolver_statement(index=20, references=[citation, equation, absolute]),
    ]

    attach_used_by_links(statements)

    assert state_calls == ["Equation (1)", "Lemma 10"]
    assert len(statements[0]["used_by"][0]["references"]) == 2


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


def test_attach_used_by_links_admits_non_dense_statement_identity_once() -> None:
    statements = [
        _IndexReadCountingStatement(_resolver_statement(index=10)),
        _IndexReadCountingStatement(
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
            )
        ),
    ]

    attach_used_by_links(statements)  # type: ignore[arg-type]

    assert [statement.index_reads for statement in statements] == [1, 1]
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


def test_resolve_references_rejects_bool_resolved_indices_before_status() -> None:
    statements = [
        _resolver_statement(index=10),
        _resolver_statement(
            index=20,
            references=[
                {
                    "raw": "previous result",
                    "kind": "relative",
                    "target": None,
                    "resolved_indices": [True],
                    "citation": None,
                }
            ],
        ),
    ]

    with pytest.raises(
        ValueError,
        match=(
            r"resolver statement at position 1 reference 0 field "
            r"'resolved_indices' must be a list of integers"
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
