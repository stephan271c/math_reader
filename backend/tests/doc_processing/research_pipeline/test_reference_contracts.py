from __future__ import annotations

import pytest

from doc_processing.research_pipeline.s02_tex_extract.reference_linking.mention_contracts import (
    ReferenceMention,
)
from doc_processing.research_pipeline.s02_tex_extract.reference_linking.contracts import (
    ReferenceResolutionResult,
    ReferenceTarget,
)
from doc_processing.research_pipeline.s02_tex_extract.reference_linking.ref_object_registry import (
    ReferenceObjectRegistry,
)


def _equation_target() -> ReferenceTarget:
    return ReferenceTarget(
        target_kind="equation",
        index=4,
        label="eq:main",
        locator="2.4",
        display_text="2.4",
        payload={
            "candidate": {
                "display_numbers": ["2.4"],
                "latex_labels": ["eq:main"],
                "source_file": "paper.tex",
                "source_file_rel": "paper.tex",
                "line_number": 12,
                "line_context": {"prev": "", "line": "x=y", "next": ""},
                "content_excerpt": "x=y",
            },
            "provenance": "source_registry",
        },
    )


def _bibliography_target() -> ReferenceTarget:
    return ReferenceTarget(
        target_kind="bibliography",
        index=2,
        label="Smith24",
        display_text="12",
        payload={
            "entry": {
                "bib_key": "Smith24",
                "citation_marker": "12",
                "entry_text": "Smith.",
                "source_file": "refs.bib",
                "source_file_rel": "refs.bib",
                "provenance": "source_registry",
            }
        },
    )


def _non_math_target() -> ReferenceTarget:
    return ReferenceTarget(
        target_kind="non_math",
        index=1,
        label="fig:main",
        display_text="fig:main",
        payload={
            "candidate": {
                "object_type": "figure",
                "latex_label": "fig:main",
                "source_file": "paper.tex",
                "source_file_rel": "paper.tex",
                "line_number": 8,
                "line_context": {"prev": "", "line": "figure", "next": ""},
                "content_excerpt": "figure",
            }
        },
    )


def _label_target() -> ReferenceTarget:
    return ReferenceTarget(
        target_kind="label",
        index=1,
        label="sec:intro",
        display_text="sec:intro",
        payload={
            "candidate": {
                "latex_label": "sec:intro",
                "source_file": "paper.tex",
                "source_file_rel": "paper.tex",
                "line_number": 5,
                "line_context": {"prev": "", "line": "intro", "next": ""},
                "content_excerpt": "intro",
            }
        },
    )


def _mention() -> ReferenceMention:
    mention = ReferenceMention.from_legacy_payload(
        {"raw": "Lemma 1", "kind": "absolute", "_parsed_type": "lemma"}
    )
    assert mention is not None
    return mention


def test_reference_mention_payload_round_trip_preserves_legacy_fields() -> None:
    payload = {
        "raw": r"\eqref{eq:main}",
        "kind": "absolute",
        "citation": None,
        "target": None,
        "_ref_label": "eq:main",
        "_command": "eqref",
        "_confidence_tier": "high",
    }

    mention = ReferenceMention.from_legacy_payload(payload)

    assert mention is not None
    assert mention.label == "eq:main"
    assert mention.command == "eqref"
    assert mention.to_legacy_payload() == payload


def test_semantic_reference_mention_round_trip_preserves_citation_locator_fields() -> (
    None
):
    payload = {
        "raw": "Theorem 3.2 [Smith24]",
        "kind": "semantic",
        "citation": "[Smith24]",
        "target": None,
        "citation_items": ["Smith24"],
        "citation_statement_type": "theorem",
        "citation_statement_number": "3.2",
        "citation_locator": "3.2",
        "citation_statement_name": "Smith theorem",
    }

    mention = ReferenceMention.from_legacy_payload(payload)

    assert mention is not None
    assert mention.ref_type == "theorem"
    assert mention.locator == "3.2"
    assert mention.to_legacy_payload() == {
        **payload,
        "_citation_item": "Smith24",
    }


def test_parser_created_semantic_mention_emits_private_citation_item_only() -> None:
    payload = ReferenceMention(
        raw_text=r"\cite{smith24}",
        kind="semantic",
        citation="[smith24]",
        citation_items=("smith24",),
        metadata={"target": None},
    ).to_legacy_payload()

    assert payload == {
        "raw": r"\cite{smith24}",
        "kind": "semantic",
        "citation": "[smith24]",
        "target": None,
        "_citation_item": "smith24",
    }


def test_parser_created_multi_semantic_mention_preserves_private_citation_items() -> (
    None
):
    payload = ReferenceMention(
        raw_text="[AB16, CD17, Theorem 2.1]",
        kind="semantic",
        citation="[AB16, CD17, Theorem 2.1]",
        citation_items=("AB16", "CD17"),
        ref_type="theorem",
        locator="2.1",
        metadata={
            "target": None,
            "citation_statement_type": "theorem",
            "citation_statement_number": "2.1",
            "citation_locator": "2.1",
        },
    ).to_legacy_payload()
    mention = ReferenceMention.from_legacy_payload(payload)

    assert payload["_citation_items"] == ["AB16", "CD17"]
    assert payload["_citation_item"] == "AB16"
    assert "citation_items" not in payload
    assert mention is not None
    assert mention.citation_items == ("AB16", "CD17")


def test_resolution_result_converts_to_legacy_statement_payload() -> None:
    mention = ReferenceMention.from_legacy_payload(
        {"raw": "Theorem 2.1", "kind": "absolute", "_parsed_type": "theorem"}
    )
    assert mention is not None
    result = ReferenceResolutionResult.linked(
        mention,
        ReferenceTarget(
            target_kind="statement",
            index=3,
            statement_index=3,
            locator="2.1",
            display_text="2.1",
        ),
        reason="resolved",
    )

    legacy = result.to_legacy_payload(
        base_payload={"raw": "Theorem 2.1", "kind": "absolute"}
    )

    assert legacy["target_collection"] == "statements"
    assert legacy["target_index"] == 3
    assert legacy["target"] == "2.1"
    assert legacy["orphaned"] is False
    assert legacy["resolution_status"] == "linked"


def test_reference_target_ref_object_payloads() -> None:
    assert (
        ReferenceTarget(target_kind="statement", index=3).ref_object_payload() is None
    )
    assert _equation_target().ref_object_payload() == {
        "object_type": "equation",
        "provenance": "source_registry",
        "display_number": "2.4",
        "latex_label": "eq:main",
        "source_file": "paper.tex",
        "source_file_rel": "paper.tex",
        "line_number": 12,
        "line_context": {"prev": "", "line": "x=y", "next": ""},
        "content_excerpt": "x=y",
    }
    assert _bibliography_target().ref_object_payload() == {
        "object_type": "bibliography",
        "provenance": "source_registry",
        "bib_key": "Smith24",
        "citation_marker": "12",
        "entry_text": "Smith.",
        "source_file": "refs.bib",
        "source_file_rel": "refs.bib",
    }
    assert _non_math_target().ref_object_payload() == {
        "object_type": "figure",
        "provenance": "source_registry",
        "latex_label": "fig:main",
        "source_file": "paper.tex",
        "source_file_rel": "paper.tex",
        "line_number": 8,
        "line_context": {"prev": "", "line": "figure", "next": ""},
        "content_excerpt": "figure",
    }
    assert _label_target().ref_object_payload() == {
        "object_type": "label",
        "provenance": "source_registry",
        "latex_label": "sec:intro",
        "source_file": "paper.tex",
        "source_file_rel": "paper.tex",
        "line_number": 5,
        "line_context": {"prev": "", "line": "intro", "next": ""},
        "content_excerpt": "intro",
    }


def test_reference_target_ref_object_keys() -> None:
    assert ReferenceTarget(target_kind="statement", index=3).ref_object_key() is None
    assert _equation_target().ref_object_key() == (
        "equation",
        "paper.tex",
        12,
        "2.4",
        "eq:main",
        "paper.tex",
    )
    assert _bibliography_target().ref_object_key() == ("bibliography", "Smith24")
    assert _non_math_target().ref_object_key() == (
        "non_math",
        "figure",
        "fig:main",
        "paper.tex",
        "paper.tex",
        8,
    )
    assert _label_target().ref_object_key() == (
        "label",
        "sec:intro",
        "paper.tex",
        "paper.tex",
        5,
    )


def test_reference_object_registry_reuses_duplicate_equation_target() -> None:
    registry = ReferenceObjectRegistry()

    first = registry.intern(_equation_target())
    duplicate = registry.intern(_equation_target())

    assert first.index == 0
    assert duplicate.index == 0
    assert len(registry.ref_objects) == 1
    assert registry.ref_objects[0]["object_type"] == "equation"


def test_reference_object_registry_passes_statement_target_through() -> None:
    registry = ReferenceObjectRegistry()
    target = ReferenceTarget(target_kind="statement", index=3, statement_index=3)

    projected = registry.intern(target)

    assert projected is target
    assert registry.ref_objects == []


def test_reference_object_registry_rejects_non_statement_without_ref_object_spec(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry = ReferenceObjectRegistry()
    monkeypatch.setattr(ReferenceTarget, "_ref_object_spec", lambda self: None)

    with pytest.raises(
        ValueError, match="non_math reference target must produce a ref_object"
    ):
        registry.intern(_non_math_target())


def test_reference_target_rejects_unknown_target_kind() -> None:
    with pytest.raises(ValueError, match="unknown reference target kind"):
        ReferenceTarget(target_kind="figure", index=0)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("target", "method_name", "expected"),
    [
        (
            ReferenceTarget(
                target_kind="equation",
                index=0,
                payload={"candidate": []},
            ),
            "ref_object_payload",
            "linked equation reference target candidate payload must be a mapping",
        ),
        (
            ReferenceTarget(
                target_kind="equation",
                index=0,
                payload={
                    "candidate": {
                        "line_number": True,
                        "line_context": {},
                        "content_excerpt": "",
                    }
                },
            ),
            "ref_object_payload",
            "linked equation reference target line_number must be an int",
        ),
        (
            ReferenceTarget(
                target_kind="equation",
                index=0,
                payload={"candidate": {"line_number": 1, "content_excerpt": ""}},
            ),
            "ref_object_payload",
            "linked equation reference target line_context is required",
        ),
        (
            ReferenceTarget(
                target_kind="equation",
                index=0,
                payload={"candidate": {"line_number": 1, "line_context": {}}},
            ),
            "ref_object_payload",
            "linked equation reference target content_excerpt is required",
        ),
        (
            ReferenceTarget(
                target_kind="bibliography",
                index=0,
                payload={"entry": []},
            ),
            "ref_object_payload",
            "linked bibliography reference target entry payload must be a mapping",
        ),
        (
            ReferenceTarget(
                target_kind="bibliography",
                index=0,
                payload={"entry": {"bib_key": " "}},
            ),
            "ref_object_payload",
            "linked bibliography reference target bib_key must be a non-empty string",
        ),
        (
            ReferenceTarget(
                target_kind="label",
                index=0,
                payload={"candidate": {}},
            ),
            "ref_object_payload",
            "linked label reference target latex_label must be a non-empty string",
        ),
        (
            ReferenceTarget(
                target_kind="non_math",
                index=0,
                payload={"candidate": {}},
            ),
            "ref_object_payload",
            ("linked non_math reference target object_type must be a non-empty string"),
        ),
    ],
)
def test_reference_target_ref_object_validation_fails_fast(
    target: ReferenceTarget, method_name: str, expected: str
) -> None:
    method = getattr(target, method_name)

    with pytest.raises(ValueError, match=expected):
        method()


def test_resolution_result_rejects_linked_without_target() -> None:
    mention = ReferenceMention.from_legacy_payload(
        {"raw": "Theorem 2.1", "kind": "absolute", "_parsed_type": "theorem"}
    )
    assert mention is not None

    with pytest.raises(
        ValueError, match="linked reference resolution requires a target"
    ):
        ReferenceResolutionResult(
            mention=mention,
            status="linked",
            candidate_count=1,
        )


def test_resolution_result_rejects_unknown_status() -> None:
    mention = ReferenceMention.from_legacy_payload(
        {"raw": "Theorem 2.1", "kind": "absolute", "_parsed_type": "theorem"}
    )
    assert mention is not None

    with pytest.raises(ValueError, match="unknown reference resolution status"):
        ReferenceResolutionResult(
            mention=mention,
            status="deferred",  # type: ignore[arg-type]
        )


def test_resolution_result_rejects_negative_candidate_count() -> None:
    mention = ReferenceMention.from_legacy_payload(
        {"raw": "Theorem 2.1", "kind": "absolute", "_parsed_type": "theorem"}
    )
    assert mention is not None

    with pytest.raises(ValueError, match="candidate_count must be >= 0"):
        ReferenceResolutionResult(
            mention=mention,
            status="unlinked",
            candidate_count=-1,
        )


def test_resolution_result_rejects_unlinked_with_target() -> None:
    mention = ReferenceMention.from_legacy_payload(
        {"raw": "Theorem 2.1", "kind": "absolute", "_parsed_type": "theorem"}
    )
    assert mention is not None

    with pytest.raises(
        ValueError, match="unlinked reference resolution must not carry"
    ):
        ReferenceResolutionResult(
            mention=mention,
            status="unlinked",
            target=ReferenceTarget(target_kind="statement", index=3),
        )


def test_resolution_result_rejects_out_of_scope_with_target() -> None:
    mention = ReferenceMention.from_legacy_payload(
        {"raw": r"\ref{fig:main}", "kind": "absolute", "_ref_label": "fig:main"}
    )
    assert mention is not None

    with pytest.raises(
        ValueError, match="out_of_scope reference resolution must not carry"
    ):
        ReferenceResolutionResult(
            mention=mention,
            status="out_of_scope",
            target=ReferenceTarget(target_kind="non_math", index=0),
        )


def test_resolution_result_rejects_linked_zero_candidate_count() -> None:
    mention = ReferenceMention.from_legacy_payload(
        {"raw": "Lemma 1", "kind": "absolute", "_parsed_type": "lemma"}
    )
    assert mention is not None

    with pytest.raises(ValueError, match="candidate_count >= 1"):
        ReferenceResolutionResult(
            mention=mention,
            status="linked",
            target=ReferenceTarget(target_kind="statement", index=3),
            candidate_count=0,
        )


def test_resolution_result_linked_rejects_explicit_empty_candidates() -> None:
    mention = _mention()
    target = ReferenceTarget(target_kind="statement", index=3)

    with pytest.raises(ValueError, match="candidate_count >= 1"):
        ReferenceResolutionResult.linked(mention, target, candidates=[])


def test_resolution_result_ambiguous_rejects_empty_candidates() -> None:
    with pytest.raises(ValueError, match="at least two candidates"):
        ReferenceResolutionResult.ambiguous(_mention(), candidates=[])


def test_resolution_result_ambiguous_rejects_single_candidate() -> None:
    with pytest.raises(ValueError, match="at least two candidates"):
        ReferenceResolutionResult.ambiguous(
            _mention(),
            candidates=[ReferenceTarget(target_kind="statement", index=3)],
        )


def test_resolution_result_choose_preserves_candidate_cardinality_semantics() -> None:
    mention = _mention()
    first = ReferenceTarget(target_kind="statement", index=3)
    second = ReferenceTarget(target_kind="statement", index=4)

    assert ReferenceResolutionResult.choose(mention, []) is None

    linked = ReferenceResolutionResult.choose(mention, [first])
    assert linked is not None
    assert linked.status == "linked"
    assert linked.target == first
    assert linked.candidate_targets == (first,)

    ambiguous = ReferenceResolutionResult.choose(mention, [first, second])
    assert ambiguous is not None
    assert ambiguous.status == "unlinked"
    assert ambiguous.reason == "ambiguous"
    assert ambiguous.candidate_targets == (first, second)


def test_resolution_result_rejects_candidate_count_mismatch() -> None:
    mention = ReferenceMention.from_legacy_payload(
        {"raw": "Lemma 1", "kind": "absolute", "_parsed_type": "lemma"}
    )
    assert mention is not None
    target = ReferenceTarget(target_kind="statement", index=3)

    with pytest.raises(ValueError, match="candidate_count must match"):
        ReferenceResolutionResult(
            mention=mention,
            status="linked",
            target=target,
            candidate_count=99,
            candidate_targets=(target,),
        )


def test_resolution_result_rejects_linked_target_missing_from_candidates() -> None:
    mention = ReferenceMention.from_legacy_payload(
        {"raw": "Lemma 1", "kind": "absolute", "_parsed_type": "lemma"}
    )
    assert mention is not None
    selected = ReferenceTarget(target_kind="statement", index=3)
    other = ReferenceTarget(target_kind="statement", index=4)

    with pytest.raises(ValueError, match="target must be included"):
        ReferenceResolutionResult(
            mention=mention,
            status="linked",
            target=selected,
            candidate_count=1,
            candidate_targets=(other,),
        )


def test_resolution_result_preserves_zero_statement_index() -> None:
    mention = ReferenceMention.from_legacy_payload(
        {"raw": "Lemma 1", "kind": "absolute", "_parsed_type": "lemma"}
    )
    assert mention is not None
    result = ReferenceResolutionResult.linked(
        mention,
        ReferenceTarget(
            target_kind="statement",
            index=99,
            statement_index=0,
            locator="1",
            display_text="1",
        ),
        reason="resolved",
    )

    legacy = result.to_legacy_payload(
        base_payload={"raw": "Lemma 1", "kind": "absolute"}
    )

    assert legacy["target_index"] == 0


def test_resolution_result_projects_out_of_scope_payload() -> None:
    mention = ReferenceMention.from_legacy_payload(
        {"raw": r"\ref{fig:main}", "kind": "absolute", "_ref_label": "fig:main"}
    )
    assert mention is not None
    result = ReferenceResolutionResult.out_of_scope(
        mention,
        reason="out_of_scope",
        candidates=(ReferenceTarget(target_kind="non_math", index=0),),
        metadata={"scope_reason": "figure"},
    )

    legacy = result.to_legacy_payload(
        base_payload={"raw": r"\ref{fig:main}", "kind": "absolute"}
    )

    assert legacy["target_collection"] is None
    assert legacy["target_index"] is None
    assert legacy["candidate_count"] == 0
    assert legacy["resolution_status"] == "out_of_scope"
    assert legacy["ref_scope"] == "non_math"
    assert legacy["out_of_scope_reason"] == "figure"
    assert legacy["orphan_reason"] == "out_of_scope"
