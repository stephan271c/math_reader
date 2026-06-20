from __future__ import annotations

import pytest

from doc_processing.research_pipeline.s02_tex_extract.reference_linking.mention_contracts import (
    ReferenceMention,
)
from doc_processing.research_pipeline.s02_tex_extract.reference_linking.contracts import (
    ReferenceResolutionResult,
    ReferenceTarget,
)
from doc_processing.research_pipeline.s02_tex_extract.reference_linking.legacy_payloads import (
    reference_mention_from_payload,
    reference_mention_to_payload,
    reference_resolution_to_legacy_payload,
)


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

    mention = reference_mention_from_payload(payload)

    assert mention is not None
    assert mention.label == "eq:main"
    assert mention.command == "eqref"
    assert reference_mention_to_payload(mention) == payload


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

    mention = reference_mention_from_payload(payload)

    assert mention is not None
    assert mention.ref_type == "theorem"
    assert mention.locator == "3.2"
    assert reference_mention_to_payload(mention) == {
        **payload,
        "_citation_item": "Smith24",
    }


def test_parser_created_semantic_mention_emits_private_citation_item_only() -> None:
    payload = reference_mention_to_payload(
        ReferenceMention(
            raw_text=r"\cite{smith24}",
            kind="semantic",
            citation="[smith24]",
            citation_items=("smith24",),
            metadata={"target": None},
        )
    )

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
    payload = reference_mention_to_payload(
        ReferenceMention(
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
        )
    )
    mention = reference_mention_from_payload(payload)

    assert payload["_citation_items"] == ["AB16", "CD17"]
    assert payload["_citation_item"] == "AB16"
    assert "citation_items" not in payload
    assert mention is not None
    assert mention.citation_items == ("AB16", "CD17")


def test_resolution_result_converts_to_legacy_statement_payload() -> None:
    mention = reference_mention_from_payload(
        {"raw": "Theorem 2.1", "kind": "absolute", "_parsed_type": "theorem"}
    )
    assert mention is not None
    result = ReferenceResolutionResult(
        mention=mention,
        status="linked",
        target=ReferenceTarget(
            target_kind="statement",
            index=3,
            statement_index=3,
            locator="2.1",
            display_text="2.1",
        ),
        reason="resolved",
        candidate_count=1,
    )

    legacy = reference_resolution_to_legacy_payload(
        result,
        base_payload={"raw": "Theorem 2.1", "kind": "absolute"},
    )

    assert legacy["target_collection"] == "statements"
    assert legacy["target_index"] == 3
    assert legacy["target"] == "2.1"
    assert legacy["orphaned"] is False
    assert legacy["resolution_status"] == "linked"


def test_resolution_result_rejects_linked_without_target() -> None:
    mention = reference_mention_from_payload(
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
    mention = reference_mention_from_payload(
        {"raw": "Theorem 2.1", "kind": "absolute", "_parsed_type": "theorem"}
    )
    assert mention is not None

    with pytest.raises(ValueError, match="unknown reference resolution status"):
        ReferenceResolutionResult(
            mention=mention,
            status="deferred",  # type: ignore[arg-type]
        )


def test_resolution_result_rejects_negative_candidate_count() -> None:
    mention = reference_mention_from_payload(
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
    mention = reference_mention_from_payload(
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
    mention = reference_mention_from_payload(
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
    mention = reference_mention_from_payload(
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


def test_resolution_result_rejects_candidate_count_mismatch() -> None:
    mention = reference_mention_from_payload(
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
    mention = reference_mention_from_payload(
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
    mention = reference_mention_from_payload(
        {"raw": "Lemma 1", "kind": "absolute", "_parsed_type": "lemma"}
    )
    assert mention is not None
    result = ReferenceResolutionResult(
        mention=mention,
        status="linked",
        target=ReferenceTarget(
            target_kind="statement",
            index=99,
            statement_index=0,
            locator="1",
            display_text="1",
        ),
        reason="resolved",
        candidate_count=1,
    )

    legacy = reference_resolution_to_legacy_payload(
        result,
        base_payload={"raw": "Lemma 1", "kind": "absolute"},
    )

    assert legacy["target_index"] == 0


def test_resolution_result_projects_out_of_scope_payload() -> None:
    mention = reference_mention_from_payload(
        {"raw": r"\ref{fig:main}", "kind": "absolute", "_ref_label": "fig:main"}
    )
    assert mention is not None
    result = ReferenceResolutionResult(
        mention=mention,
        status="out_of_scope",
        reason="out_of_scope",
        candidate_count=1,
        metadata={"scope_reason": "figure"},
    )

    legacy = reference_resolution_to_legacy_payload(
        result,
        base_payload={"raw": r"\ref{fig:main}", "kind": "absolute"},
    )

    assert legacy["target_collection"] is None
    assert legacy["target_index"] is None
    assert legacy["candidate_count"] == 0
    assert legacy["resolution_status"] == "out_of_scope"
    assert legacy["ref_scope"] == "non_math"
    assert legacy["out_of_scope_reason"] == "figure"
    assert legacy["orphan_reason"] == "out_of_scope"
