from __future__ import annotations

import pytest

from doc_processing.references.resolution_state import ReferenceResolutionState


def test_reference_resolution_state_reads_scalar_resolved_index() -> None:
    state = ReferenceResolutionState.from_payload({"resolved_index": 3})

    assert state.is_resolved
    assert state.indices == (3,)
    assert state.primary_index == 3


def test_reference_resolution_state_reads_list_only_resolved_indices() -> None:
    state = ReferenceResolutionState.from_payload({"resolved_indices": [2, 4]})

    assert state.is_resolved
    assert state.indices == (2, 4)
    assert state.primary_index == 2


def test_reference_resolution_state_dedupes_scalar_and_list_indices() -> None:
    state = ReferenceResolutionState.from_payload(
        {"resolved_index": 4, "resolved_indices": [2, 4, 2]}
    )

    assert state.indices == (2, 4)
    assert state.primary_index == 4


def test_reference_resolution_state_accepts_valid_direct_primary() -> None:
    state = ReferenceResolutionState(
        indices=(2, 4),
        primary_index=2,
        resolved_type="Lemma",
    )

    assert state.indices == (2, 4)
    assert state.primary_index == 2
    assert state.resolved_type == "Lemma"


def test_reference_resolution_state_rejects_direct_primary_outside_indices() -> None:
    with pytest.raises(ValueError, match="primary resolved index"):
        ReferenceResolutionState(
            indices=(2, 4),
            primary_index=9,
            resolved_type="Lemma",
        )


def test_reference_resolution_state_rejects_direct_bool_index() -> None:
    with pytest.raises(TypeError, match="resolved indices must be strict integers"):
        ReferenceResolutionState(
            indices=(True,),
            primary_index=None,
            resolved_type=None,
        )


def test_reference_resolution_state_direct_primary_none_stays_none() -> None:
    state = ReferenceResolutionState(
        indices=(2, 4),
        primary_index=None,
        resolved_type="Lemma",
    )

    assert state.indices == (2, 4)
    assert state.primary_index is None


def test_reference_resolution_state_rejects_bool_resolved_index() -> None:
    with pytest.raises(ValueError, match="resolved_index must be an integer"):
        ReferenceResolutionState.from_payload({"resolved_index": True})


def test_reference_resolution_state_rejects_bool_resolved_indices_item() -> None:
    with pytest.raises(ValueError, match="resolved_indices must be an integer"):
        ReferenceResolutionState.from_payload({"resolved_indices": [True]})


def test_reference_resolution_state_applies_resolved_payload_shape() -> None:
    ref = {
        "candidate_resolutions": [{"index": 99}],
        "sub_locator": "old",
    }

    ReferenceResolutionState(
        indices=(2, 4, 2),
        primary_index=4,
        resolved_type="Lemma",
        method="absolute_target_registry",
        confidence="high",
        candidate_resolutions=({"index": 2},),
        sub_locator="(a)",
    ).apply_to_payload(ref)

    assert ref["resolved_index"] == 4
    assert ref["resolved_indices"] == [2, 4]
    assert ref["resolved_type"] == "Lemma"
    assert ref["resolution_method"] == "absolute_target_registry"
    assert ref["resolution_confidence"] == "high"
    assert ref["candidate_resolutions"] == [{"index": 2}]
    assert ref["sub_locator"] == "(a)"


def test_reference_resolution_state_clears_absent_metadata_on_apply() -> None:
    ref = {
        "candidate_resolutions": [{"index": 99}],
        "sub_locator": "old",
        "resolved_indices": [99],
    }

    ReferenceResolutionState(
        indices=(),
        primary_index=None,
        resolved_type=None,
        method="absolute_not_found",
        confidence="low",
    ).apply_to_payload(ref)

    assert ref["resolved_index"] is None
    assert ref["resolved_type"] is None
    assert ref["resolution_method"] == "absolute_not_found"
    assert ref["resolution_confidence"] == "low"
    assert "resolved_indices" not in ref
    assert "candidate_resolutions" not in ref
    assert "sub_locator" not in ref
