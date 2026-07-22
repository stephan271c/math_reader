from __future__ import annotations

import pytest

from doc_processing.tex_source.reference_linking.contracts import (
    ReferenceResolutionResult,
    ReferenceTarget,
)
from doc_processing.tex_source.reference_linking.mention_contracts import (
    ReferenceMention,
)


def _mention() -> ReferenceMention:
    return ReferenceMention(raw_text=r"\ref{one}", kind="absolute", label="one")


def test_resolution_choose_links_only_a_single_candidate() -> None:
    target = ReferenceTarget(target_kind="statement", index=0, statement_index=0)

    linked = ReferenceResolutionResult.choose(_mention(), [target])
    ambiguous = ReferenceResolutionResult.choose(_mention(), [target, target])

    assert linked is not None and linked.status == "linked"
    assert ambiguous is not None and ambiguous.reason == "ambiguous"


def test_resolution_rejects_linked_result_without_target() -> None:
    with pytest.raises(ValueError, match="requires a target"):
        ReferenceResolutionResult(
            mention=_mention(),
            status="linked",
            candidate_count=0,
        )


def test_resolution_rejects_candidate_count_mismatch() -> None:
    with pytest.raises(ValueError, match="must match"):
        ReferenceResolutionResult(
            mention=_mention(),
            status="unlinked",
            candidate_count=1,
        )


def test_reference_target_rejects_unknown_kind() -> None:
    with pytest.raises(ValueError, match="unknown reference target kind"):
        ReferenceTarget(target_kind="video", index=0)  # type: ignore[arg-type]
