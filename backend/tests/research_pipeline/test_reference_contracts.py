from __future__ import annotations

from dataclasses import replace

import pytest

from doc_processing.latex_utils.references.normalization import SourceLabelKey
from doc_processing.tex_source.reference_linking.contracts import (
    ReferenceResolutionResult,
)
from doc_processing.tex_source.contracts import (
    ProofOwnershipResolution,
    TexCompilationArtifacts,
    TexExtractionResult,
    TexProofCandidate,
    TexReferenceMention,
    TexReferenceTarget,
    TexSourceSpan,
    TexStatement,
)
from doc_processing.tex_source.reference_linking.mention_contracts import (
    ReferenceMention,
)


def _mention() -> ReferenceMention:
    return ReferenceMention(raw_text=r"\ref{one}", kind="absolute", label="one")


def test_resolution_choose_links_only_a_single_candidate() -> None:
    target = TexReferenceTarget(
        target_id="target-0", target_kind="statement", statement_id="statement-0"
    )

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
        TexReferenceTarget(
            target_id="target-0",
            target_kind="video",  # type: ignore[arg-type]
        )


def _statement(index: int, *, tex_id: str | None = None) -> TexStatement:
    return TexStatement(
        tex_id=tex_id or f"statement-{index}",
        canonical_type="theorem",
        environment_name="theorem",
        latex_label=None,
        display_number=None,
        raw_tex="A statement.",
        span=TexSourceSpan("main.tex", index, index + 1, 1, 1),
        source_order=index,
    )


def _result(
    *,
    statements: tuple[TexStatement, ...] | None = None,
    proofs: tuple[TexProofCandidate, ...] = (),
    mentions: tuple[TexReferenceMention, ...] = (),
    targets: tuple[TexReferenceTarget, ...] = (),
) -> TexExtractionResult:
    return TexExtractionResult(
        schema_version=1,
        status="available",
        selected_root="main.tex",
        reachable_files=("main.tex",),
        alternative_roots=(),
        source_tree_hash="hash",
        statements=statements or (_statement(0),),
        proof_candidates=proofs,
        reference_mentions=mentions,
        reference_targets=targets,
        compilation=TexCompilationArtifacts(),
    )


def _reference_mention(
    *, owner_id: str = "statement-0", target_ids: tuple[str, ...] = ("target-0",)
) -> TexReferenceMention:
    return TexReferenceMention(
        mention_id="mention-0",
        owner_kind="statement",
        owner_id=owner_id,
        raw_tex=r"\ref{x}",
        command="ref",
        labels=("x",),
        span=TexSourceSpan("main.tex", 0, 1, 1, 1),
        resolution_status="linked",
        target_ids=target_ids,
    )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (
            {
                "statements": (
                    _statement(0, tex_id="duplicate"),
                    _statement(1, tex_id="duplicate"),
                )
            },
            "statement identities must be unique",
        ),
        (
            {
                "proofs": tuple(
                    TexProofCandidate(
                        proof_id="duplicate",
                        raw_tex="Proof.",
                        span=TexSourceSpan("main.tex", index, index + 1, 1, 1),
                        source_order=index,
                        title=None,
                        ownership=ProofOwnershipResolution(
                            status="none", claim_kind="none"
                        ),
                    )
                    for index in range(2)
                )
            },
            "proof identities must be unique",
        ),
        (
            {
                "mentions": (
                    _reference_mention(target_ids=()),
                    _reference_mention(target_ids=()),
                )
            },
            "reference mention identities must be unique",
        ),
        (
            {
                "targets": (
                    TexReferenceTarget(target_id="duplicate", target_kind="equation"),
                    TexReferenceTarget(target_id="duplicate", target_kind="equation"),
                )
            },
            "reference target identities must be unique",
        ),
    ],
)
def test_extraction_result_rejects_duplicate_ids_at_construction(
    kwargs: dict[str, object], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        _result(**kwargs)  # type: ignore[arg-type]


def test_extraction_result_rejects_unknown_owner_and_target_at_construction() -> None:
    target = TexReferenceTarget(
        target_id="target-0", target_kind="statement", statement_id="statement-0"
    )
    with pytest.raises(ValueError, match="unknown owner"):
        _result(mentions=(_reference_mention(owner_id="missing"),), targets=(target,))
    with pytest.raises(ValueError, match="unknown targets"):
        _result(
            mentions=(_reference_mention(target_ids=("missing",)),), targets=(target,)
        )


def test_extraction_result_rejects_linked_mention_without_exactly_one_target() -> None:
    with pytest.raises(ValueError, match="requires one target"):
        _result(mentions=(_reference_mention(target_ids=()),))


def test_extraction_result_rejects_associated_proof_without_owner() -> None:
    with pytest.raises(ValueError, match="requires one owner and method"):
        ProofOwnershipResolution(
            status="resolved", claim_kind="structural", method="structural"
        )


def test_proof_ownership_rejects_contradictory_shapes() -> None:
    with pytest.raises(ValueError, match="cannot carry claim state"):
        ProofOwnershipResolution(
            status="none", claim_kind="none", raw_claim="Theorem 1"
        )
    with pytest.raises(ValueError, match="exact label evidence"):
        ProofOwnershipResolution(
            status="failed",
            claim_kind="source_label",
            failure="unresolved",
            raw_claim=r"\ref{x}",
        )
    with pytest.raises(ValueError, match="unknown proof ownership claim"):
        ProofOwnershipResolution(
            status="failed",
            claim_kind="visible",  # type: ignore[arg-type]
            failure="unresolved",
            raw_claim="Theorem 1",
            claim_type="theorem",
        )


def test_extraction_result_rejects_resolved_claim_that_disagrees_with_owner() -> None:
    owner = replace(_statement(0), latex_label="right", display_number="1")
    proof = TexProofCandidate(
        proof_id="proof-0",
        raw_tex="Proof.",
        span=TexSourceSpan("main.tex", 1, 2, 1, 1),
        source_order=1,
        title=None,
        ownership=ProofOwnershipResolution(
            status="resolved",
            claim_kind="source_label",
            owner_statement_id=owner.tex_id,
            method="exact_source_label",
            raw_claim=r"\ref{wrong}",
            claim_labels=(SourceLabelKey("wrong"),),
        ),
    )

    with pytest.raises(ValueError, match="label claim disagrees"):
        _result(statements=(owner,), proofs=(proof,))


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("owner_kind", "bogus", "unknown owner kind"),
        ("resolution_status", "bogus", "unknown resolution status"),
    ],
)
def test_extraction_result_rejects_unknown_mention_enums(
    field: str, value: str, match: str
) -> None:
    proof = TexProofCandidate(
        proof_id="proof-0",
        raw_tex="Proof.",
        span=TexSourceSpan("main.tex", 1, 2, 1, 1),
        source_order=1,
        title=None,
        ownership=ProofOwnershipResolution(status="none", claim_kind="none"),
    )
    changes = {"owner_kind": "proof", "resolution_status": "unlinked"}
    changes[field] = value
    mention = replace(
        _reference_mention(owner_id="proof-0", target_ids=()),
        **changes,  # type: ignore[arg-type]
    )
    with pytest.raises(ValueError, match=match):
        _result(proofs=(proof,), mentions=(mention,))
