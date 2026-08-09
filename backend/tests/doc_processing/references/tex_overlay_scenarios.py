"""Small causal builders for TeX reference-overlay boundary tests."""

from __future__ import annotations

from copy import deepcopy

from doc_processing.latex_utils.references.normalization import normalize_type
from doc_processing.reconciliation.contracts import (
    CanonicalProofDecision,
    ReconciliationResult,
    StatementFragmentDecision,
    StatementPairDecision,
    TexAuthorNumberDecision,
    TexProofAdmissionDecision,
    TexRenderAdmissionDecision,
)
from doc_processing.reconciliation.statement_identity import (
    StatementIdentityDecision,
    llm_identity,
)
from doc_processing.references.tex_overlay import (
    TexReferenceProjectionResult,
    project_reconciled_tex_statement_reference_edges,
)
from doc_processing.tex_source.contracts import (
    ReferenceResolutionStatus,
    ReferenceTargetKind,
    TexCompilationArtifacts,
    TexExtractionResult,
    TexProofCandidate,
    TexReferenceMention,
    TexReferenceTarget,
    TexSourceSpan,
    TexStatement,
)


def source_span(start: int) -> TexSourceSpan:
    return TexSourceSpan("main.tex", start, start + 10, start + 1, start + 1)


def tex_statement(index: int, statement_type: str | None = None) -> TexStatement:
    canonical_type = statement_type or ("theorem" if index == 0 else "proposition")
    return TexStatement(
        tex_id=f"tex-{index}",
        canonical_type=canonical_type,
        environment_name=canonical_type,
        latex_label=f"statement:{index}",
        display_number=str(index + 1),
        raw_tex=f"Statement {index}",
        span=source_span(index * 20),
        source_order=index,
    )


def reference_target(
    index: int,
    kind: ReferenceTargetKind = "statement",
) -> TexReferenceTarget:
    return TexReferenceTarget(
        target_id=f"target-{index}-{kind}",
        target_kind=kind,
        latex_label=f"statement:{index}" if kind == "statement" else f"{kind}:{index}",
        display_number=str(index + 1),
        statement_id=f"tex-{index}" if kind == "statement" else None,
    )


def reference_mention(
    *,
    source: int,
    target: TexReferenceTarget,
    status: ReferenceResolutionStatus = "linked",
    owner_kind: str = "statement",
    owner_id: str | None = None,
    mention_id: str | None = None,
) -> TexReferenceMention:
    return TexReferenceMention(
        mention_id=mention_id or f"mention-{source}-{target.target_id}-{owner_kind}",
        owner_kind=owner_kind,  # type: ignore[arg-type]
        owner_id=owner_id or f"tex-{source}",
        raw_tex=rf"\ref{{{target.latex_label}}}",
        command="ref",
        labels=(target.latex_label or "",),
        span=source_span(100 + source),
        resolution_status=status,
        target_ids=(target.target_id,) if status == "linked" else (),
    )


def tex_extraction_result(
    *mentions: TexReferenceMention,
    targets: tuple[TexReferenceTarget, ...],
    proofs: tuple[TexProofCandidate, ...] = (),
    statements: tuple[TexStatement, ...] | None = None,
) -> TexExtractionResult:
    return TexExtractionResult(
        schema_version=1,
        status="available",
        selected_root="main.tex",
        reachable_files=("main.tex",),
        alternative_roots=(),
        source_tree_hash="source-hash",
        statements=statements or (tex_statement(0), tex_statement(1), tex_statement(2)),
        proof_candidates=proofs,
        reference_mentions=mentions,
        reference_targets=targets,
        compilation=TexCompilationArtifacts(),
    )


def final_statement(
    index: int,
    *,
    references: list[dict[str, object]] | None = None,
    statement_type: str | None = None,
    author_label: str | None = None,
) -> dict[str, object]:
    return {
        "type": statement_type or ("Theorem" if index == 0 else "Proposition"),
        "author_label": author_label or str(index + 1),
        "system_number": str(index + 1),
        "inferred": False,
        "statement": f"Statement {index}",
        "proof": None,
        "equations": [],
        "references": references or [],
        "index": index,
        "part_file": "part.json",
        "part_statement_index": index,
    }


def reconciliation_result(
    tex_result: TexExtractionResult,
    *,
    mapping: dict[int, int] | None = None,
    proof_admissions: tuple[TexProofAdmissionDecision, ...] = (),
    final_statements: tuple[dict[str, object], ...] | None = None,
) -> ReconciliationResult:
    selected_mapping = mapping if mapping is not None else {0: 0, 1: 1, 2: 2}
    final = tuple(
        deepcopy(statement)
        for statement in (
            final_statements or tuple(final_statement(i) for i in range(3))
        )
    )
    proof_text_by_id = {
        proof.proof_id: proof.raw_tex for proof in tex_result.proof_candidates
    }
    for proof in proof_admissions:
        if proof.status == "usable" and proof.owner_final_index is not None:
            final[proof.owner_final_index]["proof"] = proof_text_by_id[proof.proof_id]
    tex_index_by_final = {
        final_index: tex_index for tex_index, final_index in selected_mapping.items()
    }
    number_by_tex: dict[int, TexAuthorNumberDecision] = {}
    for tex_index, statement in enumerate(tex_result.statements):
        final_index = selected_mapping.get(tex_index)
        label = final[final_index]["author_label"] if final_index is not None else None
        number_by_tex[tex_index] = (
            TexAuthorNumberDecision("known", label, "fixture")
            if isinstance(label, str) and label
            else TexAuthorNumberDecision("unknown", None, "fixture")
        )
    admissions = tuple(
        TexRenderAdmissionDecision(
            tex_index=index,
            tex_id=statement.tex_id,
            status="usable" if index in selected_mapping else "ignored",
            reason="usable" if index in selected_mapping else "projection_not_exact",
            author_number=number_by_tex[index],
        )
        for index, statement in enumerate(tex_result.statements)
    )
    pairs = tuple(
        StatementPairDecision(
            tex_index=index,
            tex_id=statement.tex_id,
            outcome="paired" if index in selected_mapping else "unpaired",
            relationship="content_aligned" if index in selected_mapping else "none",
            llm_index=selected_mapping.get(index),
            llm_stable_id=(
                f"part.json#{selected_mapping[index]}"
                if index in selected_mapping
                else None
            ),
            reason="reference projection fixture",
        )
        for index, statement in enumerate(tex_result.statements)
        if index in selected_mapping
    )
    identities: list[StatementIdentityDecision] = []
    for final_index, current in enumerate(final):
        tex_index = tex_index_by_final.get(final_index)
        if tex_index is None:
            identities.append(
                llm_identity(
                    llm_index=final_index,
                    llm_stable_id=f"part.json#{final_index}",
                    llm_type=str(current["type"]),
                    llm_author_label=current["author_label"],  # type: ignore[arg-type]
                )
            )
            continue
        statement = tex_result.statements[tex_index]
        identities.append(
            StatementIdentityDecision(
                canonical_type=normalize_type(str(current["type"])),
                canonical_author_label=current["author_label"],  # type: ignore[arg-type]
                source="tex_paired",
                tex_id=statement.tex_id,
                tex_index=tex_index,
                llm_stable_id=f"part.json#{final_index}",
                llm_index=final_index,
                original_llm_type=str(current["type"]),
                original_llm_author_label=current["author_label"],  # type: ignore[arg-type]
                tex_source_environment=statement.source_environment,
                tex_source_title=statement.source_title,
                tex_display_type=statement.display_type,
                tex_type_mapping=statement.type_mapping,
                tex_author_number=number_by_tex[tex_index],
            )
        )
    fragments = tuple(
        StatementFragmentDecision(
            final_index=index,
            kind="paired_content" if index in tex_index_by_final else "llm",
            tex_index=tex_index_by_final.get(index),
            llm_index=index,
            markdown_start_offset=None,
            markdown_end_offset=None,
            reason="reference projection fixture",
        )
        for index in range(len(final))
    )
    return ReconciliationResult(
        statements=final,  # type: ignore[arg-type]
        statement_text_origins=("llm",) * len(final),
        render_admission_decisions=admissions,
        pair_decisions=pairs,
        fragment_decisions=fragments,
        proof_admission_decisions=proof_admissions,
        canonical_proof_decisions=tuple(
            CanonicalProofDecision(
                final_index=index,
                origin=(
                    "projected_tex"
                    if any(
                        proof.status == "usable" and proof.owner_final_index == index
                        for proof in proof_admissions
                    )
                    else "none"
                ),
                tex_proof_id=next(
                    (
                        proof.proof_id
                        for proof in proof_admissions
                        if proof.status == "usable" and proof.owner_final_index == index
                    ),
                    None,
                ),
                llm_proof_present=False,
            )
            for index in range(len(final))
        ),
        source_order_search_decisions=(),
        statement_identity_decisions=tuple(identities),
        tex_to_final_index=tuple(sorted(selected_mapping.items())),
    )


def project_overlay(
    tex_result: TexExtractionResult,
    *,
    statements: list[dict[str, object]] | None = None,
    reconciliation: ReconciliationResult | None = None,
) -> TexReferenceProjectionResult:
    final = statements or [final_statement(i) for i in range(3)]
    return project_reconciled_tex_statement_reference_edges(
        final,
        tex_result=tex_result,
        reconciliation=reconciliation or reconciliation_result(tex_result),
    )
