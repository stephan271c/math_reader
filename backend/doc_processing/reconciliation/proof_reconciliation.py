"""Admit TeX proofs once, then publish by represented statement ownership."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence

from doc_processing.layout.artifacts.bbox_index import OcrPageMarkdownSpan
from doc_processing.matching.content import PreparedStatementContent
from doc_processing.text_spans import TextSpan
from doc_processing.tex_source.contracts import TexExtractionResult, TexProofCandidate

from .contracts import (
    CanonicalProofDecision,
    ReconciledStatementPayload,
    ReconciliationPolicy,
    TexProofAdmissionDecision,
    TexProofAdmissionReason,
    TexRenderAdmissionDecision,
)
from .intervals import spans_intersect
from .location import OcrLocationDecision, OcrLocationIndex
from .page_search import locate_with_page_hints
from .source_order import (
    SourceOrderAnchor,
    SourceOrderSearchDecision,
    plan_source_order_search_bound,
)


def _candidate_admission_reason(
    proof: TexProofCandidate,
    *,
    tex_result: TexExtractionResult,
    owner_tex_index: int | None,
    owner_final_index: int | None,
    statement_admission_by_index: Mapping[int, TexRenderAdmissionDecision],
) -> TexProofAdmissionReason:
    if proof.ownership.status != "resolved" or owner_tex_index is None:
        return "unresolved_owner"
    owner_admission = statement_admission_by_index.get(owner_tex_index)
    if owner_admission is None or owner_admission.status != "usable":
        return "owner_not_admitted"
    if owner_final_index is None:
        raise ValueError("usable TeX proof owner is missing from the final mapping")
    if (
        proof.document_position is None
        or proof.span.source_file not in tex_result.reachable_files
    ):
        return "unexecuted_occurrence"
    if (
        not proof.raw_tex.strip()
        or proof.span.char_end <= proof.span.char_start
        or proof.span.char_end - proof.span.char_start != len(proof.raw_tex)
        or proof.span.line_end < proof.span.line_start
    ):
        return "malformed_boundaries"
    projection = tex_result.proof_display_projections.get(proof.proof_id)
    if projection is None:
        return "projection_missing"
    if (
        projection.status != "rendered"
        or projection.markdown is None
        or not projection.markdown.strip()
        or projection.diagnostics
        or not PreparedStatementContent.from_text(projection.markdown).tokens
    ):
        return "projection_not_exact"
    return "usable"


def admit_tex_proofs(
    *,
    tex_result: TexExtractionResult | None,
    statement_admissions: tuple[TexRenderAdmissionDecision, ...],
    tex_to_final_index: Mapping[int, int],
) -> tuple[TexProofAdmissionDecision, ...]:
    """Evaluate every proof candidate once and abstain symmetrically on conflicts."""

    if tex_result is None:
        return ()
    owner_index_by_id = {
        statement.tex_id: index for index, statement in enumerate(tex_result.statements)
    }
    admission_by_index = {row.tex_index: row for row in statement_admissions}
    provisional: list[TexProofAdmissionDecision] = []
    for proof in tex_result.proof_candidates:
        owner_tex_index = owner_index_by_id.get(
            proof.ownership.owner_statement_id or ""
        )
        owner_final_index = (
            tex_to_final_index.get(owner_tex_index)
            if owner_tex_index is not None
            else None
        )
        reason = _candidate_admission_reason(
            proof,
            tex_result=tex_result,
            owner_tex_index=owner_tex_index,
            owner_final_index=owner_final_index,
            statement_admission_by_index=admission_by_index,
        )
        provisional.append(
            TexProofAdmissionDecision(
                proof_id=proof.proof_id,
                ownership=proof.ownership,
                owner_tex_index=owner_tex_index,
                owner_final_index=owner_final_index,
                status="usable" if reason == "usable" else "ignored",
                reason=reason,
            )
        )

    usable_owner_counts = Counter(
        row.owner_final_index for row in provisional if row.status == "usable"
    )
    return tuple(
        row
        if row.status == "ignored" or usable_owner_counts[row.owner_final_index] == 1
        else TexProofAdmissionDecision(
            proof_id=row.proof_id,
            ownership=row.ownership,
            owner_tex_index=row.owner_tex_index,
            owner_final_index=row.owner_final_index,
            status="ignored",
            reason="owner_conflict",
        )
        for row in provisional
    )


def publish_canonical_proofs(
    statements: list[ReconciledStatementPayload],
    *,
    markdown_text: str,
    tex_result: TexExtractionResult | None,
    proof_admissions: tuple[TexProofAdmissionDecision, ...],
    statement_anchors: tuple[SourceOrderAnchor, ...],
    statement_spans: Mapping[int, TextSpan],
    policy: ReconciliationPolicy,
    location_index: OcrLocationIndex,
    page_markdown_spans: Sequence[OcrPageMarkdownSpan],
    page_hint_outcome_counts: Counter[str] | None,
) -> tuple[
    tuple[CanonicalProofDecision, ...],
    tuple[SourceOrderSearchDecision, ...],
    list[ReconciledStatementPayload],
]:
    """Publish admitted TeX proof text or the deterministic LLM fallback."""

    proof_by_id = (
        {proof.proof_id: proof for proof in tex_result.proof_candidates}
        if tex_result is not None
        else {}
    )
    usable_by_owner = {
        row.owner_final_index: row
        for row in proof_admissions
        if row.status == "usable" and row.owner_final_index is not None
    }

    def has_llm_proof(statement: ReconciledStatementPayload) -> bool:
        proof = statement.get("proof")
        return isinstance(proof, str) and bool(proof.strip())

    canonical = [
        CanonicalProofDecision(
            final_index=final_index,
            origin="retained_llm" if has_llm_proof(statement) else "none",
            tex_proof_id=None,
            llm_proof_present=has_llm_proof(statement),
        )
        for final_index, statement in enumerate(statements)
    ]
    searches: list[SourceOrderSearchDecision] = []
    anchors = list(statement_anchors)
    ordered_admissions = sorted(
        usable_by_owner.values(),
        key=lambda row: (
            proof_by_id[row.proof_id].document_position,
            row.proof_id,
        ),
    )
    for admission in ordered_admissions:
        final_index = admission.owner_final_index
        assert final_index is not None
        statement = statements[final_index]
        llm_proof = statement.get("proof")
        llm_proof_present = isinstance(llm_proof, str) and bool(llm_proof.strip())
        if tex_result is None:
            raise ValueError("usable proof admission requires its TeX extraction")
        proof = proof_by_id[admission.proof_id]
        projection = tex_result.proof_display_projections[proof.proof_id]
        assert projection.markdown is not None and proof.document_position is not None
        bound = plan_source_order_search_bound(
            subject_kind="proof",
            subject_id=proof.proof_id,
            document_position=proof.document_position,
            anchors=tuple(anchors),
            markdown_length=len(markdown_text),
        )

        def outside_statement_spans(decision: OcrLocationDecision) -> bool:
            accepted_decision = decision.accepted
            if accepted_decision is None:
                return False
            candidate = accepted_decision.candidate
            candidate_span = TextSpan(candidate.start, candidate.end)
            return not any(
                spans_intersect(candidate_span, statement_span)
                for statement_span in statement_spans.values()
            )

        location = locate_with_page_hints(
            markdown_text,
            projection.markdown,
            kind="proof",
            compiled_page_indices=proof.compiled_page_indices,
            page_markdown_spans=page_markdown_spans,
            policy=policy,
            location_index=location_index,
            search_bound=bound,
            accept_decision=outside_statement_spans,
            excluded_spans=tuple(statement_spans.values()),
            outcome_counts=page_hint_outcome_counts,
        )
        accepted = location.accepted
        failure_reason = location.reason
        proof_span: TextSpan | None = None
        if accepted is not None:
            candidate_span = TextSpan(accepted.candidate.start, accepted.candidate.end)
            if any(
                spans_intersect(candidate_span, statement_span)
                for statement_span in statement_spans.values()
            ):
                accepted = None
                failure_reason = "statement_overlap"
            else:
                proof_span = candidate_span
        searches.append(
            SourceOrderSearchDecision(
                bound=bound,
                accepted=accepted is not None,
                failure_reason=None if accepted is not None else failure_reason,
            )
        )
        if accepted is not None and proof_span is not None:
            statement["proof"] = markdown_text[proof_span.start : proof_span.end]
            canonical[final_index] = CanonicalProofDecision(
                final_index=final_index,
                origin="ocr_from_tex",
                tex_proof_id=proof.proof_id,
                llm_proof_present=llm_proof_present,
                location_method=accepted.candidate.method,
                markdown_start_offset=proof_span.start,
                markdown_end_offset=proof_span.end,
            )
            anchors.append(
                SourceOrderAnchor(
                    occurrence_id=proof.proof_id,
                    document_position=proof.document_position,
                    markdown_start=proof_span.start,
                    markdown_end=proof_span.end,
                )
            )
            continue
        statement["proof"] = projection.markdown
        canonical[final_index] = CanonicalProofDecision(
            final_index=final_index,
            origin="projected_tex",
            tex_proof_id=proof.proof_id,
            llm_proof_present=llm_proof_present,
        )
    return tuple(canonical), tuple(searches), statements


__all__ = ["admit_tex_proofs", "publish_canonical_proofs"]
