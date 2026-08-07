"""Content- and document-order-only pairing of admitted TeX and LLM rows."""

from __future__ import annotations

from dataclasses import dataclass

from doc_processing.matching.content import ContentGateThresholds
from doc_processing.matching.statement_alignment import (
    OrderedStatementRow,
    StatementAlignmentObservation,
    StatementAlignmentPolicy,
    align_statements,
)

from ._state import _AdmittedTexRow, _LlmRow
from .contracts import StatementPairDecision, StatementPairRelationship


STATEMENT_LINKER_VERSION = "tex-llm-content-order-v1"
FRAGMENT_PAIRING_POLICY = StatementAlignmentPolicy(
    policy_id="tex-llm-fragment-pairing-v1",
    admission_gates=(
        ContentGateThresholds(3, 0.15, 0.75, 0.30),
        ContentGateThresholds(6, 0.08, 0.85, 0.25),
        ContentGateThresholds(6, 0.85, 0.25, 0.25),
    ),
)


@dataclass(frozen=True, slots=True)
class StatementPairRun:
    decisions: tuple[StatementPairDecision, ...]
    observation: StatementAlignmentObservation | None


def _relationship(
    tex: _AdmittedTexRow,
    llm: _LlmRow,
    *,
    text_containment: str,
) -> StatementPairRelationship:
    tex_span = tex.span
    llm_span = llm.span
    if tex_span is not None and llm_span is not None:
        if tex_span.start <= llm_span.start and llm_span.end <= tex_span.end:
            return "tex_contains_llm"
        if llm_span.start <= tex_span.start and tex_span.end <= llm_span.end:
            return "llm_contains_tex"
        if tex_span.start < llm_span.end and llm_span.start < tex_span.end:
            return "partial_overlap"
    if text_containment == "source_contains_candidate":
        return "tex_contains_llm"
    if text_containment == "candidate_contains_source":
        return "llm_contains_tex"
    return "content_aligned"


def pair_statements(
    tex_rows: list[_AdmittedTexRow],
    llm_rows: list[_LlmRow],
    *,
    collect_diagnostics: bool,
) -> StatementPairRun:
    if not tex_rows:
        return StatementPairRun((), None)
    ordered_tex = sorted(
        tex_rows,
        key=lambda row: (
            row.statement.document_position is None,
            row.statement.document_position,
        ),
    )
    result = align_statements(
        [
            OrderedStatementRow(
                stable_id=row.statement.tex_id,
                sequence_index=sequence_index,
                content=row.normalized,
            )
            for sequence_index, row in enumerate(ordered_tex)
        ],
        [
            OrderedStatementRow(
                stable_id=row.stable_id,
                sequence_index=row.index,
                content=row.normalized,
            )
            for row in llm_rows
        ],
        order_contract="trusted",
        policy=FRAGMENT_PAIRING_POLICY,
        collect_diagnostics=collect_diagnostics,
    )
    llm_by_id = {row.stable_id: row for row in llm_rows}
    selected = {edge.source_id: edge for edge in result.selected_edges}
    no_link_reason = {
        row.stable_id: row.reason
        for row in result.unlinked_rows
        if row.side == "source"
    }
    decisions: list[StatementPairDecision] = []
    for tex in tex_rows:
        edge = selected.get(tex.statement.tex_id)
        if edge is None:
            decisions.append(
                StatementPairDecision(
                    tex_index=tex.tex_index,
                    tex_id=tex.statement.tex_id,
                    outcome="unpaired",
                    relationship="none",
                    reason=no_link_reason.get(
                        tex.statement.tex_id,
                        "no_admissible_pair",
                    ),
                )
            )
            continue
        llm = llm_by_id[edge.candidate_id]
        decisions.append(
            StatementPairDecision(
                tex_index=tex.tex_index,
                tex_id=tex.statement.tex_id,
                outcome="paired",
                relationship=_relationship(
                    tex,
                    llm,
                    text_containment=edge.evidence.containment_direction,
                ),
                llm_index=llm.index,
                llm_stable_id=llm.stable_id,
                scores=edge.evidence.scores,
                reason=edge.assignment_method,
            )
        )
    return StatementPairRun(
        tuple(decisions),
        result.observation,
    )


__all__ = [
    "FRAGMENT_PAIRING_POLICY",
    "STATEMENT_LINKER_VERSION",
    "StatementPairRun",
    "pair_statements",
]
