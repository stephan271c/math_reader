"""One deterministic TeX-admission and Markdown-fragment reconciliation."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import replace
from typing import Any, cast

from doc_processing.extraction.parts import FlattenedStatement
from doc_processing.extraction.statement_location import (
    CanonicalStatementLocation,
    SpanLocationEvidence,
    StatementRowLocationResult,
)
from doc_processing.latex_utils.references.normalization import (
    normalize_label_canonical,
)
from doc_processing.layout.artifacts.bbox_index import OcrPageMarkdownSpan
from doc_processing.matching.content import PreparedStatementContent, score_content
from doc_processing.references.identity import StructuredTargetIdentity
from doc_processing.statement_span_validation import classify_statement_span_offsets
from doc_processing.text_spans import TextSpan, trim_text_span
from doc_processing.tex_source.contracts import (
    TexDocumentPosition,
    TexExtractionResult,
    TexStatement,
    canonical_display_number,
)

from ._state import _AdmittedTexRow, _FinalRow, _LlmRow, _location_span
from .contracts import (
    PageHintSearchCounts,
    ReconciledStatementPayload,
    ReconciliationPolicy,
    ReconciliationResult,
    StatementFragmentDecision,
    StatementFragmentKind,
    StatementPairRelationship,
    TexAuthorNumberDecision,
    TexRenderAdmissionDecision,
    TexRenderAdmissionReason,
)
from .intervals import partition_overlapping_locations
from .location import OcrLocationIndex, build_ocr_location_index, locate_ocr_content
from .page_search import locate_with_page_hints
from .proof_reconciliation import admit_tex_proofs, publish_canonical_proofs
from .source_order import (
    PairedLlmLocationHint,
    SourceOrderAnchor,
    SourceOrderSearchDecision,
    plan_source_order_search_bound,
)
from .statement_identity import llm_identity, tex_identity
from .statement_linker import StatementPairRun, pair_statements


def _author_number(
    statement: TexStatement,
) -> TexAuthorNumberDecision:
    display_number = canonical_display_number(statement.display_number)
    if display_number is not None:
        return TexAuthorNumberDecision(
            "known",
            display_number,
            "source_display_number",
        )
    if statement.source_numbering == "unnumbered":
        return TexAuthorNumberDecision("unnumbered", None, "source_declaration")
    return TexAuthorNumberDecision("unknown", None, "missing_display_number")


def _environment_is_exact(statement: TexStatement) -> bool:
    environment = statement.environment_span
    body = statement.span
    return bool(
        environment is not None
        and environment.source_file == body.source_file
        and environment.char_start <= body.char_start
        and body.char_end <= environment.char_end
        and environment.line_start <= body.line_start
        and body.line_end <= environment.line_end
    )


def _visible_references_are_fresh(
    tex_result: TexExtractionResult,
    statement: TexStatement,
) -> bool:
    mentions = tuple(
        mention
        for mention in tex_result.reference_mentions
        if mention.owner_kind == "statement" and mention.owner_id == statement.tex_id
    )
    for mention in mentions:
        if mention.resolution_status != "linked" or not mention.target_ids:
            return False
    return True


def _admission_reason(
    tex_result: TexExtractionResult,
    statement: TexStatement,
) -> TexRenderAdmissionReason:
    if tex_result.status not in {"available", "partial"}:
        return "unavailable_extraction"
    if statement.document_position is None:
        return "unexecuted_occurrence"
    if not _environment_is_exact(statement):
        return "ambiguous_environment"
    if statement.type_mapping not in {"exact", "alias", "neutral"}:
        return "unsupported_type_mapping"
    if (
        statement.type_declaration_origin != "explicit"
        or statement.type_declaration_span is None
        or statement.type_declaration_position is None
        or statement.type_declaration_position >= statement.document_position
    ):
        return "unsupported_type_mapping"
    if not _visible_references_are_fresh(tex_result, statement):
        return "projection_not_exact"
    projection = tex_result.statement_display_projections.get(statement.tex_id)
    if projection is None:
        return "projection_missing"
    if (
        projection.status != "rendered"
        or projection.markdown is None
        or not projection.markdown.strip()
        or projection.diagnostics
    ):
        return "projection_not_exact"
    return "usable"


def _admit_tex(
    tex_result: TexExtractionResult | None,
) -> tuple[tuple[TexRenderAdmissionDecision, ...], list[_AdmittedTexRow]]:
    if tex_result is None:
        return (), []
    decisions: list[TexRenderAdmissionDecision] = []
    admitted: list[_AdmittedTexRow] = []
    for tex_index, statement in enumerate(tex_result.statements):
        reason = _admission_reason(tex_result, statement)
        number = _author_number(statement)
        decision = TexRenderAdmissionDecision(
            tex_index=tex_index,
            tex_id=statement.tex_id,
            status="usable" if reason == "usable" else "ignored",
            reason=reason,
            author_number=number,
        )
        decisions.append(decision)
        if decision.status == "ignored":
            continue
        projection = tex_result.statement_display_projections[statement.tex_id]
        assert projection.markdown is not None
        admitted.append(
            _AdmittedTexRow(
                tex_index=tex_index,
                statement=statement,
                display_text=projection.markdown,
                normalized=PreparedStatementContent.from_text(projection.markdown),
                admission=decision,
                location=None,
            )
        )
    return tuple(decisions), admitted


def _canonical_llm_location(
    markdown_text: str,
    statement_text: str,
    proposed: TextSpan | None,
) -> CanonicalStatementLocation | None:
    if proposed is None:
        return None
    validation = classify_statement_span_offsets(
        document_markdown=markdown_text,
        statement_text=statement_text,
        start=proposed.start,
        end=proposed.end,
    )
    return CanonicalStatementLocation.admit(
        SpanLocationEvidence(
            source_span=None,
            document_span=(proposed.start, proposed.end),
            location_method="exact_raw",
            start_evidence="raw_exact",
            end_evidence="raw_exact",
        ),
        validation,
    )


def _admit_raw_llm_locations(
    statements: Sequence[FlattenedStatement],
    *,
    markdown_text: str,
    llm_spans: Mapping[int, tuple[int, int] | None],
) -> tuple[dict[int, CanonicalStatementLocation | None], list[str]]:
    expected = set(range(len(statements)))
    if set(llm_spans) - expected:
        raise ValueError(
            f"LLM spans name unknown indices: {sorted(set(llm_spans) - expected)}"
        )
    locations: dict[int, CanonicalStatementLocation | None] = {}
    diagnostics: list[str] = []
    for position, statement in enumerate(statements):
        if statement.index != position:
            raise ValueError("LLM statement indices must be contiguous and zero-based")
        raw_span = llm_spans.get(position)
        span = None
        if raw_span is not None:
            if not isinstance(raw_span, tuple) or len(raw_span) != 2:
                raise ValueError(f"invalid LLM statement span at index {position}")
            span = TextSpan.try_from_offsets(
                raw_span[0], raw_span[1], text_length=len(markdown_text)
            )
            if span is None:
                raise ValueError(f"invalid LLM statement span at index {position}")
        location = _canonical_llm_location(markdown_text, statement.statement, span)
        if span is not None and location is None:
            diagnostics.append(f"LLM statement {position} span failed body validation")
        locations[position] = location
    return locations, diagnostics


def _located_fragment(
    markdown_text: str,
    source_text: str,
    *,
    policy: ReconciliationPolicy,
    location_index: OcrLocationIndex,
    start: int = 0,
    end: int | None = None,
) -> CanonicalStatementLocation | None:
    decision = locate_ocr_content(
        markdown_text,
        source_text,
        start=start,
        end=end,
        kind="statement",
        canonical_type=None,
        display_number=None,
        policy=policy,
        location_index=location_index,
    )
    accepted = decision.accepted
    if accepted is None:
        return None
    candidate = accepted.candidate
    return CanonicalStatementLocation.from_exact_document_span(
        markdown_text,
        TextSpan(candidate.start, candidate.end),
    )


def _prepare_rows(
    statements: Sequence[FlattenedStatement],
    *,
    markdown_text: str,
    llm_locations: Mapping[
        int, CanonicalStatementLocation | SpanLocationEvidence | None
    ],
    admitted_tex: list[_AdmittedTexRow],
    policy: ReconciliationPolicy,
    locate_missing_llm: bool,
    location_index: OcrLocationIndex,
    suppressed_llm_indices: frozenset[int],
) -> tuple[list[_LlmRow], list[_AdmittedTexRow]]:
    llm_rows: list[_LlmRow] = []
    for index, statement in enumerate(statements):
        if not statement.statement.strip():
            raise ValueError(f"invalid LLM statement text at position {index}")
        if index in suppressed_llm_indices:
            continue
        location = llm_locations.get(index)
        if location is None and locate_missing_llm:
            location = _located_fragment(
                markdown_text,
                statement.statement,
                policy=policy,
                location_index=location_index,
            )
        llm_rows.append(
            _LlmRow(
                index=index,
                payload=statement,
                normalized=PreparedStatementContent.from_text(statement.statement),
                location=location,
            )
        )
    return llm_rows, admitted_tex


def _paired_location_hints(
    tex_rows: Sequence[_AdmittedTexRow],
    llm_rows: Sequence[_LlmRow],
    pairing: StatementPairRun,
) -> dict[str, PairedLlmLocationHint]:
    tex_by_index = {row.tex_index: row for row in tex_rows}
    llm_by_index = {row.index: row for row in llm_rows}
    hints: dict[str, PairedLlmLocationHint] = {}
    for decision in pairing.decisions:
        if decision.outcome != "paired" or decision.llm_index is None:
            continue
        if decision.relationship == "none":
            raise ValueError("paired statement cannot have an empty relationship")
        tex = tex_by_index[decision.tex_index]
        llm = llm_by_index[decision.llm_index]
        if llm.location is None:
            continue
        llm_span = llm.span
        if llm_span is None:
            continue
        hints[tex.statement.tex_id] = PairedLlmLocationHint(
            subject_id=tex.statement.tex_id,
            markdown_start=llm_span.start,
            markdown_end=llm_span.end,
            relationship=decision.relationship,
        )
    return hints


def _locate_admitted_tex(
    tex_rows: Sequence[_AdmittedTexRow],
    *,
    markdown_text: str,
    hints: Mapping[str, PairedLlmLocationHint],
    policy: ReconciliationPolicy,
    location_index: OcrLocationIndex,
    page_markdown_spans: Sequence[OcrPageMarkdownSpan],
    page_hint_outcome_counts: Counter[str] | None,
) -> tuple[list[_AdmittedTexRow], tuple[SourceOrderSearchDecision, ...]]:
    def document_position(row: _AdmittedTexRow) -> TexDocumentPosition:
        position = row.statement.document_position
        if position is None:
            raise ValueError("admitted TeX row requires an executed document position")
        return position

    rows_by_id = {row.statement.tex_id: row for row in tex_rows}
    bootstrap_anchor_ids: set[str] = set()
    bootstrap_spans: dict[str, TextSpan] = {}
    anchors_by_id: dict[str, SourceOrderAnchor] = {}
    # Admit strict TeX spans independently against paired LLM evidence first.
    # Only those locator successes may seed the source-order searches below.
    for row in tex_rows:
        hint = hints.get(row.statement.tex_id)
        position = row.statement.document_position
        if hint is None or position is None:
            continue
        bootstrap_bound = plan_source_order_search_bound(
            subject_kind="statement",
            subject_id=row.statement.tex_id,
            document_position=position,
            anchors=(),
            markdown_length=len(markdown_text),
        )
        bootstrap = locate_with_page_hints(
            markdown_text,
            row.display_text,
            kind="statement",
            compiled_page_indices=row.statement.compiled_page_indices,
            page_markdown_spans=page_markdown_spans,
            policy=policy,
            location_index=location_index,
            search_bound=bootstrap_bound,
            location_hint=hint,
            outcome_counts=page_hint_outcome_counts,
        )
        if bootstrap.accepted is None:
            continue
        candidate = bootstrap.accepted.candidate
        location = CanonicalStatementLocation.from_exact_document_span(
            markdown_text,
            TextSpan(candidate.start, candidate.end),
        )
        rows_by_id[row.statement.tex_id] = replace(row, location=location)
        bootstrap_anchor_ids.add(row.statement.tex_id)
        bootstrap_spans[row.statement.tex_id] = location.span
        anchors_by_id[row.statement.tex_id] = SourceOrderAnchor(
            occurrence_id=row.statement.tex_id,
            document_position=position,
            markdown_start=location.span.start,
            markdown_end=location.span.end,
        )

    decisions_by_id: dict[str, SourceOrderSearchDecision] = {}
    for row in sorted(tex_rows, key=document_position):
        row = rows_by_id[row.statement.tex_id]
        position = row.statement.document_position
        assert position is not None
        bound = plan_source_order_search_bound(
            subject_kind="statement",
            subject_id=row.statement.tex_id,
            document_position=position,
            anchors=tuple(anchors_by_id.values()),
            markdown_length=len(markdown_text),
        )
        location_decision = locate_with_page_hints(
            markdown_text,
            row.display_text,
            kind="statement",
            compiled_page_indices=row.statement.compiled_page_indices,
            page_markdown_spans=page_markdown_spans,
            policy=policy,
            location_index=location_index,
            search_bound=bound,
            location_hint=hints.get(row.statement.tex_id),
            outcome_counts=page_hint_outcome_counts,
        )
        accepted = location_decision.accepted
        failure_reason = None if accepted is not None else location_decision.reason
        location = (
            CanonicalStatementLocation.from_exact_document_span(
                markdown_text,
                TextSpan(accepted.candidate.start, accepted.candidate.end),
            )
            if accepted is not None
            else None
        )
        bootstrap_span = bootstrap_spans.get(row.statement.tex_id)
        location_span = _location_span(location)
        if location_span is not None and (
            bootstrap_span is not None and location_span != bootstrap_span
        ):
            accepted = None
            location = None
            location_span = None
            failure_reason = "bootstrap_anchor_changed"
        rows_by_id[row.statement.tex_id] = replace(row, location=location)
        if location_span is not None:
            anchors_by_id[row.statement.tex_id] = SourceOrderAnchor(
                occurrence_id=row.statement.tex_id,
                document_position=position,
                markdown_start=location_span.start,
                markdown_end=location_span.end,
            )
        else:
            anchors_by_id.pop(row.statement.tex_id, None)
        decisions_by_id[row.statement.tex_id] = SourceOrderSearchDecision(
            bound=bound,
            accepted=accepted is not None,
            failure_reason=failure_reason,
        )
    duplicate_claims: defaultdict[tuple[int, int], list[str]] = defaultdict(list)
    located = list(rows_by_id.values())
    for row in located:
        row_span = row.span
        if row_span is not None:
            duplicate_claims[(row_span.start, row_span.end)].append(
                row.statement.tex_id
            )
    for row in located:
        if row.location is not None:
            continue
        for span, identities in tuple(duplicate_claims.items()):
            candidate = PreparedStatementContent.from_text(
                markdown_text[span[0] : span[1]]
            )
            if policy.statement_location_gate.accepts(
                score_content(row.normalized, candidate)
            ):
                identities.append(row.statement.tex_id)
    ambiguous_ids = {
        identity
        for identities in duplicate_claims.values()
        if len(identities) > 1
        for identity in identities
    }
    invalid_ids = {
        row.statement.tex_id
        for row in located
        if row.location is None and row.statement.tex_id in bootstrap_anchor_ids
    } | ambiguous_ids
    while True:
        dependent_ids = {
            identity
            for identity, decision in decisions_by_id.items()
            if decision.accepted
            and (
                decision.bound.preceding_anchor_id in invalid_ids
                or decision.bound.following_anchor_id in invalid_ids
            )
        }
        if dependent_ids <= invalid_ids:
            break
        invalid_ids.update(dependent_ids)
    if invalid_ids:
        located = [
            replace(row, location=None) if row.statement.tex_id in invalid_ids else row
            for row in located
        ]
        for identity in invalid_ids:
            decision = decisions_by_id[identity]
            decisions_by_id[identity] = SourceOrderSearchDecision(
                bound=decision.bound,
                accepted=False,
                failure_reason=(
                    "ambiguous_duplicate_claim"
                    if identity in ambiguous_ids
                    else decision.failure_reason or "invalidated_anchor_dependency"
                ),
            )
    by_index = {row.tex_index: row for row in located}
    return [by_index[row.tex_index] for row in tex_rows], tuple(
        decisions_by_id[row.statement.tex_id] for row in tex_rows
    )


def _classify_paired_geometry(
    pairing: StatementPairRun,
    tex_rows: Sequence[_AdmittedTexRow],
    llm_rows: Sequence[_LlmRow],
) -> StatementPairRun:
    tex_by_index = {row.tex_index: row for row in tex_rows}
    llm_by_index = {row.index: row for row in llm_rows}
    decisions = []
    for decision in pairing.decisions:
        if decision.outcome != "paired" or decision.llm_index is None:
            decisions.append(decision)
            continue
        tex_span = tex_by_index[decision.tex_index].span
        llm_span = llm_by_index[decision.llm_index].span
        relationship = decision.relationship
        if tex_span is not None and llm_span is not None:
            if tex_span.start <= llm_span.start and llm_span.end <= tex_span.end:
                relationship = "tex_contains_llm"
            elif llm_span.start <= tex_span.start and tex_span.end <= llm_span.end:
                relationship = "llm_contains_tex"
            elif tex_span.start < llm_span.end and llm_span.start < tex_span.end:
                relationship = "partial_overlap"
            else:
                relationship = "content_aligned"
        decisions.append(replace(decision, relationship=relationship))
    return StatementPairRun(tuple(decisions), pairing.observation)


def _paired_row(
    markdown_text: str,
    tex: _AdmittedTexRow,
    llm: _LlmRow,
    relationship: StatementPairRelationship,
) -> _FinalRow:
    del markdown_text
    if (
        relationship in {"tex_contains_llm", "llm_contains_tex"}
        and tex.location is not None
    ):
        location = tex.location
        kind: StatementFragmentKind = "paired_containment"
        reason = relationship
    elif relationship == "partial_overlap" and llm.location is not None:
        location = llm.location
        kind = "paired_overlap"
        reason = "retained_llm_location"
    else:
        location = llm.location or tex.location
        kind = "paired_content"
        reason = (
            "content_order_pair"
            if llm.location is None and tex.location is not None
            else "retained_llm_location"
        )
    return _FinalRow(
        kind=kind,
        identity=tex_identity(
            tex.statement,
            tex_index=tex.tex_index,
            author_number=tex.admission.author_number,
            llm_index=llm.index,
            llm_stable_id=llm.stable_id,
            llm_type=llm.payload.type,
            llm_author_label=llm.payload.author_label,
        ),
        statement_text=tex.display_text,
        origin="tex",
        location=location,
        llm=llm,
        tex=tex,
        reason=reason,
    )


def _standalone_tex(markdown_text: str, tex: _AdmittedTexRow) -> _FinalRow:
    location = tex.location
    location_span = tex.span
    return _FinalRow(
        kind="tex_standalone",
        identity=tex_identity(
            tex.statement,
            tex_index=tex.tex_index,
            author_number=tex.admission.author_number,
        ),
        statement_text=(
            markdown_text[location_span.start : location_span.end]
            if location_span is not None
            else tex.display_text
        ),
        origin="ocr" if location is not None else "tex",
        location=location,
        llm=None,
        tex=tex,
        reason="standalone_usable_tex",
    )


def _subtract_reservations(
    markdown_text: str,
    span: TextSpan,
    reservations: Sequence[TextSpan],
) -> TextSpan | None:
    pieces: list[TextSpan] = []
    cursor = span.start
    for reserved in sorted(reservations, key=lambda item: (item.start, item.end)):
        if reserved.end <= cursor or reserved.start >= span.end:
            continue
        if cursor < reserved.start:
            pieces.append(TextSpan(cursor, min(reserved.start, span.end)))
        cursor = max(cursor, reserved.end)
        if cursor >= span.end:
            break
    if cursor < span.end:
        pieces.append(TextSpan(cursor, span.end))
    meaningful: list[tuple[int, int, int, TextSpan]] = []
    for piece in pieces:
        trimmed = trim_text_span(markdown_text, piece.start, piece.end)
        if trimmed is None:
            continue
        trimmed_span, text = trimmed
        token_count = len(PreparedStatementContent.from_text(text).tokens)
        if token_count:
            meaningful.append(
                (token_count, len(text), -trimmed_span.start, trimmed_span)
            )
    if not meaningful:
        return None
    return max(meaningful)[3]


def _llm_row(
    markdown_text: str,
    llm: _LlmRow,
    reservations: Sequence[TextSpan],
) -> _FinalRow | None:
    location = llm.location
    location_span = llm.span
    retained = (
        _subtract_reservations(markdown_text, location_span, reservations)
        if location_span is not None
        else None
    )
    if location is not None and retained is None:
        return None
    truncated = location_span is not None and retained != location_span
    final_location = (
        location
        if retained == location_span
        else CanonicalStatementLocation.from_exact_document_span(
            markdown_text,
            retained,
        )
        if retained is not None
        else location
    )
    text = (
        markdown_text[retained.start : retained.end]
        if truncated and retained is not None
        else llm.payload.statement
    )
    return _FinalRow(
        kind="llm_truncated" if truncated else "llm",
        identity=llm_identity(
            llm_index=llm.index,
            llm_stable_id=llm.stable_id,
            llm_type=llm.payload.type,
            llm_author_label=llm.payload.author_label,
        ),
        statement_text=text,
        origin="ocr" if truncated else "llm",
        location=final_location,
        llm=llm,
        tex=None,
        reason=("largest_token_remainder" if truncated else "ordinary_llm"),
    )


def _order_rows(rows: list[_FinalRow]) -> list[_FinalRow]:
    edges: dict[int, set[int]] = {index: set() for index in range(len(rows))}
    indegree = [0] * len(rows)
    for attribute in ("llm", "tex"):
        ordered = sorted(
            (
                (
                    getattr(row, attribute).index
                    if attribute == "llm"
                    else getattr(row, attribute).statement.document_position,
                    index,
                )
                for index, row in enumerate(rows)
                if getattr(row, attribute) is not None
            ),
            key=lambda item: item[0],
        )
        for (_, left), (_, right) in zip(ordered, ordered[1:], strict=False):
            if right not in edges[left]:
                edges[left].add(right)
                indegree[right] += 1

    def key(index: int) -> tuple[int, int, int, int]:
        row = rows[index]
        return (
            row.span.start if row.span is not None else 2**63 - 1,
            row.llm.index if row.llm is not None else 2**31 - 1,
            row.tex.tex_index if row.tex is not None else 2**31 - 1,
            index,
        )

    ready = sorted(
        (index for index, degree in enumerate(indegree) if degree == 0), key=key
    )
    ordered_rows: list[_FinalRow] = []
    while ready:
        current = ready.pop(0)
        ordered_rows.append(rows[current])
        for target in sorted(edges[current], key=key):
            indegree[target] -= 1
            if indegree[target] == 0:
                ready.append(target)
                ready.sort(key=key)
    if len(ordered_rows) != len(rows):
        raise ValueError("TeX and LLM document order produced a pairing cycle")
    return ordered_rows


def _assemble_rows(
    markdown_text: str,
    tex_rows: list[_AdmittedTexRow],
    llm_rows: list[_LlmRow],
    pairing: StatementPairRun,
) -> list[_FinalRow]:
    tex_by_index = {row.tex_index: row for row in tex_rows}
    llm_by_index = {row.index: row for row in llm_rows}
    paired_llm: set[int] = set()
    rows: list[_FinalRow] = []
    for decision in pairing.decisions:
        tex = tex_by_index[decision.tex_index]
        if decision.outcome == "paired":
            assert decision.llm_index is not None
            llm = llm_by_index[decision.llm_index]
            paired_llm.add(llm.index)
            rows.append(_paired_row(markdown_text, tex, llm, decision.relationship))
        else:
            rows.append(_standalone_tex(markdown_text, tex))
    reservations = [row.span for row in tex_rows if row.span is not None]
    for llm in llm_rows:
        if llm.index in paired_llm:
            continue
        final = _llm_row(markdown_text, llm, reservations)
        if final is not None:
            rows.append(final)
    return _order_rows(rows)


def _payload(row: _FinalRow, final_index: int) -> ReconciledStatementPayload:
    if row.llm is not None:
        payload = deepcopy(row.llm.payload.to_payload())
        if row.kind == "llm_truncated":
            payload["proof"] = None
            payload["equations"] = []
            payload["references"] = []
    else:
        assert row.tex is not None
        payload = {
            "type": row.identity.canonical_type.title(),
            "author_label": row.identity.canonical_author_label,
            "system_number": str(final_index + 1),
            "inferred": False,
            "statement": row.statement_text,
            "proof": None,
            "equations": [],
            "references": [],
            "index": final_index,
            "part_file": f"tex:{row.tex.statement.span.source_file}",
            "part_statement_index": row.tex.tex_index,
        }
    payload["type"] = row.identity.canonical_type.title()
    payload["author_label"] = row.identity.canonical_author_label
    payload["statement"] = row.statement_text
    payload["index"] = final_index
    payload["system_number"] = str(final_index + 1)
    return cast(ReconciledStatementPayload, payload)


def _remap_structured_reference_targets(
    statements: Sequence[ReconciledStatementPayload],
    llm_rows: Sequence[_LlmRow],
    llm_to_final: Mapping[int, int],
) -> None:
    source_positions: dict[tuple[str, str], list[int]] = defaultdict(list)
    for row in llm_rows:
        number = normalize_label_canonical(row.payload.system_number)
        if number is not None:
            source_positions[(row.payload.part_file, number)].append(row.index)
    for row in llm_rows:
        final_source = llm_to_final.get(row.index)
        if final_source is None:
            continue
        for reference in statements[final_source]["references"]:
            payload = cast(dict[str, Any], reference)
            if isinstance(payload.get("citation"), str) and payload["citation"].strip():
                payload.pop("target_identity", None)
                continue
            raw_target = payload.get("target")
            target = normalize_label_canonical(raw_target)
            if target is None or not isinstance(raw_target, str):
                payload.pop("target_identity", None)
                continue
            candidates = tuple(
                sorted(
                    llm_to_final[position]
                    for position in source_positions.get(
                        (row.payload.part_file, target), ()
                    )
                    if position in llm_to_final
                )
            )
            identity = StructuredTargetIdentity(
                source_part=row.payload.part_file,
                source_statement_index=row.payload.part_statement_index,
                source_system_number=raw_target.strip(),
                status="resolved"
                if len(candidates) == 1
                else "ambiguous"
                if candidates
                else "not_found",
                statement_index=candidates[0] if len(candidates) == 1 else None,
                candidate_statement_indices=candidates if len(candidates) > 1 else (),
            )
            payload["target_identity"] = identity.to_dict()


def _reconcile_statements(
    statements: Sequence[FlattenedStatement],
    *,
    markdown_text: str,
    tex_result: TexExtractionResult | None,
    llm_locations: Mapping[
        int, CanonicalStatementLocation | SpanLocationEvidence | None
    ],
    policy: ReconciliationPolicy | None,
    collect_matcher_diagnostics: bool,
    locate_missing_llm: bool,
    page_markdown_spans: Sequence[OcrPageMarkdownSpan],
    suppressed_llm_indices: frozenset[int] = frozenset(),
) -> ReconciliationResult:
    selected_policy = policy or ReconciliationPolicy()
    admission_decisions, admitted_tex = _admit_tex(tex_result)
    location_index = build_ocr_location_index(markdown_text)
    llm_rows, tex_rows = _prepare_rows(
        statements,
        markdown_text=markdown_text,
        llm_locations=llm_locations,
        admitted_tex=admitted_tex,
        policy=selected_policy,
        locate_missing_llm=locate_missing_llm,
        location_index=location_index,
        suppressed_llm_indices=suppressed_llm_indices,
    )
    pairing = pair_statements(
        tex_rows,
        llm_rows,
        collect_diagnostics=collect_matcher_diagnostics,
    )
    pair_hints = _paired_location_hints(tex_rows, llm_rows, pairing)
    page_hint_outcomes: Counter[str] | None = (
        Counter() if collect_matcher_diagnostics else None
    )
    tex_rows, statement_searches = _locate_admitted_tex(
        tex_rows,
        markdown_text=markdown_text,
        hints=pair_hints,
        policy=selected_policy,
        location_index=location_index,
        page_markdown_spans=page_markdown_spans,
        page_hint_outcome_counts=page_hint_outcomes,
    )
    pairing = _classify_paired_geometry(pairing, tex_rows, llm_rows)
    final_rows = _assemble_rows(markdown_text, tex_rows, llm_rows, pairing)
    payloads = [_payload(row, index) for index, row in enumerate(final_rows)]
    mapping = tuple(
        sorted(
            (row.tex.tex_index, final_index)
            for final_index, row in enumerate(final_rows)
            if row.tex is not None
        )
    )
    proof_admissions = admit_tex_proofs(
        tex_result=tex_result,
        statement_admissions=admission_decisions,
        tex_to_final_index=dict(mapping),
    )
    locations = {
        index: row.location
        for index, row in enumerate(final_rows)
        if row.location is not None
    }
    geometry = partition_overlapping_locations(markdown_text, locations)
    locations = geometry.locations
    anchor_by_id: dict[str, SourceOrderAnchor] = {}
    for row in tex_rows:
        row_span = row.span
        if row_span is None or row.statement.document_position is None:
            continue
        anchor_by_id[row.statement.tex_id] = SourceOrderAnchor(
            occurrence_id=row.statement.tex_id,
            document_position=row.statement.document_position,
            markdown_start=row_span.start,
            markdown_end=row_span.end,
        )
    canonical_proofs, proof_searches, payloads = publish_canonical_proofs(
        payloads,
        markdown_text=markdown_text,
        tex_result=tex_result,
        proof_admissions=proof_admissions,
        statement_anchors=tuple(anchor_by_id.values()),
        statement_spans={
            index: span
            for index, location in locations.items()
            if (span := _location_span(location)) is not None
        },
        policy=selected_policy,
        location_index=location_index,
        page_markdown_spans=page_markdown_spans,
        page_hint_outcome_counts=page_hint_outcomes,
    )
    llm_to_final = {
        row.llm.index: index
        for index, row in enumerate(final_rows)
        if row.llm is not None
    }
    _remap_structured_reference_targets(payloads, llm_rows, llm_to_final)
    fragments = tuple(
        StatementFragmentDecision(
            final_index=index,
            kind=row.kind,
            tex_index=row.tex.tex_index if row.tex is not None else None,
            llm_index=row.llm.index if row.llm is not None else None,
            markdown_start_offset=(
                span.start
                if index in locations
                and (span := _location_span(locations[index])) is not None
                else None
            ),
            markdown_end_offset=(
                span.end
                if index in locations
                and (span := _location_span(locations[index])) is not None
                else None
            ),
            reason=row.reason,
        )
        for index, row in enumerate(final_rows)
    )
    diagnostics = (
        (f"Partitioned {geometry.partition_count} residual statement overlaps.",)
        if geometry.partition_count
        else ()
    ) + (
        (
            "Abstained from residual statement geometry for "
            f"{geometry.abstained_count} statements.",
        )
        if geometry.abstained_count
        else ()
    )
    page_hint_counts = page_hint_outcomes or Counter()
    return ReconciliationResult(
        statements=tuple(payloads),
        statement_text_origins=tuple(row.origin for row in final_rows),
        render_admission_decisions=admission_decisions,
        pair_decisions=pairing.decisions,
        fragment_decisions=fragments,
        proof_admission_decisions=proof_admissions,
        canonical_proof_decisions=canonical_proofs,
        source_order_search_decisions=(*statement_searches, *proof_searches),
        statement_identity_decisions=tuple(row.identity for row in final_rows),
        tex_to_final_index=mapping,
        page_hint_search_counts=PageHintSearchCounts(
            hinted_searches=page_hint_counts["hinted_searches"],
            page_window_matches=page_hint_counts["page_window_matches"],
            widened_window_matches=page_hint_counts["widened_window_matches"],
            monotonic_fallbacks=page_hint_counts["monotonic_fallbacks"],
            bound_conflicts=page_hint_counts["bound_conflicts"],
        ),
        statement_locations=tuple(sorted(locations.items())),
        statement_alignment_observation=pairing.observation,
        residual_geometry_abstention_count=geometry.abstained_count,
        diagnostics=diagnostics,
    )


def reconcile_statements(
    statements: Sequence[FlattenedStatement],
    *,
    markdown_text: str,
    tex_result: TexExtractionResult | None = None,
    llm_spans: Mapping[int, tuple[int, int] | None] | None = None,
    policy: ReconciliationPolicy | None = None,
    collect_matcher_diagnostics: bool = False,
    page_markdown_spans: Sequence[OcrPageMarkdownSpan] = (),
) -> ReconciliationResult:
    """Reconcile raw LLM rows against a complete OCR Markdown document.

    ``llm_spans`` contains optional, untrusted document offsets keyed by
    contiguous zero-based statement index. Spans are admitted here; missing or
    rejected spans may be searched across ``markdown_text``. Call
    :func:`reconcile_admitted_statements` when location authority and suppression
    decisions have already been established by extraction.
    """

    locations, diagnostics = _admit_raw_llm_locations(
        statements,
        markdown_text=markdown_text,
        llm_spans=llm_spans or {},
    )
    result = _reconcile_statements(
        statements,
        markdown_text=markdown_text,
        tex_result=tex_result,
        llm_locations=locations,
        policy=policy,
        collect_matcher_diagnostics=collect_matcher_diagnostics,
        locate_missing_llm=True,
        page_markdown_spans=page_markdown_spans,
    )
    if not diagnostics:
        return result
    return ReconciliationResult(
        statements=result.statements,
        statement_text_origins=result.statement_text_origins,
        render_admission_decisions=result.render_admission_decisions,
        pair_decisions=result.pair_decisions,
        fragment_decisions=result.fragment_decisions,
        proof_admission_decisions=result.proof_admission_decisions,
        canonical_proof_decisions=result.canonical_proof_decisions,
        source_order_search_decisions=result.source_order_search_decisions,
        statement_identity_decisions=result.statement_identity_decisions,
        tex_to_final_index=result.tex_to_final_index,
        page_hint_search_counts=result.page_hint_search_counts,
        statement_locations=result.statement_locations,
        statement_alignment_observation=result.statement_alignment_observation,
        residual_geometry_abstention_count=(result.residual_geometry_abstention_count),
        diagnostics=(*diagnostics, *result.diagnostics),
    )


def reconcile_admitted_statements(
    statements: Sequence[FlattenedStatement],
    *,
    markdown_text: str,
    tex_result: TexExtractionResult | None,
    llm_locations: Mapping[
        int, CanonicalStatementLocation | SpanLocationEvidence | None
    ],
    llm_location_results: Mapping[int, StatementRowLocationResult] | None = None,
    policy: ReconciliationPolicy | None = None,
    collect_matcher_diagnostics: bool = False,
    page_markdown_spans: Sequence[OcrPageMarkdownSpan] = (),
) -> ReconciliationResult:
    """Reconcile with extraction-owned LLM location and suppression authority.

    Statements and mappings must use the same contiguous zero-based indices.
    ``llm_locations`` contains canonical or selected best-effort locations
    already admitted against this exact ``markdown_text`` by the caller's
    location boundary. Offsets are document-relative; represent missing,
    rejected, or unlocated evidence by ``None`` or an omitted mapping entry.
    That absence is final for LLM search: this entry point never searches
    again for a missing LLM location, including outside its originating part.

    Pass the corresponding ``llm_location_results`` when extraction has row
    decisions; their suppression decisions survive reconciliation. Omitting
    them asserts that no rows require suppression. Existing TeX admission,
    pairing, fragment partitioning, and proof reconciliation still apply, so
    independently admitted TeX evidence may supply geometry or a final row.
    """

    suppressed_llm_indices = frozenset(
        index
        for index, result in (llm_location_results or {}).items()
        if result.suppresses_llm_only_row
    )
    return _reconcile_statements(
        statements,
        markdown_text=markdown_text,
        tex_result=tex_result,
        llm_locations=llm_locations,
        policy=policy,
        collect_matcher_diagnostics=collect_matcher_diagnostics,
        locate_missing_llm=False,
        page_markdown_spans=page_markdown_spans,
        suppressed_llm_indices=suppressed_llm_indices,
    )


__all__ = ["reconcile_admitted_statements", "reconcile_statements"]
