"""One deterministic TeX/LLM/OCR reconciliation operation."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import PurePosixPath
import re
from typing import Any

from doc_processing.extraction.contracts import FlattenedStatementPayload
from doc_processing.latex_utils.references.normalization import (
    normalize_label_canonical,
    normalize_type,
)
from doc_processing.statement_span_validation import classify_statement_span_offsets
from doc_processing.tex_source.contracts import (
    TexExtractionResult,
    TexProofCandidate,
    TexStatement,
)

from .contracts import (
    ProofDecision,
    ReconciliationPolicy,
    ReconciliationResult,
    ReconciliationScores,
    StatementDecision,
)
from .location import OcrLocationIndex, build_ocr_location_index, locate_ocr_content
from .scoring import NormalizedContent, passes_completeness_gate, score_content


@dataclass(slots=True)
class _LlmRow:
    position: int
    payload: FlattenedStatementPayload
    normalized: NormalizedContent
    canonical_type: str | None
    span: tuple[int, int] | None
    tex_index: int | None = None


@dataclass(slots=True)
class _TexRow:
    position: int
    statement: TexStatement
    normalized: NormalizedContent
    decision: StatementDecision
    recovery_span: tuple[int, int] | None = None
    insertion_slot: int | None = None


@dataclass(frozen=True, slots=True)
class _RecoveryEvidence:
    span: tuple[int, int]
    method: str
    scores: ReconciliationScores
    runner_up_score: float | None


def _strict_index(value: object, fallback: int) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else fallback


def _canonical_llm_span(
    markdown_text: str,
    statement_text: str,
    proposed: tuple[int, int] | None,
) -> tuple[int, int] | None:
    """Accept only complete spans; prefix-only locations are order hints, not facts."""

    if proposed is None:
        return None
    start, end = proposed
    if start < 0 or end <= start or end > len(markdown_text):
        return None
    validation = classify_statement_span_offsets(
        document_markdown=markdown_text,
        statement_text=statement_text,
        start=start,
        end=end,
    )
    return proposed if validation.accepted else None


def _validated_llm_rows(
    statements: Sequence[Mapping[str, Any]],
    *,
    markdown_text: str,
    llm_spans: Mapping[int, tuple[int, int] | None],
    policy: ReconciliationPolicy,
) -> tuple[list[_LlmRow], list[str]]:
    rows: list[_LlmRow] = []
    diagnostics: list[str] = []
    expected_indices = set(range(len(statements)))
    unknown_span_indices = set(llm_spans) - expected_indices
    if unknown_span_indices:
        raise ValueError(
            f"LLM spans name unknown indices: {sorted(unknown_span_indices)}"
        )
    for position, source in enumerate(statements):
        source_index = source.get("index")
        if (
            not isinstance(source_index, int)
            or isinstance(source_index, bool)
            or source_index != position
        ):
            raise ValueError("LLM statement indices must be contiguous and zero-based")
        text = source.get("statement")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"invalid LLM statement text at position {position}")
        payload = FlattenedStatementPayload(
            type=str(source.get("type") or "Statement"),
            author_label=(
                source.get("author_label")
                if isinstance(source.get("author_label"), str)
                else None
            ),
            system_number=(
                source.get("system_number")
                if isinstance(source.get("system_number"), str)
                else None
            ),
            inferred=bool(source.get("inferred", False)),
            statement=text,
            proof=source.get("proof") if isinstance(source.get("proof"), str) else None,
            equations=list(source.get("equations", [])),
            references=list(source.get("references", [])),
            index=len(rows),
            part_file=str(source.get("part_file") or "__unknown__.json"),
            part_statement_index=_strict_index(
                source.get("part_statement_index"), position
            ),
        )
        proposed_span = llm_spans.get(source_index)
        if proposed_span is not None and (
            not isinstance(proposed_span, tuple)
            or len(proposed_span) != 2
            or any(
                not isinstance(value, int) or isinstance(value, bool)
                for value in proposed_span
            )
            or proposed_span[0] < 0
            or proposed_span[1] <= proposed_span[0]
            or proposed_span[1] > len(markdown_text)
        ):
            raise ValueError(f"invalid LLM statement span at index {source_index}")
        span = _canonical_llm_span(markdown_text, text, proposed_span)
        if proposed_span is not None and span is None:
            diagnostics.append(
                f"LLM statement {source_index} span was not complete enough for safety"
            )
        rows.append(
            _LlmRow(
                position=len(rows),
                payload=payload,
                normalized=NormalizedContent.from_text(text),
                canonical_type=normalize_type(source.get("type")),
                span=span,
            )
        )
    return rows, diagnostics


def _validate_tex_graph(tex_result: TexExtractionResult) -> None:
    statement_ids = [statement.tex_id for statement in tex_result.statements]
    proof_ids = [proof.proof_id for proof in tex_result.proof_candidates]
    mention_ids = [mention.mention_id for mention in tex_result.reference_mentions]
    target_ids = [target.target_id for target in tex_result.reference_targets]
    if len(statement_ids) != len(set(statement_ids)):
        raise ValueError("TeX statement identities must be unique")
    if len(proof_ids) != len(set(proof_ids)):
        raise ValueError("TeX proof identities must be unique")
    if len(mention_ids) != len(set(mention_ids)):
        raise ValueError("TeX reference mention identities must be unique")
    if len(target_ids) != len(set(target_ids)):
        raise ValueError("TeX reference target identities must be unique")
    known_statements = set(statement_ids)
    known_proofs = set(proof_ids)
    mentions = {
        mention.mention_id: mention for mention in tex_result.reference_mentions
    }
    known_targets = set(target_ids)
    listed_proofs: dict[str, str] = {}
    for statement in tex_result.statements:
        for proof_id in statement.proof_candidate_ids:
            if proof_id not in known_proofs:
                raise ValueError(
                    f"TeX statement {statement.tex_id!r} references unknown proof {proof_id!r}"
                )
            previous = listed_proofs.setdefault(proof_id, statement.tex_id)
            if previous != statement.tex_id:
                raise ValueError(
                    f"TeX proof {proof_id!r} is listed by multiple statements"
                )
        for mention_id in statement.reference_mention_ids:
            mention = mentions.get(mention_id)
            if mention is None:
                raise ValueError(
                    f"TeX statement {statement.tex_id!r} references an unknown mention"
                )
            if mention.owner_kind == "statement":
                consistent = mention.owner_id == statement.tex_id
            else:
                proof = next(
                    (
                        item
                        for item in tex_result.proof_candidates
                        if item.proof_id == mention.owner_id
                    ),
                    None,
                )
                consistent = (
                    proof is not None
                    and proof.ownership.owner_statement_id == statement.tex_id
                )
            if not consistent:
                raise ValueError(
                    f"TeX mention {mention_id!r} has inconsistent ownership"
                )
    for proof in tex_result.proof_candidates:
        ownership = proof.ownership
        if (
            ownership.owner_statement_id is not None
            and ownership.owner_statement_id not in known_statements
        ):
            raise ValueError(f"TeX proof {proof.proof_id!r} names an unknown owner")
        if set(ownership.candidate_owner_ids) - known_statements:
            raise ValueError(
                f"TeX proof {proof.proof_id!r} has unknown owner candidates"
            )
        listed_owner = listed_proofs.get(proof.proof_id)
        if (
            listed_owner is not None
            and ownership.owner_statement_id is not None
            and listed_owner != ownership.owner_statement_id
        ):
            raise ValueError(f"TeX proof {proof.proof_id!r} has inconsistent ownership")
    for target in tex_result.reference_targets:
        if (
            target.statement_id is not None
            and target.statement_id not in known_statements
        ):
            raise ValueError(
                f"TeX target {target.target_id!r} names an unknown statement"
            )
        if target.target_kind == "statement" and target.statement_id is None:
            raise ValueError(
                f"TeX statement target {target.target_id!r} has no statement"
            )
    for mention in tex_result.reference_mentions:
        known_owner = (
            mention.owner_id in known_statements
            if mention.owner_kind == "statement"
            else mention.owner_id in known_proofs
        )
        if not known_owner:
            raise ValueError(f"TeX mention {mention.mention_id!r} has an unknown owner")
        if set(mention.target_ids) - known_targets:
            raise ValueError(f"TeX mention {mention.mention_id!r} has unknown targets")
        if mention.resolution_status == "linked" and len(mention.target_ids) != 1:
            raise ValueError(
                f"linked TeX mention {mention.mention_id!r} requires one target"
            )


def _base_statement_decision(index: int, statement: TexStatement) -> StatementDecision:
    normalized = NormalizedContent.from_text(statement.raw_tex)
    return StatementDecision(
        tex_index=index,
        tex_id=statement.tex_id,
        decision="unmatched" if normalized.text else "invalid",
        final_index=None,
        llm_index=None,
        method=None,
        canonical_type=statement.canonical_type,
        reason=None if normalized.text else "TeX statement has no normalized content",
    )


def _types_compatible(tex_type: str, llm_type: str | None) -> bool:
    return llm_type is None or normalize_type(tex_type) == llm_type


def _claim_exact_matches(tex_rows: list[_TexRow], llm_rows: list[_LlmRow]) -> None:
    tex_groups: dict[str, list[_TexRow]] = defaultdict(list)
    llm_groups: dict[str, list[_LlmRow]] = defaultdict(list)
    for row in tex_rows:
        if row.decision.decision != "invalid":
            tex_groups[row.normalized.text].append(row)
    for row in llm_rows:
        llm_groups[row.normalized.text].append(row)
    for text, candidates in tex_groups.items():
        llm_candidates = llm_groups.get(text, [])
        remaining_tex = list(candidates)
        remaining_llm = list(llm_candidates)
        claimed: list[tuple[_TexRow, _LlmRow]] = []
        while True:
            unique_pairs: list[tuple[_TexRow, _LlmRow]] = []
            for tex in remaining_tex:
                compatible_llm = [
                    llm
                    for llm in remaining_llm
                    if _types_compatible(
                        tex.statement.canonical_type, llm.canonical_type
                    )
                ]
                if len(compatible_llm) != 1:
                    continue
                llm = compatible_llm[0]
                compatible_tex = [
                    other
                    for other in remaining_tex
                    if _types_compatible(
                        other.statement.canonical_type, llm.canonical_type
                    )
                ]
                if len(compatible_tex) == 1:
                    unique_pairs.append((tex, llm))
            if not unique_pairs:
                break
            for tex, llm in unique_pairs:
                if tex not in remaining_tex or llm not in remaining_llm:
                    continue
                claimed.append((tex, llm))
                remaining_tex.remove(tex)
                remaining_llm.remove(llm)

        for tex, llm in claimed:
            scores = score_content(tex.normalized, llm.normalized)
            llm.tex_index = tex.position
            tex.decision = replace(
                tex.decision,
                decision="matched",
                llm_index=llm.position,
                method="exact",
                scores=scores,
                score=1.0,
                markdown_start_offset=llm.span[0] if llm.span else None,
                markdown_end_offset=llm.span[1] if llm.span else None,
            )
        if remaining_tex and remaining_llm:
            any_compatible = any(
                _types_compatible(tex.statement.canonical_type, llm.canonical_type)
                for tex in remaining_tex
                for llm in remaining_llm
            )
            reason = (
                "exact content has an incompatible statement type"
                if not any_compatible
                else "repeated exact content is not one-to-one"
            )
            for tex in remaining_tex:
                tex.decision = replace(
                    tex.decision,
                    decision="ambiguous" if any_compatible else "unmatched",
                    method="exact",
                    score=1.0,
                    reason=reason,
                )


def _passes_match(scores: ReconciliationScores, policy: ReconciliationPolicy) -> bool:
    return passes_completeness_gate(
        scores,
        min_composite=policy.duplicate_min_composite,
        min_recall=policy.duplicate_min_recall,
        min_precision=policy.duplicate_min_precision,
        min_order=policy.duplicate_min_order,
        min_char=policy.duplicate_min_char,
        min_length_ratio=policy.duplicate_min_length_ratio,
        max_length_ratio=policy.duplicate_max_length_ratio,
    )


def _claim_fuzzy_matches(
    tex_rows: list[_TexRow], llm_rows: list[_LlmRow], policy: ReconciliationPolicy
) -> None:
    candidates: list[tuple[float, int, int, ReconciliationScores]] = []
    by_tex: dict[int, list[tuple[float, int]]] = defaultdict(list)
    by_llm: dict[int, list[tuple[float, int]]] = defaultdict(list)
    tex_denominator = max(1, len(tex_rows) - 1)
    llm_denominator = max(1, len(llm_rows) - 1)
    for tex in tex_rows:
        if tex.decision.decision != "unmatched" or tex.decision.method == "exact":
            continue
        for llm in llm_rows:
            if llm.tex_index is not None or not _types_compatible(
                tex.statement.canonical_type, llm.canonical_type
            ):
                continue
            proximity = 1.0 - abs(
                tex.position / tex_denominator - llm.position / llm_denominator
            )
            scores = score_content(
                tex.normalized, llm.normalized, order_proximity=proximity
            )
            if not _passes_match(scores, policy):
                continue
            candidates.append((scores.composite, tex.position, llm.position, scores))
            by_tex[tex.position].append((scores.composite, llm.position))
            by_llm[llm.position].append((scores.composite, tex.position))

    ambiguous_tex: set[int] = set()
    for tex_index, options in by_tex.items():
        options.sort(reverse=True)
        if (
            len(options) > 1
            and options[0][0] - options[1][0] < policy.duplicate_ambiguity_margin
        ):
            ambiguous_tex.add(tex_index)
    ambiguous_llm: set[int] = set()
    for llm_index, options in by_llm.items():
        options.sort(reverse=True)
        if (
            len(options) > 1
            and options[0][0] - options[1][0] < policy.duplicate_ambiguity_margin
        ):
            ambiguous_llm.add(llm_index)

    used_tex: set[int] = set()
    used_llm: set[int] = set()
    for score, tex_index, llm_index, scores in sorted(
        candidates, key=lambda item: (-item[0], item[1], item[2])
    ):
        tex = tex_rows[tex_index]
        if tex_index in ambiguous_tex:
            options = sorted(by_tex[tex_index], reverse=True)
            tex.decision = replace(
                tex.decision,
                decision="ambiguous",
                method="fuzzy",
                score=options[0][0],
                runner_up_score=options[1][0],
                reason="fuzzy candidates are within the ambiguity margin",
            )
            continue
        if llm_index in ambiguous_llm or tex_index in used_tex or llm_index in used_llm:
            continue
        llm = llm_rows[llm_index]
        llm.tex_index = tex_index
        used_tex.add(tex_index)
        used_llm.add(llm_index)
        runner = sorted(by_tex[tex_index], reverse=True)
        tex.decision = replace(
            tex.decision,
            decision="matched",
            llm_index=llm_index,
            method="fuzzy",
            scores=scores,
            score=score,
            runner_up_score=runner[1][0] if len(runner) > 1 else None,
            markdown_start_offset=llm.span[0] if llm.span else None,
            markdown_end_offset=llm.span[1] if llm.span else None,
        )


def _overlaps(span: tuple[int, int], other: tuple[int, int]) -> bool:
    return span[0] < other[1] and other[0] < span[1]


def _insertion_slot(
    llm_rows: Sequence[_LlmRow], span: tuple[int, int]
) -> tuple[int | None, str | None]:
    before = [row.position for row in llm_rows if row.span and row.span[1] <= span[0]]
    after = [row.position for row in llm_rows if row.span and row.span[0] >= span[1]]
    lower = max(before, default=-1) + 1
    upper = min(after, default=len(llm_rows))
    if lower != upper:
        return None, "canonical spans do not prove a unique insertion point"
    return lower, None


def _template_source(statement: TexStatement) -> bool:
    suspicious = {"template", "sample", "example", "skeleton"}
    path = PurePosixPath(statement.span.source_file)
    tokens = {
        token
        for part in path.parts
        for token in re.split(r"[^a-z0-9]+", PurePosixPath(part).stem.casefold())
        if token
    }
    return bool(tokens & suspicious)


def _incompatible_recovery_heading(
    *,
    span: tuple[int, int],
    canonical_type: str,
    location_index: OcrLocationIndex,
) -> bool:
    preceding = [
        heading for heading in location_index.headings if heading.start <= span[0]
    ]
    if not preceding:
        return False
    heading = preceding[-1]
    return (
        heading.kind == "statement"
        and heading.statement_type is not None
        and normalize_type(heading.statement_type) != normalize_type(canonical_type)
    )


def _plan_recoveries(
    tex_rows: list[_TexRow],
    llm_rows: list[_LlmRow],
    markdown_text: str,
    policy: ReconciliationPolicy,
    location_index: OcrLocationIndex,
) -> None:
    occupied = [row.span for row in llm_rows if row.span is not None]
    normalized_counts = Counter(
        row.normalized.text
        for row in tex_rows
        if row.decision.decision == "unmatched" and row.normalized.text
    )
    proposed: dict[int, _RecoveryEvidence] = {}
    for row in tex_rows:
        if row.decision.decision != "unmatched" or row.decision.method == "exact":
            continue
        if normalized_counts[row.normalized.text] > 1:
            row.decision = replace(
                row.decision,
                decision="ambiguous",
                method="recovery",
                reason="repeated unanchored TeX content is unsafe to recover",
            )
            continue
        if _template_source(row.statement):
            row.decision = replace(
                row.decision,
                method="recovery",
                reason="template-like source is not eligible for recovery",
            )
            continue
        decision = locate_ocr_content(
            markdown_text,
            row.statement.raw_tex,
            kind="statement",
            canonical_type=row.statement.canonical_type,
            display_number=row.statement.display_number,
            policy=policy,
            location_index=location_index,
        )
        if decision.accepted is None:
            row.decision = replace(
                row.decision,
                decision="ambiguous"
                if decision.reason == "ambiguous_margin"
                else "unmatched",
                method="recovery",
                scores=decision.best.scores if decision.best else None,
                score=decision.best.scores.composite if decision.best else None,
                runner_up_score=(
                    decision.runner_up.scores.composite if decision.runner_up else None
                ),
                reason=f"OCR recovery abstained: {decision.reason}",
            )
            continue
        candidate = decision.accepted.candidate
        span = (candidate.start, candidate.end)
        if _incompatible_recovery_heading(
            span=span,
            canonical_type=row.statement.canonical_type,
            location_index=location_index,
        ):
            row.decision = replace(
                row.decision,
                method="recovery",
                scores=decision.accepted.scores,
                score=decision.accepted.scores.composite,
                reason="OCR recovery is under an incompatible statement heading",
            )
            continue
        if any(_overlaps(span, other) for other in occupied):
            row.decision = replace(
                row.decision,
                decision="ambiguous",
                method="recovery",
                scores=decision.accepted.scores,
                score=decision.accepted.scores.composite,
                reason="recovery span overlaps finalized statement content",
            )
            continue
        proposed[row.position] = _RecoveryEvidence(
            span,
            candidate.method,
            decision.accepted.scores,
            decision.runner_up.scores.composite if decision.runner_up else None,
        )

    conflicting = {
        tex_index
        for tex_index, evidence in proposed.items()
        if any(
            other_index != tex_index and _overlaps(evidence.span, other.span)
            for other_index, other in proposed.items()
        )
    }
    for tex_index, evidence in proposed.items():
        row = tex_rows[tex_index]
        if tex_index in conflicting:
            row.decision = replace(
                row.decision,
                decision="ambiguous",
                method="recovery",
                scores=evidence.scores,
                score=evidence.scores.composite,
                reason="recovery claims overlap; every claimant abstained",
            )
            continue
        slot, reason = _insertion_slot(llm_rows, evidence.span)
        if slot is None:
            row.decision = replace(
                row.decision,
                method="recovery",
                scores=evidence.scores,
                score=evidence.scores.composite,
                reason=reason,
            )
            continue
        row.recovery_span = evidence.span
        row.insertion_slot = slot
        row.decision = replace(
            row.decision,
            decision="recovered",
            method=f"recovery:{evidence.method}",
            scores=evidence.scores,
            score=evidence.scores.composite,
            runner_up_score=evidence.runner_up_score,
            markdown_start_offset=evidence.span[0],
            markdown_end_offset=evidence.span[1],
            reason=None,
        )


def _recovery_payload(row: _TexRow, markdown_text: str) -> FlattenedStatementPayload:
    assert row.recovery_span is not None
    return FlattenedStatementPayload(
        type=row.statement.canonical_type.title(),
        author_label=row.statement.display_number or row.statement.latex_label,
        system_number=None,
        inferred=False,
        statement=markdown_text[row.recovery_span[0] : row.recovery_span[1]],
        proof=None,
        equations=[],
        references=[],
        index=-1,
        part_file="__tex_reconciliation__.json",
        part_statement_index=row.position,
    )


def _build_union(
    tex_rows: list[_TexRow],
    llm_rows: list[_LlmRow],
    markdown_text: str,
    include_recoveries: bool,
) -> tuple[list[FlattenedStatementPayload], dict[int, int]]:
    by_slot: dict[int, list[_TexRow]] = defaultdict(list)
    if include_recoveries:
        for row in tex_rows:
            if row.recovery_span is not None and row.insertion_slot is not None:
                by_slot[row.insertion_slot].append(row)
    statements: list[FlattenedStatementPayload] = []
    mapping: dict[int, int] = {}
    for slot in range(len(llm_rows) + 1):
        for row in sorted(
            by_slot[slot],
            key=lambda item: (item.recovery_span or (0, 0), item.position),
        ):
            payload = _recovery_payload(row, markdown_text)
            payload["index"] = len(statements)
            mapping[row.position] = len(statements)
            statements.append(payload)
        if slot < len(llm_rows):
            llm = llm_rows[slot]
            payload = FlattenedStatementPayload(**llm.payload)
            payload["index"] = len(statements)
            if llm.tex_index is not None:
                mapping[llm.tex_index] = len(statements)
            statements.append(payload)
    for final_index, payload in enumerate(statements):
        payload["index"] = final_index
        payload["system_number"] = str(final_index + 1)
    return statements, mapping


def _source_precedes(statement: TexStatement, proof: TexProofCandidate) -> bool:
    if statement.document_position is not None and proof.document_position is not None:
        return statement.document_position < proof.document_position
    return statement.source_order < proof.source_order


def _proof_owner(
    proof: TexProofCandidate,
    statements: Sequence[TexStatement],
    tex_rows: Sequence[_TexRow],
    mapping: Mapping[int, int],
) -> tuple[int | None, str | None, str | None]:
    by_id = {statement.tex_id: index for index, statement in enumerate(statements)}
    ownership = proof.ownership
    explicit = bool(proof.title and proof.title.strip())
    if explicit:
        if (
            ownership.association_status == "ambiguous"
            or len(ownership.candidate_owner_ids) > 1
        ):
            return (
                None,
                ownership.association_method,
                "explicit proof owner is ambiguous",
            )
        typed_index = (
            by_id.get(ownership.owner_statement_id)
            if ownership.association_status == "associated"
            and ownership.owner_statement_id is not None
            else None
        )
        if typed_index is not None:
            typed_owner = statements[typed_index]
            resolved_label = normalize_label_canonical(ownership.resolved_owner_label)
            owner_label = normalize_label_canonical(typed_owner.latex_label)
            label_valid = resolved_label is not None and resolved_label == owner_label
            number_valid = (
                ownership.resolved_visible_number is not None
                and ownership.resolved_visible_number == typed_owner.display_number
            )
            if label_valid or number_valid:
                return typed_index, ownership.association_method, None
            if (
                ownership.resolved_owner_label is not None
                or ownership.resolved_visible_number is not None
            ):
                return (
                    None,
                    ownership.association_method,
                    "typed explicit proof evidence conflicts with its owner",
                )

        title = proof.title or ""
        title_words = re.sub(r"[^a-z0-9.]+", " ", title.casefold()).split()
        referenced_labels = {
            normalize_label_canonical(label)
            for group in re.findall(r"\\(?:auto|c|C)?ref\s*\{([^{}]+)\}", title)
            for label in group.split(",")
        }
        label_matches = [
            index
            for index, statement in enumerate(statements)
            if statement.latex_label
            and normalize_label_canonical(statement.latex_label) in referenced_labels
        ]
        if len(label_matches) == 1:
            return label_matches[0], "explicit_title_label", None
        number_matches = [
            index
            for index, statement in enumerate(statements)
            if statement.display_number
            and statement.display_number.casefold() in title_words
            and statement.canonical_type.casefold() in title_words
        ]
        matches = sorted(set(label_matches or number_matches))
        if len(matches) == 1:
            return matches[0], "explicit_aux_number", None
        return None, "explicit_title", "explicit proof owner is unresolved or ambiguous"
    preceding = [
        (index, statement)
        for index, statement in enumerate(statements)
        if _source_precedes(statement, proof)
        and index in mapping
        and tex_rows[index].decision.markdown_start_offset is not None
        and tex_rows[index].decision.markdown_end_offset is not None
    ]
    if not preceding:
        return None, "nearest_preceding", "headingless proof has no preceding statement"
    index, _ = max(
        preceding,
        key=lambda item: (
            item[1].document_position.segment_order
            if item[1].document_position is not None
            else item[1].source_order,
            item[1].document_position.char_offset
            if item[1].document_position is not None
            else item[1].span.char_start,
        ),
    )
    return index, "nearest_preceding", None


def _proof_decisions(
    *,
    tex_result: TexExtractionResult,
    tex_rows: list[_TexRow],
    llm_rows: Sequence[_LlmRow],
    statements: list[FlattenedStatementPayload],
    mapping: Mapping[int, int],
    markdown_text: str,
    policy: ReconciliationPolicy,
    location_index: OcrLocationIndex,
) -> tuple[list[ProofDecision], list[FlattenedStatementPayload]]:
    decisions: list[ProofDecision] = []
    finalized_spans = [row.span for row in llm_rows if row.span is not None]
    finalized_spans.extend(
        row.recovery_span
        for row in tex_rows
        if row.position in mapping and row.recovery_span is not None
    )
    occupied_proof_owners: set[int] = set()
    for proof in sorted(
        tex_result.proof_candidates, key=lambda item: item.source_order
    ):
        owner_index, ownership_method, owner_error = _proof_owner(
            proof, tex_result.statements, tex_rows, mapping
        )
        if owner_error is not None or owner_index is None:
            decisions.append(
                ProofDecision(
                    proof.proof_id,
                    None,
                    None,
                    "ambiguous" if proof.title else "unmatched",
                    None,
                    ownership_method,
                    None,
                    reason=owner_error,
                )
            )
            continue
        owner = tex_result.statements[owner_index]
        final_index = mapping.get(owner_index)
        owner_row = tex_rows[owner_index]
        owner_span = (
            (
                owner_row.decision.markdown_start_offset,
                owner_row.decision.markdown_end_offset,
            )
            if owner_row.decision.markdown_start_offset is not None
            and owner_row.decision.markdown_end_offset is not None
            else None
        )
        if not _source_precedes(owner, proof):
            decisions.append(
                ProofDecision(
                    proof.proof_id,
                    owner.tex_id,
                    owner_index,
                    "before_owner",
                    final_index,
                    ownership_method,
                    None,
                    reason="proof does not follow its owner in TeX source",
                )
            )
            continue
        if final_index is None or owner_span is None:
            decisions.append(
                ProofDecision(
                    proof.proof_id,
                    owner.tex_id,
                    owner_index,
                    "owner_not_represented",
                    final_index,
                    ownership_method,
                    None,
                    reason="owner has no admitted canonical OCR span",
                )
            )
            continue
        location = locate_ocr_content(
            markdown_text,
            proof.raw_tex,
            start=owner_span[1],
            kind="proof",
            display_number=owner.display_number,
            policy=policy,
            location_index=location_index,
        )
        best = location.best
        if location.accepted is None:
            decisions.append(
                ProofDecision(
                    proof.proof_id,
                    owner.tex_id,
                    owner_index,
                    "ambiguous"
                    if location.reason == "ambiguous_margin"
                    else "unmatched",
                    final_index,
                    ownership_method,
                    best.candidate.method if best else None,
                    score=best.scores.composite if best else None,
                    runner_up_score=location.runner_up.scores.composite
                    if location.runner_up
                    else None,
                    reason=f"proof OCR location abstained: {location.reason}",
                )
            )
            continue
        candidate = location.accepted.candidate
        span = (candidate.start, candidate.end)
        if span[0] < owner_span[1]:
            decision_kind = "before_owner"
            reason = "proof OCR span is not strictly after its owner"
        elif any(_overlaps(span, other) for other in finalized_spans):
            decision_kind = "statement_overlap"
            reason = "proof OCR span overlaps finalized statement content"
        elif owner_index in occupied_proof_owners:
            decision_kind = "attachment_conflict"
            reason = "owner already has an accepted TeX proof"
        else:
            existing = statements[final_index].get("proof")
            if isinstance(existing, str) and existing.strip():
                existing_score = score_content(
                    NormalizedContent.from_text(proof.raw_tex),
                    NormalizedContent.from_text(existing),
                )
                if passes_completeness_gate(
                    existing_score,
                    min_composite=policy.proof_min_composite,
                    min_recall=policy.proof_min_recall,
                    min_precision=policy.proof_min_precision,
                    min_order=policy.proof_min_order,
                    min_char=policy.proof_min_char,
                    min_length_ratio=policy.proof_min_length_ratio,
                    max_length_ratio=policy.proof_max_length_ratio,
                ):
                    decision_kind = "already_complete"
                    reason = "existing LLM proof is complete"
                else:
                    decision_kind = "attachment_conflict"
                    reason = "existing LLM proof conflicts with TeX proof"
            else:
                decision_kind = "attached"
                reason = None
                statements[final_index]["proof"] = markdown_text[span[0] : span[1]]
            occupied_proof_owners.add(owner_index)
        decisions.append(
            ProofDecision(
                proof.proof_id,
                owner.tex_id,
                owner_index,
                decision_kind,
                final_index,
                ownership_method,
                candidate.method,
                span[0],
                span[1],
                location.accepted.scores.composite,
                location.runner_up.scores.composite if location.runner_up else None,
                reason,
            )
        )
    return decisions, statements


def reconcile_statements(
    statements: Sequence[Mapping[str, Any]],
    *,
    markdown_text: str,
    tex_result: TexExtractionResult | None,
    llm_spans: Mapping[int, tuple[int, int] | None] | None = None,
    policy: ReconciliationPolicy | None = None,
) -> ReconciliationResult:
    """Validate, match, recover, then attach proofs in one deterministic pass."""

    selected_policy = policy or ReconciliationPolicy()
    llm_rows, diagnostics = _validated_llm_rows(
        statements,
        markdown_text=markdown_text,
        llm_spans=llm_spans or {},
        policy=selected_policy,
    )
    if tex_result is None or tex_result.status not in {"available", "partial"}:
        union, _ = _build_union([], llm_rows, markdown_text, False)
        return ReconciliationResult(tuple(union), (), (), (), tuple(diagnostics))

    _validate_tex_graph(tex_result)
    tex_rows = [
        _TexRow(
            position=index,
            statement=statement,
            normalized=NormalizedContent.from_text(statement.raw_tex),
            decision=_base_statement_decision(index, statement),
        )
        for index, statement in enumerate(tex_result.statements)
    ]
    _claim_exact_matches(tex_rows, llm_rows)
    _claim_fuzzy_matches(tex_rows, llm_rows, selected_policy)
    location_index = build_ocr_location_index(markdown_text)
    _plan_recoveries(tex_rows, llm_rows, markdown_text, selected_policy, location_index)
    union, mapping = _build_union(
        tex_rows,
        llm_rows,
        markdown_text,
        selected_policy.automatic_recovery_enabled,
    )
    proof_decisions, union = _proof_decisions(
        tex_result=tex_result,
        tex_rows=tex_rows,
        llm_rows=llm_rows,
        statements=union,
        mapping=mapping,
        markdown_text=markdown_text,
        policy=selected_policy,
        location_index=location_index,
    )
    final_decisions = [
        replace(row.decision, final_index=mapping.get(row.position)) for row in tex_rows
    ]
    return ReconciliationResult(
        statements=tuple(union),
        tex_to_final_index=tuple(sorted(mapping.items())),
        statement_decisions=tuple(final_decisions),
        proof_decisions=tuple(proof_decisions),
        diagnostics=tuple(diagnostics),
    )


__all__ = ["reconcile_statements"]
