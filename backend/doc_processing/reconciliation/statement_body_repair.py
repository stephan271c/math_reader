"""One best-effort OCR statement-body repair workflow for linked rows."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
import hashlib
import re
from typing import Literal

from doc_processing.extraction.contracts import FlattenedStatementPayload
from doc_processing.extraction.parts import FlattenedStatement
from doc_processing.matching.command_evidence import classify_command_evidence
from doc_processing.matching.content import (
    ContentGateThresholds,
    PreparedStatementContent,
    score_content,
)
from doc_processing.text_spans import TextSpan, spans_overlap

from .statement_linker import STATEMENT_LINKER_VERSION, StatementLinkDecision


STATEMENT_BODY_REPAIR_VERSION = "statement-body-ocr-repair-v2"
StatementBodyRepairAction = Literal["keep", "replace_from_ocr", "replace_from_tex"]

# Body repair is deliberately recall-oriented once the authoritative linker and
# strict OCR locator agree on a row.  Unlike the identity locator, this gate
# tolerates bounded tokenization/rendering differences while retaining strong
# TeX coverage and order.
STATEMENT_BODY_REPAIR_CONTENT_GATE = ContentGateThresholds(3, 0.95, 0.90, 0.90)
_MIN_MISSING_TEX_RUN_TOKENS = 3
_MIN_SMALL_OMISSION_TOKENS = 2
_SMALL_OMISSION_OCR_RECALL = 0.99
_MIN_LLM_TEX_PRECISION = 0.90
_MIN_INTERIOR_OMISSION_FRACTION = 0.08
_MIN_LONG_TRAILING_OMISSION_TOKENS = 12
_MIN_LONG_TRAILING_OMISSION_FRACTION = 0.20
_MIN_LONG_TRAILING_LLM_TEX_PRECISION = 0.80
_MIN_TRAILING_ALIGNED_TOKENS = 6
_MAX_TRAILING_LLM_EXTRA_TOKENS = 4
_REFERENCE_PREAMBLE_CUES = frozenset({"cf", "compare", "see"})
_UNRESOLVED_REFERENCE_ANNOTATION_RE = re.compile(
    r"\[unresolved (?:equation reference|reference|citation): [^\]]*\]"
)


def prepare_statement_repair_projection(markdown: str) -> str:
    """Remove diagnostic-only reference labels before repair body scoring."""

    return _UNRESOLVED_REFERENCE_ANNOTATION_RE.sub("", markdown)


@dataclass(frozen=True, slots=True)
class StatementBodyRepairLlmRow:
    stable_id: str
    payload: FlattenedStatement
    span: TextSpan | None


@dataclass(frozen=True, slots=True)
class StatementBodyRepairDecision:
    """The only production decision that may replace a linked statement body."""

    tex_id: str
    llm_stable_id: str
    action: StatementBodyRepairAction
    reason: str
    original_body: str | None = None
    final_ocr_body: str | None = None
    ocr_start_offset: int | None = None
    ocr_end_offset: int | None = None
    accepted_ocr_span_id: str | None = None
    final_tex_body: str | None = None
    tex_projection_status: Literal["rendered", "best_effort"] | None = None
    geometry_start_offset: int | None = None
    geometry_end_offset: int | None = None
    linker_version: str = STATEMENT_LINKER_VERSION
    repair_version: str = STATEMENT_BODY_REPAIR_VERSION

    def __post_init__(self) -> None:
        if not self.tex_id or not self.llm_stable_id:
            raise ValueError(
                "statement body repair requires linked stable row identities"
            )
        if self.linker_version != STATEMENT_LINKER_VERSION:
            raise ValueError("unsupported statement linker version")
        if self.repair_version != STATEMENT_BODY_REPAIR_VERSION:
            raise ValueError("unsupported statement body repair version")
        if not self.reason or len(self.reason) > 160:
            raise ValueError("statement body repair reason must be short and non-empty")
        replacement_values = (
            self.original_body,
            self.final_ocr_body,
            self.ocr_start_offset,
            self.ocr_end_offset,
            self.accepted_ocr_span_id,
            self.final_tex_body,
            self.tex_projection_status,
            self.geometry_start_offset,
            self.geometry_end_offset,
        )
        if self.action == "keep":
            if any(value is not None for value in replacement_values):
                raise ValueError("keep decisions cannot carry replacement authority")
            return
        if self.action == "replace_from_tex":
            if (
                self.original_body is None
                or self.final_tex_body is None
                or self.tex_projection_status not in {"rendered", "best_effort"}
                or any(
                    value is not None
                    for value in (
                        self.final_ocr_body,
                        self.ocr_start_offset,
                        self.ocr_end_offset,
                        self.accepted_ocr_span_id,
                    )
                )
                or (self.geometry_start_offset is None)
                != (self.geometry_end_offset is None)
            ):
                raise ValueError("TeX replacement requires typed projection provenance")
            if self.original_body == self.final_tex_body:
                raise ValueError("TeX replacement must change the statement body")
            if self.geometry_start_offset is not None:
                assert self.geometry_end_offset is not None
                if (
                    self.geometry_start_offset < 0
                    or self.geometry_start_offset >= self.geometry_end_offset
                ):
                    raise ValueError("TeX replacement geometry span must be ordered")
            return
        if (
            self.action != "replace_from_ocr"
            or any(
                value is None
                for value in (
                    self.original_body,
                    self.final_ocr_body,
                    self.ocr_start_offset,
                    self.ocr_end_offset,
                    self.accepted_ocr_span_id,
                )
            )
            or any(
                value is not None
                for value in (
                    self.final_tex_body,
                    self.tex_projection_status,
                    self.geometry_start_offset,
                    self.geometry_end_offset,
                )
            )
        ):
            raise ValueError("OCR replacement requires one complete provenance record")
        assert self.original_body is not None
        assert self.final_ocr_body is not None
        assert self.ocr_start_offset is not None
        assert self.ocr_end_offset is not None
        if self.original_body == self.final_ocr_body:
            raise ValueError("OCR replacement must change the statement body")
        if self.ocr_start_offset < 0 or self.ocr_start_offset >= self.ocr_end_offset:
            raise ValueError("OCR replacement span must be ordered")
        expected_span_id = _span_id(
            self.ocr_start_offset,
            self.ocr_end_offset,
            self.final_ocr_body,
        )
        if self.accepted_ocr_span_id != expected_span_id:
            raise ValueError("OCR replacement span identity is inconsistent")

    def to_payload(self) -> dict[str, object]:
        """Serialize bounded replay evidence for this decision."""

        payload: dict[str, object] = {
            "tex_id": self.tex_id,
            "llm_stable_id": self.llm_stable_id,
            "linker_version": self.linker_version,
            "repair_version": self.repair_version,
            "action": self.action,
            "reason": self.reason,
            "accepted_ocr_span_id": self.accepted_ocr_span_id,
            "ocr_start_offset": self.ocr_start_offset,
            "ocr_end_offset": self.ocr_end_offset,
            "original_body_sha256": _optional_sha256(self.original_body),
            "final_ocr_body_sha256": _optional_sha256(self.final_ocr_body),
        }
        if self.action == "replace_from_tex":
            payload.update(
                {
                    "final_tex_body_sha256": _optional_sha256(self.final_tex_body),
                    "tex_projection_status": self.tex_projection_status,
                    "geometry_start_offset": self.geometry_start_offset,
                    "geometry_end_offset": self.geometry_end_offset,
                }
            )
        return payload

    def to_ocr_provenance_payload(self) -> dict[str, object]:
        """Persist the application's exact OCR-replacement provenance schema."""

        if self.action != "replace_from_ocr":
            raise ValueError("only OCR replacements have persisted repair provenance")
        assert self.original_body is not None
        assert self.final_ocr_body is not None
        assert self.ocr_start_offset is not None
        assert self.ocr_end_offset is not None
        assert self.accepted_ocr_span_id is not None
        return {
            "schema_version": 1,
            "action": "replace_from_ocr",
            "tex_row_id": self.tex_id,
            "llm_row_id": self.llm_stable_id,
            "linker_version": self.linker_version,
            "repair_version": self.repair_version,
            "original_body": self.original_body,
            "final_ocr_body": self.final_ocr_body,
            "accepted_ocr_span": {
                "span_id": self.accepted_ocr_span_id,
                "start_offset": self.ocr_start_offset,
                "end_offset": self.ocr_end_offset,
            },
        }


def apply_statement_body_repair(
    linked_statement: FlattenedStatement,
    decision: StatementBodyRepairDecision,
) -> FlattenedStatementPayload:
    """Apply one exact repair decision without changing non-body fields."""

    stable_id = f"{linked_statement.part_file}#{linked_statement.part_statement_index}"
    if decision.llm_stable_id != stable_id:
        raise ValueError(
            "statement body repair decision targets a different linked row"
        )
    payload = linked_statement.to_payload()
    if decision.action == "keep":
        return payload
    assert decision.original_body is not None
    if decision.original_body != linked_statement.statement:
        raise ValueError("statement body repair decision has a stale original body")
    replacement = (
        decision.final_ocr_body
        if decision.action == "replace_from_ocr"
        else decision.final_tex_body
    )
    assert replacement is not None
    payload["statement"] = replacement
    return payload


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _optional_sha256(text: str | None) -> str | None:
    return _sha256(text) if text is not None else None


def _span_id(start: int, end: int, text: str) -> str:
    return _sha256(f"{start}:{end}:" + text)


def _keep(link: StatementLinkDecision, reason: str) -> StatementBodyRepairDecision:
    assert link.llm_stable_id is not None
    return StatementBodyRepairDecision(
        tex_id=link.tex_id,
        llm_stable_id=link.llm_stable_id,
        action="keep",
        reason=reason,
        linker_version=link.linker_version,
    )


def _ordered_subsequence(shorter: tuple[str, ...], longer: tuple[str, ...]) -> bool:
    if not shorter:
        return False
    cursor = iter(longer)
    return all(any(candidate == token for candidate in cursor) for token in shorter)


def _has_material_tex_omission(
    tex: PreparedStatementContent,
    llm: PreparedStatementContent,
    *,
    ocr_recall: float,
) -> bool:
    """Whether TeX has structurally more authored content than the LLM body.

    A replacement opcode is not itself omission evidence: OCR spelling and TeX
    presentation commonly turn an equal-length phrase into three or more
    different normalized tokens.  Require the TeX side to be longer, require
    the LLM body to remain substantially supported by TeX, and then admit one
    of three asymmetric shapes: a boundary truncation, a material interior
    gap, or a small omission corroborated by nearly complete OCR.
    """

    tex_length = len(tex.tokens)
    llm_length = len(llm.tokens)
    source_surplus = tex_length - llm_length
    if source_surplus < _MIN_SMALL_OMISSION_TOKENS:
        return False

    opcodes = SequenceMatcher(
        None,
        tex.tokens,
        llm.tokens,
        autojunk=False,
    ).get_opcodes()
    changed_opcodes = [opcode for opcode in opcodes if opcode[0] != "equal"]
    if len(changed_opcodes) == 1:
        tag, tex_start, tex_end, llm_start, llm_end = changed_opcodes[0]
        missing_prefix = tex.tokens[tex_start:tex_end]
        if (
            tag == "delete"
            and tex_start == llm_start == llm_end == 0
            and missing_prefix
            and missing_prefix[0] in _REFERENCE_PREAMBLE_CUES
        ):
            # Source citations are projected into the reference graph.  They
            # are not evidence that an otherwise complete LLM statement body
            # should be reformatted from TeX.
            return False
    source_only_runs: list[tuple[int, bool, bool]] = []
    for tag, tex_start, tex_end, llm_start, llm_end in opcodes:
        if tag == "delete":
            run = tex_end - tex_start
        elif tag == "replace":
            # Only the excess on the TeX side is omission evidence. The shared
            # width is a substitution and may be formatting/tokenization noise.
            run = max(0, (tex_end - tex_start) - (llm_end - llm_start))
        else:
            continue
        if run:
            source_only_runs.append((run, tex_start == 0, tex_end == tex_length))

    largest_run = max((run for run, _, _ in source_only_runs), default=0)
    largest_boundary_run = max(
        (run for run, at_start, at_end in source_only_runs if at_start or at_end),
        default=0,
    )
    largest_trailing_run = max(
        (run for run, _, at_end in source_only_runs if at_end),
        default=0,
    )
    trailing_prefix_is_aligned = False
    for tag, tex_start, tex_end, llm_start, llm_end in opcodes:
        if tex_end != tex_length or tag not in {"delete", "replace"}:
            continue
        trailing_run = (
            tex_end - tex_start
            if tag == "delete"
            else max(0, (tex_end - tex_start) - (llm_end - llm_start))
        )
        if trailing_run < _MIN_LONG_TRAILING_OMISSION_TOKENS:
            continue
        matched_prefix_tokens = sum(
            prior_tex_end - prior_tex_start
            for prior_tag, prior_tex_start, prior_tex_end, _, _ in opcodes
            if prior_tag == "equal" and prior_tex_end <= tex_start
        )
        unmatched_llm_prefix_tokens = llm_start - matched_prefix_tokens
        trailing_prefix_is_aligned = (
            matched_prefix_tokens >= _MIN_TRAILING_ALIGNED_TOKENS
            and 0 <= unmatched_llm_prefix_tokens <= _MAX_TRAILING_LLM_EXTRA_TOKENS
        )
        if trailing_prefix_is_aligned:
            break
    if (
        largest_run >= _MIN_SMALL_OMISSION_TOKENS
        and ocr_recall >= _SMALL_OMISSION_OCR_RECALL
    ):
        return True
    scores = score_content(tex, llm)
    if (
        (
            scores.multiset_precision >= _MIN_LONG_TRAILING_LLM_TEX_PRECISION
            or trailing_prefix_is_aligned
        )
        and largest_trailing_run >= _MIN_LONG_TRAILING_OMISSION_TOKENS
        and source_surplus / tex_length >= _MIN_LONG_TRAILING_OMISSION_FRACTION
    ):
        # Long end truncations can accumulate enough OCR/tokenization noise to
        # fall just below the ordinary precision gate.  Their direction and
        # size still provide strong asymmetric evidence that TeX completes the
        # LLM body.
        return True
    if scores.multiset_precision < _MIN_LLM_TEX_PRECISION:
        return False
    if largest_boundary_run >= _MIN_MISSING_TEX_RUN_TOKENS:
        return True
    return (
        largest_run >= _MIN_MISSING_TEX_RUN_TOKENS
        and max(source_surplus, largest_run) / tex_length
        >= _MIN_INTERIOR_OMISSION_FRACTION
    )


def has_material_tex_omission(
    tex: PreparedStatementContent,
    llm: PreparedStatementContent,
    *,
    ocr_recall: float,
) -> bool:
    """Expose production's omission definition to read-only research replay."""

    return _has_material_tex_omission(tex, llm, ocr_recall=ocr_recall)


def _missing_segments(
    complete: tuple[str, ...], partial: tuple[str, ...]
) -> tuple[tuple[str, ...], ...]:
    if not _ordered_subsequence(partial, complete):
        return ()
    segments: list[tuple[str, ...]] = []
    complete_index = 0
    gap_start = 0
    for token in partial:
        while complete[complete_index] != token:
            complete_index += 1
        if gap_start < complete_index:
            segments.append(complete[gap_start:complete_index])
        complete_index += 1
        gap_start = complete_index
    if gap_start < len(complete):
        segments.append(complete[gap_start:])
    return tuple(segment for segment in segments if segment)


def _text_contains_missing(
    text: str | None,
    *,
    missing: Counter[str],
    segments: tuple[tuple[str, ...], ...],
) -> bool:
    if not text or not text.strip():
        return False
    tokens = PreparedStatementContent.from_text(text).tokens
    if missing and not (missing - Counter(tokens)):
        return True
    for segment in segments:
        width = min(4, len(segment))
        if width < 2:
            continue
        phrases = {
            segment[start : start + width] for start in range(len(segment) - width + 1)
        }
        if any(
            tokens[start : start + width] in phrases
            for start in range(len(tokens) - width + 1)
        ):
            return True
    return False


def _related_content_contains_omission(
    tex: PreparedStatementContent,
    target: StatementBodyRepairLlmRow,
    llm_rows: Sequence[StatementBodyRepairLlmRow],
) -> bool:
    llm = PreparedStatementContent.from_text(target.payload.statement)
    segments = _missing_segments(tex.tokens, llm.tokens)
    if not segments:
        return False
    missing = Counter(tex.tokens) - Counter(llm.tokens)

    target_texts = [
        target.payload.proof,
        *target.payload.equations,
        "\n".join(target.payload.equations),
    ]
    if any(
        _text_contains_missing(text, missing=missing, segments=segments)
        for text in target_texts
    ):
        return True

    for row in llm_rows:
        if row.stable_id == target.stable_id:
            continue
        other_texts = [
            row.payload.statement,
            row.payload.proof,
            *row.payload.equations,
            "\n".join(row.payload.equations),
        ]
        if any(
            _text_contains_missing(text, missing=missing, segments=segments)
            for text in other_texts
        ):
            return True
    return False


def related_content_contains_omission(
    tex: PreparedStatementContent,
    target: StatementBodyRepairLlmRow,
    llm_rows: Sequence[StatementBodyRepairLlmRow],
) -> bool:
    """Expose the production related-field protection without granting mutation."""

    return _related_content_contains_omission(tex, target, llm_rows)


def _specialized_markup(text: str) -> bool:
    lowered = text.casefold()
    if any(
        token in lowered
        for token in ("<table", "<img", "<figure", "<svg", "<canvas", "![")
    ):
        return True
    return bool(re.search(r"(?m)^\s*(?:```|~~~)", text))


def contains_specialized_markup(text: str) -> bool:
    """Return the production unsupported-markup classification."""

    return _specialized_markup(text)


def span_conflicts_with_protected_content(
    span: TextSpan,
    *,
    target_span: TextSpan | None,
    claimed_statement_spans: Sequence[TextSpan],
    proof_spans: Sequence[TextSpan],
) -> bool:
    """Apply production's local statement/proof span protection semantics."""

    if any(spans_overlap(span, protected) for protected in proof_spans):
        return True
    other_claims = list(claimed_statement_spans)
    if target_span is not None:
        try:
            other_claims.remove(target_span)
        except ValueError:
            pass
    return any(spans_overlap(span, protected) for protected in other_claims)


def repair_linked_statement(
    *,
    link: StatementLinkDecision,
    tex_content: PreparedStatementContent,
    rendered_tex_content: PreparedStatementContent | None,
    raw_tex_content: PreparedStatementContent,
    target: StatementBodyRepairLlmRow,
    llm_rows: Sequence[StatementBodyRepairLlmRow],
    markdown_text: str,
    accepted_ocr_span: TextSpan | None,
    claimed_statement_spans: Sequence[TextSpan],
    proof_spans: Sequence[TextSpan],
    tex_replacement_body: str | None = None,
    tex_projection_status: Literal["rendered", "best_effort"] | None = None,
    allow_tex_fallback: bool = False,
) -> StatementBodyRepairDecision:
    """Replace one linked LLM body when TeX, OCR, and local bounds agree."""

    if link.outcome != "linked" or link.llm_stable_id != target.stable_id:
        raise ValueError("statement body repair requires its exact linked pair")

    def keep_or_tex(reason: str) -> StatementBodyRepairDecision:
        # A best-effort diagnostic means bounded display rendering failed; it
        # does not veto this selected statement's deterministic source-visible
        # body. Identity, omission/operator, related-content, and local OCR
        # safety remain independent gates before this fallback is reached.
        if (
            not allow_tex_fallback
            or not tex_replacement_body
            or tex_projection_status not in {"rendered", "best_effort"}
            or target.payload.statement == tex_replacement_body
        ):
            return _keep(link, reason)
        projected = PreparedStatementContent.from_text(tex_replacement_body)
        llm_content = PreparedStatementContent.from_text(target.payload.statement)
        tex_llm_commands = classify_command_evidence(
            tex_content,
            llm_content,
            raw_source=raw_tex_content,
        )
        omission = _has_material_tex_omission(
            tex_content,
            llm_content,
            ocr_recall=0.0,
        )
        semantic_correction = (
            tex_llm_commands.category == "explicit_semantic_operator_conflict"
        )
        if not omission and not semantic_correction:
            return _keep(link, reason)
        projected_commands = classify_command_evidence(
            tex_content,
            projected,
            raw_source=raw_tex_content,
        )
        if projected_commands.category == "explicit_semantic_operator_conflict":
            return _keep(
                link, "TeX projection changes an explicit mathematical operator"
            )
        if omission and _related_content_contains_omission(
            tex_content, target, llm_rows
        ):
            return _keep(link, "omitted TeX content already belongs to a related field")
        return StatementBodyRepairDecision(
            tex_id=link.tex_id,
            llm_stable_id=target.stable_id,
            action="replace_from_tex",
            reason=(
                "TeX projection corrected a linked mathematical operator"
                if semantic_correction and not omission
                else "recall-oriented TeX projection completed a linked partial body"
            ),
            original_body=target.payload.statement,
            final_tex_body=tex_replacement_body,
            tex_projection_status=tex_projection_status,
            geometry_start_offset=target.span.start if target.span else None,
            geometry_end_offset=target.span.end if target.span else None,
            linker_version=link.linker_version,
        )

    if accepted_ocr_span is None:
        return keep_or_tex("complete OCR statement span unavailable")
    if accepted_ocr_span.end > len(markdown_text):
        return keep_or_tex("accepted OCR statement span is outside the document")
    ocr_body = markdown_text[accepted_ocr_span.start : accepted_ocr_span.end]
    if not ocr_body.strip():
        return keep_or_tex("accepted OCR statement body is empty")
    if target.payload.statement == ocr_body:
        return keep_or_tex("LLM body already equals the accepted OCR body")
    effective_tex_content = rendered_tex_content or tex_content
    ocr_content = PreparedStatementContent.from_text(ocr_body)
    ocr_scores = score_content(effective_tex_content, ocr_content)
    if not STATEMENT_BODY_REPAIR_CONTENT_GATE.accepts(ocr_scores):
        return keep_or_tex("OCR candidate lacks sufficient TeX coverage")

    llm_content = PreparedStatementContent.from_text(target.payload.statement)
    tex_llm_commands = classify_command_evidence(
        tex_content,
        llm_content,
        raw_source=raw_tex_content,
    )
    if (
        not _has_material_tex_omission(
            tex_content,
            llm_content,
            ocr_recall=ocr_scores.multiset_recall,
        )
        and tex_llm_commands.category != "explicit_semantic_operator_conflict"
    ):
        return keep_or_tex("LLM body already covers the TeX statement")

    if span_conflicts_with_protected_content(
        accepted_ocr_span,
        target_span=target.span,
        claimed_statement_spans=claimed_statement_spans,
        proof_spans=proof_spans,
    ):
        return _keep(link, "OCR candidate intersects protected content")

    tex_ocr_commands = classify_command_evidence(
        tex_content,
        ocr_content,
        raw_source=raw_tex_content,
    )
    if tex_ocr_commands.category == "explicit_semantic_operator_conflict":
        return keep_or_tex("OCR candidate changes an explicit mathematical operator")
    if _related_content_contains_omission(tex_content, target, llm_rows):
        return _keep(link, "omitted TeX content already belongs to a related field")
    if _specialized_markup(ocr_body):
        return keep_or_tex("accepted OCR body contains unsupported markup")

    return StatementBodyRepairDecision(
        tex_id=link.tex_id,
        llm_stable_id=target.stable_id,
        action="replace_from_ocr",
        reason="one complete safe OCR statement span accepted",
        original_body=target.payload.statement,
        final_ocr_body=ocr_body,
        ocr_start_offset=accepted_ocr_span.start,
        ocr_end_offset=accepted_ocr_span.end,
        accepted_ocr_span_id=_span_id(
            accepted_ocr_span.start,
            accepted_ocr_span.end,
            ocr_body,
        ),
        linker_version=link.linker_version,
    )


__all__ = [
    "STATEMENT_BODY_REPAIR_VERSION",
    "StatementBodyRepairDecision",
    "StatementBodyRepairLlmRow",
    "apply_statement_body_repair",
    "contains_specialized_markup",
    "has_material_tex_omission",
    "prepare_statement_repair_projection",
    "related_content_contains_omission",
    "repair_linked_statement",
    "span_conflicts_with_protected_content",
]
