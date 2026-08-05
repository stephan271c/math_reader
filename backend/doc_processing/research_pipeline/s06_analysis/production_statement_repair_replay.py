"""Deterministic offline replay of the fixed production statement workflow.

The runner consumes bounded, caller-reviewed JSONL evidence.  It calls the
production linker once per paper and the production OCR body repairer once per
linked row.  It neither imports nor evaluates a research policy profile.
"""

from __future__ import annotations

import argparse
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shlex
import sys
from typing import Literal, cast

from core.digests import (
    canonical_json_bytes,
    checksummed_output_bundle,
    sha256_hex,
)
from doc_processing.extraction.parts import FlattenedStatement
from doc_processing.matching import content as matching_content
from doc_processing.matching import statement_alignment as matching_alignment
from doc_processing.matching import statement_identity as matching_identity
from doc_processing.reconciliation import reconciler as production_reconciler
from doc_processing.reconciliation import statement_body_repair as production_repair
from doc_processing.reconciliation import statement_linker as production_linker
from doc_processing.research_pipeline.s06_analysis.exact_target_scoring import (
    ExactTargetCounts,
    ExactTargetTruth,
    score_exact_targets,
    sum_exact_target_counts,
)
from doc_processing.text_spans import TextSpan
from doc_processing.tex_source.contracts import (
    AuxCompilationResult,
    ProofOwnershipClaimKind,
    ProofOwnershipFailure,
    ProofOwnershipMethod,
    ProofOwnershipResolution,
    ProofOwnershipStatus,
    ReferenceOwnerKind,
    ReferenceResolutionStatus,
    ReferenceTargetKind,
    TexDocumentPosition,
    TexDisplayDiagnostic,
    TexExtractionResult,
    TexProofCandidate,
    TexReferenceMention,
    TexReferenceTarget,
    TexSourceSpan,
    TexStatement,
    TexStatementDisplayProjection,
)


PAPER_INPUT_SCHEMA_VERSION = "production-statement-repair-paper-v1"
LABEL_SCHEMA_VERSION = "production-statement-repair-label-v1"
DECISION_SCHEMA_VERSION = "production-statement-repair-decision-v1"
REVIEW_QUEUE_SCHEMA_VERSION = "production-statement-repair-review-queue-v1"
REPLAY_SCHEMA_VERSION = "production-statement-repair-replay-v1"
RUNNER_VERSION = "production-statement-repair-replay-runner-v1"
MODULE_NAME = (
    "doc_processing.research_pipeline.s06_analysis.production_statement_repair_replay"
)

ReplaySplit = Literal["development", "confirmation"]
ReviewStatus = Literal["complete", "incomplete"]
ExpectedRepairAction = Literal["keep", "replace_from_ocr"]


def _sha256_text(value: str) -> str:
    return sha256_hex(value)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _strict_object(value: object, *, description: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{description} must be an object")
    return value


def _strict_string(value: object, *, description: str) -> str:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError(f"{description} must be a non-empty stable string")
    return value


def _optional_string(value: object, *, description: str) -> str | None:
    if value is None:
        return None
    return _strict_string(value, description=description)


def _strict_bool(value: object, *, description: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{description} must be boolean")
    return value


def _optional_bool(value: object, *, description: str) -> bool | None:
    if value is None:
        return None
    return _strict_bool(value, description=description)


def _strict_int(value: object, *, description: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{description} must be a non-negative integer")
    return value


def _optional_int(value: object, *, description: str) -> int | None:
    if value is None:
        return None
    return _strict_int(value, description=description)


def _span_from_payload(value: object, *, description: str) -> TextSpan | None:
    if value is None:
        return None
    if (
        not isinstance(value, list)
        or len(value) != 2
        or any(isinstance(item, bool) or not isinstance(item, int) for item in value)
    ):
        raise ValueError(f"{description} must be [start, end] or null")
    if value[0] < 0 or value[0] >= value[1]:
        raise ValueError(f"{description} must be non-empty and ordered")
    return TextSpan(value[0], value[1])


def _span_payload(span: TextSpan | None) -> list[int] | None:
    return [span.start, span.end] if span is not None else None


def _string_tuple(value: object, *, description: str) -> tuple[str, ...]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ValueError(f"{description} must be an array of strings")
    return tuple(value)


def _source_span_from_payload(value: object, *, description: str) -> TexSourceSpan:
    payload = _strict_object(value, description=description)
    expected = {"source_file", "char_start", "char_end", "line_start", "line_end"}
    if set(payload) != expected:
        raise ValueError(f"{description} has an invalid vocabulary")
    return TexSourceSpan(
        source_file=_strict_string(
            payload["source_file"], description=f"{description} source file"
        ),
        char_start=_strict_int(
            payload["char_start"], description=f"{description} character start"
        ),
        char_end=_strict_int(
            payload["char_end"], description=f"{description} character end"
        ),
        line_start=_strict_int(
            payload["line_start"], description=f"{description} line start"
        ),
        line_end=_strict_int(
            payload["line_end"], description=f"{description} line end"
        ),
    )


def _document_position_from_payload(
    value: object, *, description: str
) -> TexDocumentPosition | None:
    if value is None:
        return None
    payload = _strict_object(value, description=description)
    expected = {"segment_order", "char_offset", "source_occurrence"}
    if set(payload) != expected:
        raise ValueError(f"{description} has an invalid vocabulary")
    return TexDocumentPosition(
        segment_order=_strict_int(
            payload["segment_order"], description=f"{description} segment order"
        ),
        char_offset=_strict_int(
            payload["char_offset"], description=f"{description} character offset"
        ),
        source_occurrence=_strict_int(
            payload["source_occurrence"],
            description=f"{description} source occurrence",
        ),
    )


def _proof_ownership_from_payload(value: object) -> ProofOwnershipResolution:
    payload = _strict_object(value, description="proof ownership")
    expected = {
        "status",
        "claim_kind",
        "owner_statement_id",
        "method",
        "failure",
        "raw_claim",
        "claim_labels",
        "claim_type",
        "claim_number",
    }
    if set(payload) != expected:
        raise ValueError("proof ownership has an invalid vocabulary")
    return ProofOwnershipResolution(
        status=cast(
            ProofOwnershipStatus,
            _strict_string(payload["status"], description="proof ownership status"),
        ),
        claim_kind=cast(
            ProofOwnershipClaimKind,
            _strict_string(payload["claim_kind"], description="proof claim kind"),
        ),
        owner_statement_id=_optional_string(
            payload["owner_statement_id"], description="proof owner statement"
        ),
        method=cast(
            ProofOwnershipMethod | None,
            _optional_string(payload["method"], description="proof ownership method"),
        ),
        failure=cast(
            ProofOwnershipFailure | None,
            _optional_string(payload["failure"], description="proof ownership failure"),
        ),
        raw_claim=_optional_string(payload["raw_claim"], description="proof claim"),
        claim_labels=_string_tuple(
            payload["claim_labels"], description="proof claim labels"
        ),
        claim_type=_optional_string(
            payload["claim_type"], description="proof claim type"
        ),
        claim_number=_optional_string(
            payload["claim_number"], description="proof claim number"
        ),
    )


def _is_sha256(value: str | None) -> bool:
    return bool(
        value is not None
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


@dataclass(frozen=True, slots=True)
class ReplayTexRow:
    statement: TexStatement
    display_projection: TexStatementDisplayProjection
    accepted_ocr_span: TextSpan | None

    @property
    def tex_id(self) -> str:
        return self.statement.tex_id

    @classmethod
    def from_payload(cls, value: object) -> ReplayTexRow:
        payload = _strict_object(value, description="TeX replay row")
        legacy_expected = {
            "tex_id",
            "canonical_type",
            "environment_name",
            "latex_label",
            "display_number",
            "raw_tex",
            "span",
            "source_order",
            "document_position",
            "environment_span",
            "source_labels",
            "display_projection",
            "accepted_ocr_span",
        }
        source_type_fields = {
            "source_environment",
            "source_title",
            "display_type",
            "type_mapping",
        }
        payload_fields = frozenset(payload)
        if payload_fields not in {
            frozenset(legacy_expected),
            frozenset(legacy_expected | source_type_fields),
        }:
            raise ValueError("TeX replay row has an invalid vocabulary")
        raw_tex = _strict_string(payload["raw_tex"], description="raw TeX body")
        raw_environment_span = payload["environment_span"]
        environment_span = (
            _source_span_from_payload(
                raw_environment_span, description="TeX environment span"
            )
            if raw_environment_span is not None
            else None
        )
        projection_payload = _strict_object(
            payload["display_projection"], description="TeX display projection"
        )
        projection_expected = {
            "status",
            "markdown",
            "diagnostics",
            "expanded_macros",
        }
        if set(projection_payload) != projection_expected:
            raise ValueError("TeX display projection has an invalid vocabulary")
        raw_diagnostics = projection_payload["diagnostics"]
        if not isinstance(raw_diagnostics, list):
            raise ValueError("TeX display diagnostics must be an array")
        diagnostics: list[TexDisplayDiagnostic] = []
        for raw_diagnostic in raw_diagnostics:
            diagnostic = _strict_object(
                raw_diagnostic, description="TeX display diagnostic"
            )
            if set(diagnostic) != {"code", "detail"}:
                raise ValueError("TeX display diagnostic has an invalid vocabulary")
            diagnostics.append(
                TexDisplayDiagnostic(
                    code=_strict_string(
                        diagnostic["code"], description="display diagnostic code"
                    ),
                    detail=_strict_string(
                        diagnostic["detail"], description="display diagnostic detail"
                    ),
                )
            )
        statement = TexStatement(
            tex_id=_strict_string(payload["tex_id"], description="TeX identity"),
            canonical_type=_strict_string(
                payload["canonical_type"], description="TeX canonical type"
            ),
            environment_name=_strict_string(
                payload["environment_name"], description="TeX environment name"
            ),
            latex_label=_optional_string(
                payload["latex_label"], description="TeX LaTeX label"
            ),
            display_number=_optional_string(
                payload["display_number"], description="TeX display number"
            ),
            raw_tex=raw_tex,
            span=_source_span_from_payload(payload["span"], description="TeX span"),
            source_order=_strict_int(
                payload["source_order"], description="TeX source order"
            ),
            document_position=_document_position_from_payload(
                payload["document_position"], description="TeX document position"
            ),
            environment_span=environment_span,
            source_labels=_string_tuple(
                payload["source_labels"], description="TeX source labels"
            ),
            source_environment=(
                _strict_string(
                    payload["source_environment"],
                    description="TeX source environment",
                )
                if source_type_fields <= payload_fields
                else None
            ),
            source_title=(
                _optional_string(
                    payload["source_title"], description="TeX source title"
                )
                if source_type_fields <= payload_fields
                else None
            ),
            display_type=(
                _strict_string(payload["display_type"], description="TeX display type")
                if source_type_fields <= payload_fields
                else None
            ),
            type_mapping=(
                cast(
                    Literal["exact", "alias", "neutral", "legacy_unknown"],
                    _strict_string(
                        payload["type_mapping"],
                        description="TeX source-type mapping",
                    ),
                )
                if source_type_fields <= payload_fields
                else "legacy_unknown"
            ),
        )
        return cls(
            statement=statement,
            display_projection=TexStatementDisplayProjection(
                status=cast(
                    Literal["rendered", "abstained"],
                    _strict_string(
                        projection_payload["status"],
                        description="display projection status",
                    ),
                ),
                markdown=_optional_string(
                    projection_payload["markdown"],
                    description="display projection Markdown",
                ),
                diagnostics=tuple(diagnostics),
                expanded_macros=_string_tuple(
                    projection_payload["expanded_macros"],
                    description="expanded macros",
                ),
            ),
            accepted_ocr_span=_span_from_payload(
                payload["accepted_ocr_span"], description="accepted OCR span"
            ),
        )


@dataclass(frozen=True, slots=True)
class ReplayProofRow:
    candidate: TexProofCandidate

    @classmethod
    def from_payload(cls, value: object) -> ReplayProofRow:
        payload = _strict_object(value, description="TeX proof replay row")
        expected = {
            "proof_id",
            "raw_tex",
            "span",
            "source_order",
            "title",
            "ownership",
            "document_position",
        }
        if set(payload) != expected:
            raise ValueError("TeX proof replay row has an invalid vocabulary")
        return cls(
            TexProofCandidate(
                proof_id=_strict_string(
                    payload["proof_id"], description="TeX proof identity"
                ),
                raw_tex=_strict_string(payload["raw_tex"], description="raw TeX proof"),
                span=_source_span_from_payload(
                    payload["span"], description="TeX proof span"
                ),
                source_order=_strict_int(
                    payload["source_order"], description="TeX proof source order"
                ),
                title=_optional_string(payload["title"], description="TeX proof title"),
                ownership=_proof_ownership_from_payload(payload["ownership"]),
                document_position=_document_position_from_payload(
                    payload["document_position"],
                    description="TeX proof document position",
                ),
            )
        )


def _projection_mention_from_payload(value: object) -> TexReferenceMention:
    payload = _strict_object(value, description="projection reference mention")
    expected = {
        "mention_id",
        "owner_kind",
        "owner_id",
        "raw_tex",
        "command",
        "labels",
        "span",
        "resolution_status",
        "target_ids",
        "citation_items",
    }
    if set(payload) != expected:
        raise ValueError("projection reference mention has an invalid vocabulary")
    return TexReferenceMention(
        mention_id=_strict_string(
            payload["mention_id"], description="reference mention identity"
        ),
        owner_kind=cast(
            ReferenceOwnerKind,
            _strict_string(payload["owner_kind"], description="reference owner kind"),
        ),
        owner_id=_strict_string(payload["owner_id"], description="reference owner"),
        raw_tex=_strict_string(payload["raw_tex"], description="raw reference"),
        command=_strict_string(payload["command"], description="reference command"),
        labels=_string_tuple(payload["labels"], description="reference labels"),
        span=_source_span_from_payload(
            payload["span"], description="reference mention span"
        ),
        resolution_status=cast(
            ReferenceResolutionStatus,
            _strict_string(
                payload["resolution_status"],
                description="reference resolution status",
            ),
        ),
        target_ids=_string_tuple(
            payload["target_ids"], description="reference target identities"
        ),
        citation_items=_string_tuple(
            payload["citation_items"], description="reference citation items"
        ),
    )


def _projection_target_from_payload(value: object) -> TexReferenceTarget:
    payload = _strict_object(value, description="projection reference target")
    expected = {
        "target_id",
        "target_kind",
        "statement_id",
        "display_number",
        "citation_marker",
    }
    if set(payload) != expected:
        raise ValueError("projection reference target has an invalid vocabulary")
    return TexReferenceTarget(
        target_id=_strict_string(
            payload["target_id"], description="reference target identity"
        ),
        target_kind=cast(
            ReferenceTargetKind,
            _strict_string(payload["target_kind"], description="reference target kind"),
        ),
        statement_id=_optional_string(
            payload["statement_id"], description="reference target statement"
        ),
        display_number=_optional_string(
            payload["display_number"], description="reference target display number"
        ),
        citation_marker=_optional_string(
            payload["citation_marker"], description="reference citation marker"
        ),
    )


@dataclass(frozen=True, slots=True)
class ReplayLlmRow:
    llm_stable_id: str
    payload: FlattenedStatement
    span: TextSpan | None

    @classmethod
    def from_payload(cls, value: object) -> ReplayLlmRow:
        payload = _strict_object(value, description="LLM replay row")
        if set(payload) != {"llm_stable_id", "payload", "span"}:
            raise ValueError("LLM replay row has an invalid vocabulary")
        stable_id = _strict_string(
            payload["llm_stable_id"], description="LLM stable identity"
        )
        raw_statement = _strict_object(
            payload["payload"], description="flattened LLM statement"
        )
        statement = FlattenedStatement.from_payload(dict(raw_statement))
        expected_id = f"{statement.part_file}#{statement.part_statement_index}"
        if stable_id != expected_id:
            raise ValueError("LLM stable identity disagrees with its flattened payload")
        return cls(
            llm_stable_id=stable_id,
            payload=statement,
            span=_span_from_payload(payload["span"], description="LLM statement span"),
        )


@dataclass(frozen=True, slots=True)
class ReplayPaper:
    paper_id: str
    split: ReplaySplit
    markdown_text: str
    tex_rows: tuple[ReplayTexRow, ...]
    proof_rows: tuple[ReplayProofRow, ...]
    projection_mentions: tuple[TexReferenceMention, ...]
    projection_targets: tuple[TexReferenceTarget, ...]
    llm_rows: tuple[ReplayLlmRow, ...]

    @classmethod
    def from_payload(cls, value: object) -> ReplayPaper:
        payload = _strict_object(value, description="paper replay input")
        expected = {
            "schema_version",
            "paper_id",
            "split",
            "markdown_text",
            "tex_rows",
            "proof_rows",
            "projection_mentions",
            "projection_targets",
            "llm_rows",
        }
        if set(payload) != expected:
            raise ValueError("paper replay input has an invalid vocabulary")
        if payload["schema_version"] != PAPER_INPUT_SCHEMA_VERSION:
            raise ValueError("paper replay input schema is unsupported")
        split = payload["split"]
        if split not in {"development", "confirmation"}:
            raise ValueError("paper replay split must be development or confirmation")
        markdown = payload["markdown_text"]
        if not isinstance(markdown, str):
            raise ValueError("paper replay Markdown must be a string")
        raw_tex = payload["tex_rows"]
        raw_proofs = payload["proof_rows"]
        raw_mentions = payload["projection_mentions"]
        raw_targets = payload["projection_targets"]
        raw_llm = payload["llm_rows"]
        if not all(
            isinstance(rows, list)
            for rows in (raw_tex, raw_proofs, raw_mentions, raw_targets, raw_llm)
        ):
            raise ValueError("paper replay rows must be arrays")
        tex_rows = tuple(ReplayTexRow.from_payload(row) for row in raw_tex)
        proof_rows = tuple(ReplayProofRow.from_payload(row) for row in raw_proofs)
        projection_mentions = tuple(
            _projection_mention_from_payload(row) for row in raw_mentions
        )
        projection_targets = tuple(
            _projection_target_from_payload(row) for row in raw_targets
        )
        llm_rows = tuple(ReplayLlmRow.from_payload(row) for row in raw_llm)
        if len({row.tex_id for row in tex_rows}) != len(tex_rows):
            raise ValueError("paper replay TeX identities must be unique")
        if len({row.llm_stable_id for row in llm_rows}) != len(llm_rows):
            raise ValueError("paper replay LLM identities must be unique")
        if tuple(row.payload.index for row in llm_rows) != tuple(range(len(llm_rows))):
            raise ValueError("paper replay LLM indices must be contiguous and ordered")
        all_spans = [
            *(row.accepted_ocr_span for row in tex_rows),
            *(row.span for row in llm_rows),
        ]
        if any(span is not None and span.end > len(markdown) for span in all_spans):
            raise ValueError("paper replay span is outside its Markdown")
        return cls(
            paper_id=_strict_string(payload["paper_id"], description="paper identity"),
            split=cast(ReplaySplit, split),
            markdown_text=markdown,
            tex_rows=tex_rows,
            proof_rows=proof_rows,
            projection_mentions=projection_mentions,
            projection_targets=projection_targets,
            llm_rows=llm_rows,
        )


@dataclass(frozen=True, slots=True)
class ReplayLabel:
    paper_id: str
    tex_id: str
    review_status: ReviewStatus
    expected_llm_stable_id: str | None
    expected_repair_action: ExpectedRepairAction | None
    expected_ocr_start_offset: int | None
    expected_ocr_end_offset: int | None
    expected_final_body_sha256: str | None
    wrong_sibling: bool | None
    wrong_occurrence: bool | None
    proof_or_equation_duplication: bool | None
    command_conflict: bool | None

    @property
    def key(self) -> tuple[str, str]:
        return self.paper_id, self.tex_id

    @classmethod
    def from_payload(cls, value: object) -> ReplayLabel:
        payload = _strict_object(value, description="production replay label")
        expected = {
            "schema_version",
            "paper_id",
            "tex_id",
            "review_status",
            "expected_llm_stable_id",
            "expected_repair_action",
            "expected_ocr_start_offset",
            "expected_ocr_end_offset",
            "expected_final_body_sha256",
            "wrong_sibling",
            "wrong_occurrence",
            "proof_or_equation_duplication",
            "command_conflict",
        }
        if set(payload) != expected:
            raise ValueError("production replay label has an invalid vocabulary")
        if payload["schema_version"] != LABEL_SCHEMA_VERSION:
            raise ValueError("production replay label schema is unsupported")
        review_status = payload["review_status"]
        if review_status not in {"complete", "incomplete"}:
            raise ValueError("production replay review status is invalid")
        action = payload["expected_repair_action"]
        if action is not None and action not in {"keep", "replace_from_ocr"}:
            raise ValueError("production replay expected repair action is invalid")
        start = _optional_int(
            payload["expected_ocr_start_offset"],
            description="expected OCR start",
        )
        end = _optional_int(
            payload["expected_ocr_end_offset"], description="expected OCR end"
        )
        body_sha = _optional_string(
            payload["expected_final_body_sha256"],
            description="expected final body digest",
        )
        llm_id = _optional_string(
            payload["expected_llm_stable_id"],
            description="expected LLM stable identity",
        )
        flags = (
            _optional_bool(payload["wrong_sibling"], description="wrong sibling"),
            _optional_bool(payload["wrong_occurrence"], description="wrong occurrence"),
            _optional_bool(
                payload["proof_or_equation_duplication"],
                description="proof or equation duplication",
            ),
            _optional_bool(payload["command_conflict"], description="command conflict"),
        )
        if (start is None) != (end is None) or (
            start is not None and end is not None and start >= end
        ):
            raise ValueError("expected OCR bounds must be paired and ordered")
        if body_sha is not None and not _is_sha256(body_sha):
            raise ValueError("expected final body digest must be lowercase SHA-256")
        if review_status == "complete":
            if any(flag is None for flag in flags):
                raise ValueError("complete labels require every structural review flag")
            if llm_id is None:
                if any(value is not None for value in (action, start, end, body_sha)):
                    raise ValueError(
                        "complete negative link labels cannot expect repair"
                    )
            elif action is None:
                raise ValueError(
                    "complete positive link labels require a repair answer"
                )
            elif action == "replace_from_ocr" and any(
                value is None for value in (start, end, body_sha)
            ):
                raise ValueError(
                    "reviewed OCR replacements require bounds and body digest"
                )
            elif action == "keep" and any(
                value is not None for value in (start, end, body_sha)
            ):
                raise ValueError(
                    "reviewed keep labels cannot carry replacement authority"
                )
        return cls(
            paper_id=_strict_string(payload["paper_id"], description="label paper"),
            tex_id=_strict_string(payload["tex_id"], description="label TeX identity"),
            review_status=cast(ReviewStatus, review_status),
            expected_llm_stable_id=llm_id,
            expected_repair_action=cast(ExpectedRepairAction | None, action),
            expected_ocr_start_offset=start,
            expected_ocr_end_offset=end,
            expected_final_body_sha256=body_sha,
            wrong_sibling=flags[0],
            wrong_occurrence=flags[1],
            proof_or_equation_duplication=flags[2],
            command_conflict=flags[3],
        )

    def to_payload(self) -> dict[str, object]:
        return {
            "schema_version": LABEL_SCHEMA_VERSION,
            "paper_id": self.paper_id,
            "tex_id": self.tex_id,
            "review_status": self.review_status,
            "expected_llm_stable_id": self.expected_llm_stable_id,
            "expected_repair_action": self.expected_repair_action,
            "expected_ocr_start_offset": self.expected_ocr_start_offset,
            "expected_ocr_end_offset": self.expected_ocr_end_offset,
            "expected_final_body_sha256": self.expected_final_body_sha256,
            "wrong_sibling": self.wrong_sibling,
            "wrong_occurrence": self.wrong_occurrence,
            "proof_or_equation_duplication": self.proof_or_equation_duplication,
            "command_conflict": self.command_conflict,
        }


def _read_jsonl(path: Path) -> list[object]:
    rows: list[object] = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number} is not valid JSON") from exc
    return rows


def load_papers(path: Path) -> tuple[ReplayPaper, ...]:
    papers = tuple(ReplayPaper.from_payload(row) for row in _read_jsonl(path))
    if not papers:
        raise ValueError("production replay requires at least one paper")
    paper_ids = [paper.paper_id for paper in papers]
    if len(paper_ids) != len(set(paper_ids)):
        overlap = sorted(
            paper_id for paper_id in set(paper_ids) if paper_ids.count(paper_id) > 1
        )
        raise ValueError(
            "development and confirmation inputs must be paper-disjoint; overlap: "
            + ", ".join(overlap)
        )
    return tuple(sorted(papers, key=lambda paper: paper.paper_id))


def load_labels(path: Path) -> tuple[ReplayLabel, ...]:
    labels = tuple(ReplayLabel.from_payload(row) for row in _read_jsonl(path))
    keys = [label.key for label in labels]
    if len(keys) != len(set(keys)):
        raise ValueError("production replay labels contain duplicate paper/TeX keys")
    return tuple(sorted(labels, key=lambda label: label.key))


def _case_id(paper_id: str, tex_id: str) -> str:
    return hashlib.sha256(
        f"{DECISION_SCHEMA_VERSION}|{paper_id}|{tex_id}".encode("utf-8")
    ).hexdigest()[:24]


def _repair_invariant_payload(payload: Mapping[str, object]) -> dict[str, object]:
    """Project fields that neither body repair nor final-union bookkeeping owns."""

    projected = {
        key: value
        for key, value in payload.items()
        if key not in {"statement", "index", "system_number"}
    }
    references = projected.get("references")
    if isinstance(references, list):
        projected["references"] = [
            {key: value for key, value in reference.items() if key != "target_identity"}
            if isinstance(reference, Mapping)
            else reference
            for reference in references
        ]
    return projected


def tex_result_from_replay(paper: ReplayPaper) -> TexExtractionResult:
    """Rebuild the typed production input from recorded canonical extraction facts."""

    source_file = "replay.tex"
    return TexExtractionResult(
        schema_version=1,
        status="available",
        selected_root=source_file,
        reachable_files=(source_file,),
        alternative_roots=(),
        source_tree_hash=_sha256_text(paper.paper_id),
        statements=tuple(row.statement for row in paper.tex_rows),
        proof_candidates=tuple(row.candidate for row in paper.proof_rows),
        reference_mentions=paper.projection_mentions,
        reference_targets=paper.projection_targets,
        aux=AuxCompilationResult(),
        statement_display_projections={
            row.tex_id: row.display_projection for row in paper.tex_rows
        },
    )


def _tex_result_from_replay(paper: ReplayPaper) -> TexExtractionResult:
    """Compatibility alias for existing focused replay tests."""

    return tex_result_from_replay(paper)


def _stable_id(payload: Mapping[str, object]) -> str | None:
    part_file = payload.get("part_file")
    part_index = payload.get("part_statement_index")
    if not isinstance(part_file, str) or not isinstance(part_index, int):
        return None
    return f"{part_file}#{part_index}"


def _is_tex_recovery(payload: Mapping[str, object]) -> bool:
    return payload.get("part_file") == "__tex_reconciliation__.json"


def _execute_once(papers: Sequence[ReplayPaper]) -> tuple[dict[str, object], ...]:
    rows: list[dict[str, object]] = []
    for paper in sorted(papers, key=lambda item: item.paper_id):
        tex_by_id = {row.tex_id: row for row in paper.tex_rows}
        llm_by_id = {row.llm_stable_id: row for row in paper.llm_rows}
        result = production_reconciler.reconcile_statements(
            [row.payload for row in paper.llm_rows],
            markdown_text=paper.markdown_text,
            tex_result=tex_result_from_replay(paper),
            llm_spans={
                row.payload.index: (
                    (row.span.start, row.span.end) if row.span is not None else None
                )
                for row in paper.llm_rows
            },
        )
        links = result.link_decisions
        linked_llm_ids = [
            link.llm_stable_id for link in links if link.llm_stable_id is not None
        ]
        one_to_one = len(linked_llm_ids) == len(set(linked_llm_ids))
        repairs = {repair.tex_id: repair for repair in result.body_repair_decisions}
        final_payloads = tuple(
            cast(Mapping[str, object], row) for row in result.statements
        )
        final_occurrences: dict[str, list[tuple[int, Mapping[str, object]]]] = {}
        for index, payload in enumerate(final_payloads):
            stable_id = _stable_id(payload)
            if stable_id is not None:
                final_occurrences.setdefault(stable_id, []).append((index, payload))
        expected_llm_ids = [row.llm_stable_id for row in paper.llm_rows]
        expected_llm_id_set = set(expected_llm_ids)
        observed_llm_ids: list[str] = []
        union_identities_valid = True
        recovery_final_indices: set[int] = set()
        for index, payload in enumerate(final_payloads):
            if _is_tex_recovery(payload):
                recovery_final_indices.add(index)
                continue
            stable_id = _stable_id(payload)
            if stable_id is None or stable_id not in expected_llm_id_set:
                union_identities_valid = False
                continue
            observed_llm_ids.append(stable_id)
        llm_rows_preserved = (
            union_identities_valid
            and observed_llm_ids == expected_llm_ids
            and all(
                len(final_occurrences.get(stable_id, ())) == 1
                for stable_id in expected_llm_ids
            )
        )
        mapping = dict(result.tex_to_final_index)
        mapping_in_bounds = (
            set(mapping).issubset(range(len(links)))
            and all(
                0 <= final_index < len(final_payloads)
                for final_index in mapping.values()
            )
            and len(set(mapping.values())) == len(mapping)
            and recovery_final_indices.issubset(mapping.values())
        )
        mapping_matches_links = mapping_in_bounds and all(
            (
                link.llm_stable_id is not None
                and len(final_occurrences.get(link.llm_stable_id, ())) == 1
                and mapping.get(tex_index)
                == final_occurrences[link.llm_stable_id][0][0]
            )
            if link.outcome == "linked"
            else (
                tex_index not in mapping
                or (
                    _is_tex_recovery(final_payloads[mapping[tex_index]])
                    and final_payloads[mapping[tex_index]].get("part_statement_index")
                    == tex_index
                )
            )
            for tex_index, link in enumerate(links)
        )
        union_digest = sha256_hex(
            canonical_json_bytes(list(final_payloads), ensure_ascii=False)
        )

        for tex_index, link in enumerate(links):
            tex = tex_by_id[link.tex_id]
            repair = repairs.get(link.tex_id)
            accepted_body: str | None = None
            if tex.accepted_ocr_span is not None:
                accepted_body = paper.markdown_text[
                    tex.accepted_ocr_span.start : tex.accepted_ocr_span.end
                ]
            final_index = mapping.get(tex_index)
            applied_payload = (
                final_payloads[final_index]
                if final_index is not None and 0 <= final_index < len(final_payloads)
                else None
            )
            final_body_value = (
                applied_payload.get("statement")
                if applied_payload is not None
                else None
            )
            final_body = (
                cast(str, final_body_value)
                if isinstance(final_body_value, str)
                else None
            )
            non_body_changed = False
            if link.llm_stable_id is not None:
                before = llm_by_id[link.llm_stable_id].payload.to_payload()
                non_body_changed = applied_payload is None or _repair_invariant_payload(
                    before
                ) != _repair_invariant_payload(applied_payload)
            exact_ocr_body = (
                repair is None
                or repair.action != "replace_from_ocr"
                or (
                    accepted_body is not None
                    and final_body == accepted_body
                    and repair.ocr_start_offset
                    == cast(TextSpan, tex.accepted_ocr_span).start
                    and repair.ocr_end_offset
                    == cast(TextSpan, tex.accepted_ocr_span).end
                )
            )
            rows.append(
                {
                    "schema_version": DECISION_SCHEMA_VERSION,
                    "case_id": _case_id(paper.paper_id, link.tex_id),
                    "paper_id": paper.paper_id,
                    "split": paper.split,
                    "link": link.to_payload(),
                    "repair": repair.to_payload() if repair is not None else None,
                    "observations": {
                        "accepted_ocr_span": _span_payload(tex.accepted_ocr_span),
                        "accepted_ocr_body_sha256": (
                            _sha256_text(accepted_body)
                            if accepted_body is not None
                            else None
                        ),
                        "final_body_sha256": (
                            _sha256_text(final_body) if final_body is not None else None
                        ),
                        "final_body_equals_whole_accepted_ocr_span": exact_ocr_body,
                        "non_body_field_changed": non_body_changed,
                        "final_union_sha256": union_digest,
                        "tex_to_final_index": final_index,
                        "ordering_or_mapping_mutation": not (
                            llm_rows_preserved and mapping_matches_links
                        ),
                        "paper_links_one_to_one": one_to_one,
                    },
                }
            )
    return tuple(
        sorted(rows, key=lambda row: (str(row["paper_id"]), str(row["case_id"])))
    )


def _jsonl_bytes(rows: Sequence[Mapping[str, object]]) -> bytes:
    return b"".join(
        canonical_json_bytes(dict(row), ensure_ascii=False) + b"\n" for row in rows
    )


def _replacement_rate(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 6) if denominator else None


def _replacement_confusion_payload(
    tp: int, fp: int, fn: int, tn: int
) -> dict[str, object]:
    return {
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "true_negative": tn,
        "precision": _replacement_rate(tp, tp + fp),
        "recall": _replacement_rate(tp, tp + fn),
    }


def _linking_payload(
    counts: ExactTargetCounts, *, true_negative: int
) -> dict[str, object]:
    rendered = counts.render()
    return {
        "true_positive": counts.true_positive,
        "false_positive": counts.false_positive,
        "false_negative": counts.false_negative,
        "true_negative": true_negative,
        **{
            key: value
            for key, value in rendered.items()
            if key not in {"true_positive", "false_positive", "false_negative"}
        },
    }


def _decision_key(row: Mapping[str, object]) -> tuple[str, str]:
    link = cast(Mapping[str, object], row["link"])
    return str(row["paper_id"]), str(link["tex_id"])


def _evaluation_indices(
    *,
    papers: Sequence[ReplayPaper],
    labels: Sequence[ReplayLabel],
    decisions: Sequence[Mapping[str, object]],
) -> tuple[
    dict[tuple[str, str], ReplaySplit],
    dict[tuple[str, str], ReplayLabel],
    dict[tuple[str, str], Mapping[str, object]],
]:
    expected_split_by_key: dict[tuple[str, str], ReplaySplit] = {}
    for paper in papers:
        for tex_row in paper.tex_rows:
            key = (paper.paper_id, tex_row.tex_id)
            if key in expected_split_by_key:
                raise ValueError(
                    "production replay selected inputs contain duplicate keys"
                )
            expected_split_by_key[key] = paper.split

    label_by_key: dict[tuple[str, str], ReplayLabel] = {}
    for label in labels:
        if label.key not in expected_split_by_key:
            raise ValueError(
                "production replay label key is outside selected inputs: "
                f"{label.paper_id}/{label.tex_id}"
            )
        if label.key in label_by_key:
            raise ValueError(
                "production replay labels contain duplicate paper/TeX keys"
            )
        label_by_key[label.key] = label

    decision_by_key: dict[tuple[str, str], Mapping[str, object]] = {}
    for decision in decisions:
        key = _decision_key(decision)
        if key not in expected_split_by_key:
            raise ValueError(
                "production replay decision key is outside selected inputs: "
                f"{key[0]}/{key[1]}"
            )
        if key in decision_by_key:
            raise ValueError(
                "production replay decisions contain duplicate paper/TeX keys"
            )
        if decision.get("split") != expected_split_by_key[key]:
            raise ValueError(
                "production replay decision split disagrees with selected input"
            )
        decision_by_key[key] = decision
    return expected_split_by_key, label_by_key, decision_by_key


def exact_target_counts_for_replay(
    labels: Mapping[tuple[str, str], ReplayLabel],
    decisions: Mapping[tuple[str, str], Mapping[str, object]],
    *,
    available_keys: Collection[tuple[str, str]],
) -> ExactTargetCounts:
    """Adapt complete replay reviews and emitted decisions to canonical scoring."""

    truths = {
        key: ExactTargetTruth(
            label.expected_llm_stable_id,
            candidate_search_exhaustive=True,
        )
        for key, label in labels.items()
        if label.review_status == "complete"
    }
    assignments = {
        key: cast(str | None, cast(Mapping[str, object], row["link"])["llm_stable_id"])
        for key, row in decisions.items()
    }
    return score_exact_targets(
        truths,
        assignments,
        available_keys=available_keys,
    )


def _replay_true_negative_count(
    labels: Mapping[tuple[str, str], ReplayLabel],
    decisions: Mapping[tuple[str, str], Mapping[str, object]],
    *,
    available_keys: Collection[tuple[str, str]],
) -> int:
    available = set(available_keys)
    return sum(
        label.review_status == "complete"
        and label.expected_llm_stable_id is None
        and key in available
        and cast(Mapping[str, object], decisions[key]["link"])["llm_stable_id"] is None
        for key, label in labels.items()
    )


def evaluate_replay(
    *,
    papers: Sequence[ReplayPaper],
    labels: Sequence[ReplayLabel],
    decisions: Sequence[Mapping[str, object]],
    deterministic: bool,
) -> tuple[dict[str, object], tuple[dict[str, object], ...]]:
    expected_split_by_key, label_by_key, decision_by_key = _evaluation_indices(
        papers=papers,
        labels=labels,
        decisions=decisions,
    )

    queue: list[dict[str, object]] = []
    for key, decision in sorted(decision_by_key.items()):
        label = label_by_key.get(key)
        if label is not None and label.review_status == "complete":
            continue
        queue.append(
            {
                "schema_version": REVIEW_QUEUE_SCHEMA_VERSION,
                "paper_id": key[0],
                "tex_id": key[1],
                "case_id": decision["case_id"],
                "reason": "review_incomplete" if label else "review_label_missing",
                "missing_review_axes": [
                    "correct_link_identity",
                    "repair_action",
                    "complete_ocr_boundary_and_body",
                    "structural_harms",
                ],
            }
        )
    for key in sorted(expected_split_by_key):
        if key in decision_by_key:
            continue
        label = label_by_key.get(key)
        queue.append(
            {
                "schema_version": REVIEW_QUEUE_SCHEMA_VERSION,
                "paper_id": key[0],
                "tex_id": key[1],
                "case_id": _case_id(*key),
                "reason": "production_decision_missing",
                "missing_review_axes": [],
                "review_status": label.review_status if label is not None else None,
            }
        )

    complete_review_count = sum(
        label_by_key[key].review_status == "complete"
        for key in decision_by_key
        if key in label_by_key
    )
    incomplete_review_count = sum(
        label_by_key[key].review_status == "incomplete"
        for key in decision_by_key
        if key in label_by_key
    )
    missing_review_label_count = sum(key not in label_by_key for key in decision_by_key)
    unreviewed_decision_count = incomplete_review_count + missing_review_label_count
    missing_production_decision_count = len(expected_split_by_key) - len(
        decision_by_key
    )
    decision_denominator = len(expected_split_by_key)
    if len(decision_by_key) + missing_production_decision_count != decision_denominator:
        raise AssertionError("production replay decision coverage invariant failed")
    if (
        complete_review_count
        + unreviewed_decision_count
        + missing_production_decision_count
        != decision_denominator
    ):
        raise AssertionError("production replay review completeness invariant failed")

    repair_tp = repair_fp = repair_fn = repair_tn = 0
    link_counts_by_split: dict[ReplaySplit, ExactTargetCounts] = {}
    link_true_negatives_by_split: dict[ReplaySplit, int] = {}
    for split in ("development", "confirmation"):
        split_keys = {
            key
            for key, expected_split in expected_split_by_key.items()
            if expected_split == split
        }
        split_labels = {
            key: label for key, label in label_by_key.items() if key in split_keys
        }
        split_decisions = {
            key: decision
            for key, decision in decision_by_key.items()
            if key in split_keys
        }
        emitted_split_keys = split_decisions.keys()
        link_counts_by_split[split] = exact_target_counts_for_replay(
            split_labels,
            split_decisions,
            available_keys=emitted_split_keys,
        )
        link_true_negatives_by_split[split] = _replay_true_negative_count(
            split_labels,
            split_decisions,
            available_keys=emitted_split_keys,
        )
    link_counts = sum_exact_target_counts(link_counts_by_split.values())
    link_true_negative = sum(link_true_negatives_by_split.values())
    repair_by_split = {
        split: {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
        for split in ("development", "confirmation")
    }
    harm_counts = {
        "wrong_sibling": 0,
        "wrong_occurrence": 0,
        "proof_or_equation_duplication": 0,
        "command_conflict": 0,
        "partial_ocr_boundary": 0,
        "wrong_final_body": 0,
        "non_body_mutation": 0,
        "final_body_not_equal_to_accepted_ocr_span": 0,
        "ordering_or_mapping_mutation": 0,
        "one_to_one_violation": 0,
        "nondeterministic_replay": 0 if deterministic else 1,
        "unreviewed_decision": unreviewed_decision_count,
    }
    complete_confirmation_replacements = 0
    confirmation_replacements = 0

    for key, row in sorted(decision_by_key.items()):
        link = cast(Mapping[str, object], row["link"])
        repair = cast(Mapping[str, object] | None, row["repair"])
        observations = cast(Mapping[str, object], row["observations"])
        predicted_link_id = cast(str | None, link["llm_stable_id"])
        predicted_replace = bool(
            repair is not None and repair["action"] == "replace_from_ocr"
        )
        if predicted_replace and row["split"] == "confirmation":
            confirmation_replacements += 1
        harm_counts["one_to_one_violation"] += int(
            observations["paper_links_one_to_one"] is not True
        )
        harm_counts["non_body_mutation"] += int(
            observations["non_body_field_changed"] is True
        )
        harm_counts["final_body_not_equal_to_accepted_ocr_span"] += int(
            predicted_replace
            and observations["final_body_equals_whole_accepted_ocr_span"] is not True
        )
        harm_counts["ordering_or_mapping_mutation"] += int(
            observations["ordering_or_mapping_mutation"] is True
        )
        label = label_by_key.get(key)
        if label is None or label.review_status != "complete":
            continue
        if predicted_replace and row["split"] == "confirmation":
            complete_confirmation_replacements += 1
        expected_link_id = label.expected_llm_stable_id
        expected_replace = (
            expected_link_id is not None
            and label.expected_repair_action == "replace_from_ocr"
        )
        span_correct = False
        body_correct = False
        if predicted_replace:
            assert repair is not None
            span_correct = (
                repair["ocr_start_offset"] == label.expected_ocr_start_offset
                and repair["ocr_end_offset"] == label.expected_ocr_end_offset
            )
            body_correct = (
                observations["final_body_sha256"] == label.expected_final_body_sha256
                and observations["final_body_equals_whole_accepted_ocr_span"] is True
            )
        proposal_correct = (
            predicted_replace
            and expected_replace
            and predicted_link_id == expected_link_id
            and span_correct
            and body_correct
        )
        if proposal_correct:
            repair_tp += 1
            repair_by_split[row["split"]]["tp"] += 1  # type: ignore[index]
        elif predicted_replace and expected_replace:
            repair_fp += 1
            repair_fn += 1
            repair_by_split[row["split"]]["fp"] += 1  # type: ignore[index]
            repair_by_split[row["split"]]["fn"] += 1  # type: ignore[index]
        elif predicted_replace:
            repair_fp += 1
            repair_by_split[row["split"]]["fp"] += 1  # type: ignore[index]
        elif expected_replace:
            repair_fn += 1
            repair_by_split[row["split"]]["fn"] += 1  # type: ignore[index]
        else:
            repair_tn += 1
            repair_by_split[row["split"]]["tn"] += 1  # type: ignore[index]
        if predicted_replace:
            harm_counts["wrong_sibling"] += int(label.wrong_sibling is True)
            harm_counts["wrong_occurrence"] += int(label.wrong_occurrence is True)
            harm_counts["proof_or_equation_duplication"] += int(
                label.proof_or_equation_duplication is True
            )
            harm_counts["command_conflict"] += int(label.command_conflict is True)
            harm_counts["partial_ocr_boundary"] += int(
                expected_replace and not span_correct
            )
            harm_counts["wrong_final_body"] += int(
                expected_replace
                and observations["final_body_sha256"]
                != label.expected_final_body_sha256
            )

    status = "complete" if not queue else "evaluation_incomplete"
    split_results: dict[str, object] = {}
    for split in ("development", "confirmation"):
        split_keys = {
            key
            for key, row_split in expected_split_by_key.items()
            if row_split == split
        }
        split_decisions = split_keys & decision_by_key.keys()
        split_complete = {
            key
            for key in split_decisions
            if key in label_by_key and label_by_key[key].review_status == "complete"
        }
        split_link_counts = link_counts_by_split[split]
        repair_counts = repair_by_split[split]
        split_results[split] = {
            "selected_paper_count": len(
                {paper.paper_id for paper in papers if paper.split == split}
            ),
            "replayed_paper_count": len({key[0] for key in split_decisions}),
            "decision_denominator": len(split_keys),
            "complete_review_count": len(split_complete),
            "linking": _linking_payload(
                split_link_counts,
                true_negative=link_true_negatives_by_split[split],
            ),
            "replacement": _replacement_confusion_payload(
                repair_counts["tp"],
                repair_counts["fp"],
                repair_counts["fn"],
                repair_counts["tn"],
            ),
        }
    aggregate: dict[str, object] = {
        "schema_version": REPLAY_SCHEMA_VERSION,
        "evaluation_status": status,
        "deterministic_replay": deterministic,
        "completeness": {
            "selected_paper_count": len(papers),
            "replayed_paper_count": len({row["paper_id"] for row in decisions}),
            "decision_denominator": decision_denominator,
            "emitted_decision_count": len(decision_by_key),
            "complete_review_count": complete_review_count,
            "incomplete_review_count": incomplete_review_count,
            "missing_review_label_count": missing_review_label_count,
            "unreviewed_decision_count": unreviewed_decision_count,
            "missing_production_decision_count": missing_production_decision_count,
            "confirmation_replacement_count": confirmation_replacements,
            "confirmation_replacement_reviewed_count": (
                complete_confirmation_replacements
            ),
        },
        "linking": _linking_payload(
            link_counts,
            true_negative=link_true_negative,
        ),
        "replacement": _replacement_confusion_payload(
            repair_tp, repair_fp, repair_fn, repair_tn
        ),
        "splits": split_results,
        "structural_harms": harm_counts,
    }
    return aggregate, tuple(
        sorted(
            queue,
            key=lambda row: canonical_json_bytes(row, ensure_ascii=False),
        )
    )


def _assert_output_outside_inputs(
    output_dir: Path, input_roots: Sequence[Path]
) -> None:
    resolved = output_dir.resolve()
    if any(resolved.is_relative_to(root.resolve()) for root in input_roots):
        raise ValueError("production replay outputs must be outside corpus input roots")


def _markdown_report(aggregate: Mapping[str, object]) -> str:
    completeness = cast(Mapping[str, object], aggregate["completeness"])
    linking = cast(Mapping[str, object], aggregate["linking"])
    replacement = cast(Mapping[str, object], aggregate["replacement"])
    harms = cast(Mapping[str, object], aggregate["structural_harms"])
    splits = cast(Mapping[str, Mapping[str, object]], aggregate["splits"])
    lines = [
        "# Production statement repair replay",
        "",
        f"Status: `{aggregate['evaluation_status']}`.",
        f"Deterministic replay: `{aggregate['deterministic_replay']}`.",
        "",
        "## Completeness",
        "",
        f"Reviewed {completeness['complete_review_count']} of "
        f"{completeness['decision_denominator']} selected TeX rows.",
        f"Emitted decisions: {completeness['emitted_decision_count']}; "
        f"incomplete reviews: {completeness['incomplete_review_count']}; "
        f"missing labels: {completeness['missing_review_label_count']}; "
        f"missing decisions: {completeness['missing_production_decision_count']}.",
        f"Confirmation replacements reviewed: "
        f"{completeness['confirmation_replacement_reviewed_count']} of "
        f"{completeness['confirmation_replacement_count']}.",
        "",
        "## Confusion counts before rates",
        "",
        "| Question | TP | FP | FN | TN | Precision | Recall |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| Correct link | {linking['true_positive']} | {linking['false_positive']} | "
        f"{linking['false_negative']} | {linking['true_negative']} | "
        f"{linking['precision']} | {linking['recall']} |",
        f"| OCR replacement | {replacement['true_positive']} | "
        f"{replacement['false_positive']} | {replacement['false_negative']} | "
        f"{replacement['true_negative']} | {replacement['precision']} | "
        f"{replacement['recall']} |",
        "",
        "## Split confusion counts",
        "",
        "| Split | Question | TP | FP | FN | TN | Precision | Recall |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        *[
            "| "
            + " | ".join(
                (
                    split,
                    question,
                    str(counts["true_positive"]),
                    str(counts["false_positive"]),
                    str(counts["false_negative"]),
                    str(counts["true_negative"]),
                    str(counts["precision"]),
                    str(counts["recall"]),
                )
            )
            + " |"
            for split, split_payload in splits.items()
            for question, counts in (
                (
                    "Correct link",
                    cast(Mapping[str, object], split_payload["linking"]),
                ),
                (
                    "OCR replacement",
                    cast(Mapping[str, object], split_payload["replacement"]),
                ),
            )
        ],
        "",
        "## Structural observations",
        "",
        *[f"- {name}: {count}" for name, count in sorted(harms.items())],
        "",
        "Unreviewed rows are excluded from precision and remain in `review_queue.json`.",
        "",
    ]
    return "\n".join(lines)


def _module_digest(module_path: str | None) -> str:
    if module_path is None:
        raise ValueError("production replay cannot locate a source module")
    return _sha256_file(Path(module_path))


def run_replay(
    *,
    papers_path: Path,
    labels_path: Path,
    output_dir: Path,
    input_roots: Sequence[Path],
    run_id: str,
    code_version: str,
    exclusions: Sequence[str],
    reproduction_command: str,
) -> dict[str, object]:
    if not run_id.strip() or not code_version.strip():
        raise ValueError("production replay requires fixed run and code identities")
    if not reproduction_command.strip():
        raise ValueError("production replay requires an exact reproduction command")
    if len(set(exclusions)) != len(exclusions) or any(
        not item.strip() for item in exclusions
    ):
        raise ValueError("production replay exclusions must be non-empty and unique")
    roots = tuple(input_roots) + (papers_path.parent, labels_path.parent)
    _assert_output_outside_inputs(output_dir, roots)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            "production replay output is immutable and already exists"
        )

    papers = load_papers(papers_path)
    labels = load_labels(labels_path)
    first = _execute_once(papers)
    second = _execute_once(papers)
    deterministic = _jsonl_bytes(first) == _jsonl_bytes(second)
    aggregate, queue = evaluate_replay(
        papers=papers,
        labels=labels,
        decisions=first,
        deterministic=deterministic,
    )
    manifest = {
        "schema_version": REPLAY_SCHEMA_VERSION,
        "run_id": run_id,
        "code_version": code_version,
        "runner_version": RUNNER_VERSION,
        "linker_version": production_linker.STATEMENT_LINKER_VERSION,
        "repair_version": production_repair.STATEMENT_BODY_REPAIR_VERSION,
        "statement_linking_provenance": {
            "linker_version": production_linker.STATEMENT_LINKER_VERSION,
            "preparation_version": matching_content.STATEMENT_PREPARATION_VERSION,
            "evidence_version": matching_identity.STATEMENT_PAIR_EVIDENCE_VERSION,
            "algorithm_version": (
                matching_alignment.STATEMENT_ALIGNMENT_ALGORITHM_VERSION
            ),
        },
        "inputs": [
            {
                "name": papers_path.name,
                "role": "bounded_paper_evidence_jsonl",
                "sha256": _sha256_file(papers_path),
            },
            {
                "name": labels_path.name,
                "role": "reviewed_labels_jsonl",
                "sha256": _sha256_file(labels_path),
            },
        ],
        "code_digests": {
            "runner": _sha256_file(Path(__file__)),
            "reconciler": _module_digest(production_reconciler.__file__),
            "statement_linker": _module_digest(production_linker.__file__),
            "statement_alignment": _module_digest(matching_alignment.__file__),
            "statement_identity": _module_digest(matching_identity.__file__),
            "statement_body_repair": _module_digest(production_repair.__file__),
        },
        "splits": {
            "development": sorted(
                paper.paper_id for paper in papers if paper.split == "development"
            ),
            "confirmation": sorted(
                paper.paper_id for paper in papers if paper.split == "confirmation"
            ),
            "paper_overlap": [],
        },
        "exclusions": sorted(exclusions),
        "reproduction_command": reproduction_command.strip(),
    }
    ordered_labels = [label.to_payload() for label in labels]
    artifacts: dict[str, bytes] = {
        "manifest.json": canonical_json_bytes(manifest, ensure_ascii=False) + b"\n",
        "labels.json": canonical_json_bytes(
            {"schema_version": LABEL_SCHEMA_VERSION, "rows": ordered_labels},
            ensure_ascii=False,
        )
        + b"\n",
        "decisions.json": canonical_json_bytes(
            {"schema_version": DECISION_SCHEMA_VERSION, "rows": list(first)},
            ensure_ascii=False,
        )
        + b"\n",
        "review_queue.json": canonical_json_bytes(
            {"schema_version": REVIEW_QUEUE_SCHEMA_VERSION, "rows": list(queue)},
            ensure_ascii=False,
        )
        + b"\n",
        "aggregate.json": canonical_json_bytes(aggregate, ensure_ascii=False) + b"\n",
        "report.md": _markdown_report(aggregate).encode("utf-8"),
        "reproduce.txt": (reproduction_command.strip() + "\n").encode("utf-8"),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, content in checksummed_output_bundle(artifacts).items():
        (output_dir / name).write_bytes(content)
    return aggregate


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--papers-jsonl", type=Path, required=True)
    parser.add_argument("--labels-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--input-root", type=Path, action="append", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--code-version", required=True)
    parser.add_argument("--exclusion", action="append", default=[])
    parser.add_argument("--reproduction-command")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    values = list(argv) if argv is not None else sys.argv[1:]
    command = args.reproduction_command or " ".join(
        shlex.quote(value) for value in [sys.executable, "-m", MODULE_NAME, *values]
    )
    run_replay(
        papers_path=args.papers_jsonl,
        labels_path=args.labels_jsonl,
        output_dir=args.output_dir,
        input_roots=args.input_root,
        run_id=args.run_id,
        code_version=args.code_version,
        exclusions=args.exclusion,
        reproduction_command=command,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "DECISION_SCHEMA_VERSION",
    "LABEL_SCHEMA_VERSION",
    "PAPER_INPUT_SCHEMA_VERSION",
    "REPLAY_SCHEMA_VERSION",
    "ReplayLabel",
    "ReplayPaper",
    "exact_target_counts_for_replay",
    "evaluate_replay",
    "load_labels",
    "load_papers",
    "main",
    "run_replay",
    "tex_result_from_replay",
]
