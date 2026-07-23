"""Explicit terminal projection to the historical ``statements.json`` schema."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Literal, NotRequired, TypedDict

from doc_processing.latex_utils.references.commands import LABEL_RE
from doc_processing.latex_utils.references.normalization import (
    normalize_reference_label_canonical,
    normalize_source_label_key,
)
from doc_processing.tex_source.contracts import (
    AuxCompilationSummary,
    TexExtractionResult,
    TexReferenceMention,
    TexReferenceTarget,
)


class LegacyAuxPayload(TypedDict):
    available: bool
    engine: str | None
    attempts: int
    had_errors: bool


class LegacyReferencePayload(TypedDict):
    raw: str
    kind: str
    citation: str | None
    target: str | None
    candidate_count: int
    resolution_status: str
    orphaned: bool
    orphan_reason: str | None
    ref_scope: str
    out_of_scope_reason: str | None
    citation_statement_type: NotRequired[str]
    citation_statement_number: NotRequired[str]
    citation_locator: NotRequired[str]
    citation_statement_name: NotRequired[str]
    citation_items: NotRequired[list[str]]
    confidence_tier: NotRequired[str]
    target_collection: NotRequired[str | None]
    target_index: NotRequired[int | None]


class LegacyLineContext(TypedDict, total=False):
    prev: str
    line: str
    next: str


class LegacyEquationRefObject(TypedDict):
    index: int
    object_type: Literal["equation"]
    provenance: str
    display_number: str | None
    latex_label: str | None
    source_file: str | None
    source_file_rel: str | None
    line_number: int | None
    line_context: LegacyLineContext | None
    content_excerpt: str | None


class LegacyLabelRefObject(TypedDict):
    index: int
    object_type: Literal["label"]
    provenance: str
    latex_label: str | None
    source_file: str | None
    source_file_rel: str | None
    line_number: int | None
    line_context: LegacyLineContext | None
    content_excerpt: str | None


class LegacyBibliographyRefObject(TypedDict):
    index: int
    object_type: Literal["bibliography"]
    provenance: str
    bib_key: str | None
    citation_marker: str | None
    entry_text: str | None
    source_file: str | None
    source_file_rel: str | None


LegacyRefObject = (
    LegacyEquationRefObject | LegacyLabelRefObject | LegacyBibliographyRefObject
)


class LegacyStatementPayload(TypedDict):
    type: str
    label: str | None
    statement: str
    proof: str | None
    source_file: str
    source_file_rel: str
    line_number: int
    index: int
    references: list[LegacyReferencePayload]


class LegacyPayload(TypedDict):
    paper_id: str
    source_files: list[str]
    source_files_rel: list[str]
    statements: list[LegacyStatementPayload]
    ref_objects: list[LegacyRefObject]
    aux_compile: LegacyAuxPayload


LegacyTargetProjection = Literal["statements", "ref_objects", "omit"]
_COMMAND_ARGUMENT_RE = re.compile(r"\\[A-Za-z]+\*?\s*\{([^{}]*)\}")


def _legacy_target_projection(target: TexReferenceTarget) -> LegacyTargetProjection:
    """Exhaustively map canonical target kinds to historical collections."""

    match target.target_kind:
        case "statement":
            return "statements"
        case "equation":
            return "statements" if target.statement_id is not None else "ref_objects"
        case "bibliography" | "label":
            return "ref_objects"
        case "non_math" | "figure" | "table" | "section" | "item":
            return "omit"


def _target_identity(target: TexReferenceTarget) -> tuple[object, ...]:
    source_file = Path(target.source_file_rel).name if target.source_file_rel else None
    if target.target_kind == "bibliography":
        return ("bibliography", target.bibliography_key)
    if target.target_kind == "equation":
        return (
            "equation",
            target.source_file_rel,
            target.line_number,
            target.display_number,
            target.latex_label,
            source_file,
        )
    if target.target_kind == "label":
        return (
            "label",
            target.latex_label,
            source_file,
            target.source_file_rel,
            target.line_number,
        )
    raise ValueError(f"target kind {target.target_kind!r} is not a legacy ref_object")


def _line_context(target: TexReferenceTarget) -> LegacyLineContext | None:
    if target.line_context is None:
        return None
    return {
        key: value
        for key in ("prev", "line", "next")
        if isinstance((value := target.line_context.get(key)), str)
    }


def _legacy_target_payload(
    target: TexReferenceTarget, *, index: int
) -> LegacyRefObject:
    provenance = target.provenance or "source_registry"
    source_file = Path(target.source_file_rel).name if target.source_file_rel else None
    if target.target_kind == "bibliography":
        return {
            "index": index,
            "object_type": "bibliography",
            "provenance": provenance,
            "bib_key": target.bibliography_key,
            "citation_marker": target.citation_marker,
            "entry_text": target.raw_tex,
            "source_file": source_file,
            "source_file_rel": target.source_file_rel,
        }
    common = {
        "index": index,
        "provenance": provenance,
        "latex_label": normalize_reference_label_canonical(target.latex_label),
        "source_file": source_file,
        "source_file_rel": target.source_file_rel,
        "line_number": target.line_number,
        "line_context": _line_context(target),
        "content_excerpt": target.content_excerpt,
    }
    if target.target_kind == "equation":
        return {
            **common,
            "object_type": "equation",
            "display_number": target.display_number,
        }
    if target.target_kind == "label":
        return {**common, "object_type": "label"}
    raise ValueError(f"target kind {target.target_kind!r} is not a legacy ref_object")


def _legacy_mention_payload(
    mention: TexReferenceMention,
) -> LegacyReferencePayload:
    raw = mention.raw_tex
    if (
        len(mention.labels) == 1
        and mention.command
        and ("," in raw or mention.citation_items)
    ):
        matched_argument = _COMMAND_ARGUMENT_RE.search(raw)
        raw_label = (
            next(
                (
                    item.strip()
                    for item in matched_argument.group(1).split(",")
                    if normalize_source_label_key(item) == mention.labels[0]
                ),
                mention.labels[0],
            )
            if matched_argument is not None
            else mention.labels[0]
        )
        raw = f"\\{mention.command}{{{raw_label}}}"
    payload: LegacyReferencePayload = {
        "raw": raw,
        "kind": mention.kind,
        "citation": mention.citation,
        "target": None,
        "candidate_count": (
            0
            if mention.resolution_status == "out_of_scope"
            else mention.candidate_count
        ),
        "resolution_status": (
            mention.resolution_status
            if mention.resolution_status in {"linked", "out_of_scope"}
            else "unlinked"
        ),
        "orphaned": mention.resolution_status != "linked",
        "orphan_reason": (
            None
            if mention.resolution_status == "linked"
            else "out_of_scope"
            if mention.resolution_status == "out_of_scope"
            else mention.resolution_reason
        ),
        "ref_scope": "non_math" if mention.scope_reason is not None else "math",
        "out_of_scope_reason": mention.scope_reason,
    }
    if mention.kind == "semantic":
        if mention.ref_type is not None:
            payload["citation_statement_type"] = mention.ref_type
        if mention.locator is not None:
            payload["citation_statement_number"] = mention.locator
            payload["citation_locator"] = mention.locator
        if mention.citation_statement_name is not None:
            payload["citation_statement_name"] = mention.citation_statement_name
        if len(mention.citation_items) > 1:
            payload["citation_items"] = list(mention.citation_items)
    if mention.locator is not None and mention.kind != "semantic":
        payload["target"] = mention.locator
    if mention.confidence_tier is not None:
        payload["confidence_tier"] = mention.confidence_tier
    return payload


def _ordered_unique_references(
    references: list[LegacyReferencePayload],
) -> list[LegacyReferencePayload]:
    """Reproduce the historical extractor's command/text/citation phases."""

    unique: list[LegacyReferencePayload] = []
    seen: set[tuple[object, ...]] = set()
    for reference in references:
        identity = (
            reference.get("raw"),
            reference.get("kind"),
            reference.get("citation"),
            reference.get("target"),
            reference.get("target_collection"),
            reference.get("target_index"),
        )
        if identity in seen:
            continue
        seen.add(identity)
        unique.append(reference)

    def phase(reference: LegacyReferencePayload) -> int:
        raw = reference.get("raw")
        if reference.get("citation") is not None:
            return 2
        if isinstance(raw, str) and raw.startswith("\\"):
            return 0
        return 1

    return sorted(unique, key=phase)


def _legacy_aux_payload(summary: AuxCompilationSummary) -> LegacyAuxPayload:
    return {
        "available": summary.available,
        "engine": summary.engine,
        "attempts": summary.attempts,
        "had_errors": summary.had_errors,
    }


def legacy_payload_from_result(
    result: TexExtractionResult,
    *,
    paper_id: str,
    aux_summary: AuxCompilationSummary | None = None,
) -> LegacyPayload:
    proof_owner = {
        proof.proof_id: proof.ownership.owner_statement_id
        for proof in result.proof_candidates
        if proof.ownership.status == "resolved"
        and proof.ownership.claim_kind == "structural"
    }
    statement_position = {
        statement.tex_id: index for index, statement in enumerate(result.statements)
    }
    aux_labels = {
        normalized: str(number)
        for label, number in result.aux.label_to_display_number.items()
        if (normalized := normalize_source_label_key(label))
    }
    legacy_statement_number: dict[str, str | None] = {}
    for statement in result.statements:
        number = statement.display_number
        for raw_label in LABEL_RE.findall(statement.raw_tex):
            normalized = normalize_source_label_key(raw_label)
            if normalized in aux_labels:
                number = aux_labels[normalized]
        legacy_statement_number[statement.tex_id] = number
    target_by_id = {target.target_id: target for target in result.reference_targets}
    ref_objects: list[LegacyRefObject] = []
    ref_object_index_by_identity: dict[tuple[object, ...], int] = {}

    def intern_target(target: TexReferenceTarget) -> int:
        identity = _target_identity(target)
        target_index = ref_object_index_by_identity.get(identity)
        if target_index is None:
            target_index = len(ref_objects)
            ref_object_index_by_identity[identity] = target_index
            ref_objects.append(_legacy_target_payload(target, index=target_index))
        return target_index

    statements: list[LegacyStatementPayload] = []
    for index, statement in enumerate(result.statements):
        references: list[LegacyReferencePayload] = []
        for mention in result.reference_mentions:
            owner_statement_id = (
                proof_owner.get(mention.owner_id)
                if mention.owner_kind == "proof"
                else mention.owner_id
            )
            if owner_statement_id != statement.tex_id:
                continue
            payload = _legacy_mention_payload(mention)
            if mention.target_ids and mention.resolution_status == "linked":
                target = target_by_id[mention.target_ids[0]]
                if (
                    target.statement_id == statement.tex_id
                    and target.target_kind == "statement"
                ):
                    continue
                projection = _legacy_target_projection(target)
                if projection == "statements":
                    if target.statement_id is None:
                        raise ValueError(
                            "historical statement projection requires a statement owner"
                        )
                    payload["target_collection"] = "statements"
                    payload["target_index"] = statement_position[target.statement_id]
                    payload["target"] = legacy_statement_number[target.statement_id]
                elif projection == "ref_objects":
                    payload["target_collection"] = "ref_objects"
                    payload["target_index"] = intern_target(target)
                    payload["target"] = None
                else:
                    continue
                payload["orphaned"] = False
                payload["orphan_reason"] = None
            else:
                payload["target_collection"] = None
                payload["target_index"] = None
            references.append(payload)
        references = _ordered_unique_references(references)
        proof = next(
            (
                candidate.raw_tex
                for candidate in result.proof_candidates
                if proof_owner.get(candidate.proof_id) == statement.tex_id
            ),
            None,
        )
        statements.append(
            {
                "index": index,
                "type": statement.canonical_type,
                "label": statement.latex_label,
                "statement": statement.raw_tex,
                "proof": proof,
                "source_file": Path(statement.span.source_file).name,
                "source_file_rel": statement.span.source_file,
                "line_number": (
                    statement.environment_span.line_start
                    if statement.environment_span is not None
                    else statement.span.line_start
                ),
                "references": references,
            }
        )

    return {
        "paper_id": paper_id,
        "source_files": [Path(path).name for path in result.reachable_files],
        "source_files_rel": list(result.reachable_files),
        "statements": statements,
        "ref_objects": ref_objects,
        "aux_compile": _legacy_aux_payload(
            aux_summary or AuxCompilationSummary.from_result(result.aux)
        ),
    }


__all__ = [
    "LegacyAuxPayload",
    "LegacyBibliographyRefObject",
    "LegacyEquationRefObject",
    "LegacyLabelRefObject",
    "LegacyPayload",
    "LegacyRefObject",
    "LegacyReferencePayload",
    "LegacyStatementPayload",
    "legacy_payload_from_result",
]
