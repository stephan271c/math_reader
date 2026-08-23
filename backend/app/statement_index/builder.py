"""Build persistable statement-index drafts from sanitized app payloads."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from app.statement_index.contracts import StatementIndexContractError
from app.statement_index.sanitization import (
    AppResolvedStatements,
    AppStatementRow,
)
from doc_processing.latex_utils.references.normalization import (
    normalize_label_canonical,
    normalize_type,
)


@dataclass(slots=True, frozen=True)
class StatementIndexInput:
    """Sanitized resolver output plus Markdown used to validate accepted spans."""

    app_resolved_statements: AppResolvedStatements
    ocr_markdown: str


@dataclass(slots=True, frozen=True)
class StatementRowDraft:
    """Persistable statement row before ORM construction.

    Markdown offsets are accepted zero-based half-open product spans.
    """

    statement_index: int
    statement_type: str
    author_label: str | None
    system_number: str
    statement_text: str
    proof_text: str | None
    markdown_start_offset: int
    markdown_end_offset: int
    proof_markdown_start_offset: int | None
    proof_markdown_end_offset: int | None
    references: list[int]


@dataclass(slots=True, frozen=True)
class StatementLabelDraft:
    """Normalized lookup label derived from one statement row draft."""

    label_kind: str
    normalized_type: str
    normalized_label: str


def build_statement_row_drafts(
    statement_input: StatementIndexInput,
) -> list[StatementRowDraft]:
    """Project canonical app rows into statement drafts for storage."""

    statement_rows = statement_input.app_resolved_statements.statement_rows()
    drafts: list[StatementRowDraft] = []
    for row in statement_rows:
        draft = _build_statement_row_draft(
            statement=row,
            ocr_markdown=statement_input.ocr_markdown,
        )
        drafts.append(draft)
    return drafts


def build_statement_label_drafts(
    row_draft: StatementRowDraft,
) -> list[StatementLabelDraft]:
    """Build normalized author/system labels used for exact name lookup."""

    normalized_statement_type = normalize_type(row_draft.statement_type)
    if not normalized_statement_type:
        return []

    rows: list[StatementLabelDraft] = []
    seen: set[tuple[str, str, str]] = set()
    for label_kind, raw_label in (
        ("author_label", row_draft.author_label),
        ("system_number", row_draft.system_number),
    ):
        normalized_label = normalize_label_canonical(raw_label)
        if not normalized_label:
            continue
        key = (label_kind, normalized_statement_type, normalized_label)
        if key in seen:
            continue
        seen.add(key)
        rows.append(
            StatementLabelDraft(
                label_kind=label_kind,
                normalized_type=normalized_statement_type,
                normalized_label=normalized_label,
            )
        )
    return rows


def link_statement_graph(
    drafts: Sequence[StatementRowDraft],
) -> list[StatementRowDraft]:
    """Validate that every normalized reference has a real document-local target."""

    known_indices = {draft.statement_index for draft in drafts}
    for source in drafts:
        for target_index in source.references:
            if target_index not in known_indices:
                raise StatementIndexContractError(
                    "Statement reference points to an unknown statement index "
                    f"source_statement_index={source.statement_index}, "
                    f"target_statement_index={target_index}."
                )
    return list(drafts)


def _build_statement_row_draft(
    *,
    statement: AppStatementRow,
    ocr_markdown: str,
) -> StatementRowDraft:
    markdown_start_offset, markdown_end_offset = _accepted_span(
        start=statement.markdown_start_offset,
        end=statement.markdown_end_offset,
        end_field="markdown_end_offset",
        ocr_markdown=ocr_markdown,
        required=True,
    )
    assert markdown_start_offset is not None and markdown_end_offset is not None
    if statement.statement_text_origin == "ocr":
        canonical_ocr_text = ocr_markdown[markdown_start_offset:markdown_end_offset]
        if statement.statement_text != canonical_ocr_text:
            raise StatementIndexContractError(
                "OCR-origin statement text must equal the complete canonical OCR "
                f"slice for statement_index={statement.statement_index}."
            )

    proof_markdown_start_offset, proof_markdown_end_offset = _accepted_span(
        start=statement.proof_markdown_start_offset,
        end=statement.proof_markdown_end_offset,
        end_field="proof_markdown_end_offset",
        ocr_markdown=ocr_markdown,
        required=statement.proof_text is not None,
    )
    if statement.proof_text is None and proof_markdown_start_offset is not None:
        raise StatementIndexContractError(
            "Proof Markdown range requires proof text for "
            f"statement_index={statement.statement_index}."
        )

    return StatementRowDraft(
        statement_index=statement.statement_index,
        statement_type=statement.statement_type,
        author_label=statement.author_label,
        system_number=statement.system_number,
        statement_text=statement.statement_text,
        proof_text=statement.proof_text,
        markdown_start_offset=markdown_start_offset,
        markdown_end_offset=markdown_end_offset,
        proof_markdown_start_offset=proof_markdown_start_offset,
        proof_markdown_end_offset=proof_markdown_end_offset,
        references=list(statement.references),
    )


def _accepted_span(
    *,
    start: int | None,
    end: int | None,
    end_field: str,
    ocr_markdown: str,
    required: bool,
) -> tuple[int | None, int | None]:
    """Validate a published half-open range against current Markdown."""

    if (start is None) != (end is None):
        raise StatementIndexContractError(
            "Published statement part Markdown range must be complete; "
            f"invalid {end_field}."
        )
    if start is None:
        if required:
            raise StatementIndexContractError(
                f"Published statement part requires an accepted Markdown range; "
                f"missing {end_field}."
            )
        return None, None
    assert end is not None
    if end > len(ocr_markdown):
        raise StatementIndexContractError(
            f"Statement row draft field {end_field} must be within OCR markdown "
            f"bounds; got {end}, length={len(ocr_markdown)}."
        )
    return start, end
