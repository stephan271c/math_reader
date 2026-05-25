"""drop artifact resolved statements json

Revision ID: 0022_drop_artifact_resolved_statements_json
Revises: 0021_remove_programmatic_reference_app_schema
Create Date: 2026-05-24 00:00:00.000000
"""

from __future__ import annotations

from bisect import bisect_right
import hashlib
import json
import re
from typing import Any
from uuid import uuid4

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0022_drop_artifact_resolved_statements_json"
down_revision = "0021_remove_programmatic_reference_app_schema"
branch_labels = None
depends_on = None


STATEMENT_AUDIT_FIELDS = frozenset({"programmatic_references", "reference_audit"})
SUMMARY_AUDIT_FIELDS = frozenset(
    {
        "programmatic_reference_total",
        "structured_comparable_reference_total",
        "exact_match_total",
        "same_type_wrong_locator_total",
        "same_locator_wrong_type_total",
        "ambiguous_total",
        "structured_only_total",
        "programmatic_only_total",
    }
)
TYPE_ALIASES = {
    "algorithm": "algorithm",
    "alg": "algorithm",
    "algo": "algorithm",
    "assumption": "assumption",
    "assump": "assumption",
    "claim": "claim",
    "conjecture": "conjecture",
    "conj": "conjecture",
    "corollary": "corollary",
    "cor": "corollary",
    "coro": "corollary",
    "definition": "definition",
    "defn": "definition",
    "def": "definition",
    "example": "example",
    "ex": "example",
    "exercise": "exercise",
    "lemma": "lemma",
    "lem": "lemma",
    "notation": "notation",
    "notn": "notation",
    "observation": "observation",
    "obs": "observation",
    "problem": "problem",
    "prob": "problem",
    "proposition": "proposition",
    "prop": "proposition",
    "remark": "remark",
    "rem": "remark",
    "theorem": "theorem",
    "thm": "theorem",
}


def _json_type(dialect_name: str):
    if dialect_name == "postgresql":
        return postgresql.JSONB()
    return sa.JSON()


def _document_artifacts_table(json_type: sa.types.TypeEngine[Any]):
    return sa.table(
        "document_artifacts",
        sa.column("document_id", sa.Uuid()),
        sa.column("ocr_markdown", sa.Text()),
        sa.column("resolved_statements_json", json_type),
    )


def _document_statements_table(json_type: sa.types.TypeEngine[Any]):
    return sa.table(
        "document_statements",
        sa.column("id", sa.Uuid()),
        sa.column("document_id", sa.Uuid()),
        sa.column("statement_index", sa.Integer()),
        sa.column("statement_type", sa.String(length=64)),
        sa.column("author_label", sa.String(length=255)),
        sa.column("system_number", sa.String(length=255)),
        sa.column("statement_text", sa.Text()),
        sa.column("proof_text", sa.Text()),
        sa.column("markdown_start_offset", sa.Integer()),
        sa.column("markdown_end_offset", sa.Integer()),
        sa.column("markdown_start_line", sa.Integer()),
        sa.column("markdown_end_line", sa.Integer()),
        sa.column("page_start_index", sa.Integer()),
        sa.column("page_end_index", sa.Integer()),
        sa.column("page_indices_json", json_type),
        sa.column("pdf_regions_json", json_type),
        sa.column("line_regions_json", json_type),
        sa.column("proof_markdown_start_offset", sa.Integer()),
        sa.column("proof_markdown_end_offset", sa.Integer()),
        sa.column("proof_markdown_start_line", sa.Integer()),
        sa.column("proof_markdown_end_line", sa.Integer()),
        sa.column("proof_page_start_index", sa.Integer()),
        sa.column("proof_page_end_index", sa.Integer()),
        sa.column("proof_page_indices_json", json_type),
        sa.column("proof_pdf_regions_json", json_type),
        sa.column("proof_line_regions_json", json_type),
        sa.column("equations_json", json_type),
        sa.column("references_json", json_type),
        sa.column("used_by_json", json_type),
        sa.column("source_resolved_statements_sha256", sa.String(length=64)),
    )


def _document_statement_labels_table():
    return sa.table(
        "document_statement_labels",
        sa.column("document_statement_id", sa.Uuid()),
        sa.column("label_kind", sa.String(length=32)),
        sa.column("normalized_type", sa.String(length=64)),
        sa.column("normalized_label", sa.String(length=255)),
        sa.column("document_id", sa.Uuid()),
    )


def _strip_nul_chars(value: Any) -> Any:
    if isinstance(value, str):
        return value.replace("\x00", "")
    if isinstance(value, list):
        return [_strip_nul_chars(item) for item in value]
    if isinstance(value, dict):
        return {
            _strip_nul_chars(key): _strip_nul_chars(item) for key, item in value.items()
        }
    return value


def _sanitize_resolved_statements(payload: Any) -> dict[str, Any] | None:
    sanitized = _strip_nul_chars(payload)
    if not isinstance(sanitized, dict):
        return None

    app_payload = dict(sanitized)
    statements = app_payload.get("statements")
    if isinstance(statements, list):
        app_payload["statements"] = [
            {
                key: value
                for key, value in statement.items()
                if key not in STATEMENT_AUDIT_FIELDS
            }
            if isinstance(statement, dict)
            else statement
            for statement in statements
        ]

    summary = app_payload.get("summary")
    if isinstance(summary, dict):
        app_payload["summary"] = {
            key: value
            for key, value in summary.items()
            if key not in SUMMARY_AUDIT_FIELDS
        }
    return app_payload


def _canonical_json_sha256(payload: Any) -> str | None:
    if payload is None:
        return None
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _int_or_none(value: Any) -> int | None:
    return value if isinstance(value, int) else None


def _strict_int_or_none(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _str_or_none(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def _list_or_none(value: Any) -> list[Any] | None:
    return value if isinstance(value, list) else None


def _dedupe_ints(values: list[int]) -> list[int]:
    output: list[int] = []
    seen: set[int] = set()
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        output.append(value)
    return output


def _reference_pointer_indices(raw_references: Any) -> list[int]:
    if not isinstance(raw_references, list):
        return []
    indices: list[int] = []
    for reference in raw_references:
        direct_index = _strict_int_or_none(reference)
        if direct_index is not None:
            indices.append(direct_index)
            continue
        if not isinstance(reference, dict):
            continue
        resolved_index = _strict_int_or_none(reference.get("resolved_index"))
        if resolved_index is not None:
            indices.append(resolved_index)
    return _dedupe_ints(indices)


def _used_by_pointer_indices(raw_used_by: Any) -> list[int]:
    if not isinstance(raw_used_by, list):
        return []
    indices: list[int] = []
    for reference in raw_used_by:
        direct_index = _strict_int_or_none(reference)
        if direct_index is not None:
            indices.append(direct_index)
            continue
        if not isinstance(reference, dict):
            continue
        source_index = _strict_int_or_none(reference.get("statement_index"))
        if source_index is not None:
            indices.append(source_index)
    return _dedupe_ints(indices)


def _list_of_dicts(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


def _number_list(value: Any) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    numbers: list[float] = []
    for item in value:
        if not isinstance(item, (int, float)):
            return None
        numbers.append(float(item))
    return numbers


def _normalize_region(region: dict[str, Any], *, source: str) -> dict[str, Any] | None:
    page_index = region.get("page_index")
    if not isinstance(page_index, int):
        page_index = region.get("page")
    if not isinstance(page_index, int):
        return None

    bbox = _number_list(region.get("bbox_2d"))
    x0 = y0 = x1 = y1 = None
    if bbox is not None:
        x0, y0, x1, y1 = bbox

    normalized: dict[str, Any] = {
        "page_index": page_index,
        "page_number": page_index + 1,
        "bbox_2d": bbox,
        "x0": x0,
        "y0": y0,
        "x1": x1,
        "y1": y1,
        "source": source,
        "confidence": region.get("confidence"),
    }
    for key in (
        "block_index",
        "global_block_index",
        "line_index",
        "global_line_index",
        "polygon",
        "text_excerpt",
        "match_mode",
        "inference_reason",
        "geometry_relation",
    ):
        if key in region:
            normalized[key] = region.get(key)
    return normalized


def _normalize_regions(
    regions: list[dict[str, Any]], *, source: str
) -> list[dict[str, Any]]:
    return [
        normalized
        for region in regions
        if (normalized := _normalize_region(region, source=source)) is not None
    ]


def _page_indices_from_regions(*region_groups: list[dict[str, Any]]) -> list[int]:
    page_indices: set[int] = set()
    for regions in region_groups:
        for region in regions:
            page_index = region.get("page_index")
            if isinstance(page_index, int):
                page_indices.add(page_index)
    return sorted(page_indices)


def _page_bounds(page_indices: list[int]) -> tuple[int | None, int | None]:
    return (
        page_indices[0] if page_indices else None,
        page_indices[-1] if page_indices else None,
    )


def _offset_value(payload: Any, field_name: str) -> int | None:
    if not isinstance(payload, dict):
        return None
    return _int_or_none(payload.get(field_name))


def _line_starts(markdown_text: Any) -> list[int] | None:
    if not isinstance(markdown_text, str):
        return None
    return [0] + [match.end() for match in re.finditer(r"\n", markdown_text)]


def _line_number_for_offset(line_starts: list[int], offset: int) -> int:
    return bisect_right(line_starts, max(0, offset)) or 1


def _span_line_numbers(
    *,
    line_starts: list[int] | None,
    start: int | None,
    end: int | None,
) -> tuple[int | None, int | None]:
    if line_starts is None or start is None or end is None:
        return None, None
    return (
        _line_number_for_offset(line_starts, start),
        _line_number_for_offset(line_starts, max(start, end - 1)),
    )


def _statement_text(statement: dict[str, Any]) -> str:
    raw_statement = statement.get("statement")
    if isinstance(raw_statement, str):
        return raw_statement
    content = statement.get("content")
    return content if isinstance(content, str) else ""


def _normalize_type(raw_type: Any) -> str | None:
    if not isinstance(raw_type, str):
        return None
    compact = re.sub(r"[^a-z]", "", raw_type.lower())
    if not compact:
        return None
    if compact in TYPE_ALIASES:
        return TYPE_ALIASES[compact]
    if compact.endswith("ies") and compact[:-3] + "y" in TYPE_ALIASES:
        return TYPE_ALIASES[compact[:-3] + "y"]
    if compact.endswith("s") and compact[:-1] in TYPE_ALIASES:
        return TYPE_ALIASES[compact[:-1]]
    return None


def _normalize_label(raw_label: Any) -> str | None:
    if raw_label is None:
        return None
    text = str(raw_label).strip()
    if not text:
        return None
    pairs = {"(": ")", "[": "]", "{": "}"}
    while len(text) >= 2 and pairs.get(text[0]) == text[-1]:
        text = text[1:-1].strip()
    text = re.sub(r"\s+", "", text).lower()
    return text or None


def _build_label_rows(
    *,
    statement_id: Any,
    document_id: Any,
    statement_type: str | None,
    author_label: str | None,
    system_number: str | None,
) -> list[dict[str, Any]]:
    normalized_type = _normalize_type(statement_type)
    if not normalized_type:
        return []

    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for label_kind, raw_label in (
        ("author_label", author_label),
        ("system_number", system_number),
    ):
        normalized_label = _normalize_label(raw_label)
        if not normalized_label:
            continue
        key = (label_kind, normalized_type, normalized_label)
        if key in seen:
            continue
        seen.add(key)
        rows.append(
            {
                "document_statement_id": statement_id,
                "document_id": document_id,
                "label_kind": label_kind,
                "normalized_type": normalized_type,
                "normalized_label": normalized_label,
            }
        )
    return rows


def _backfill_legacy_artifact_json(bind, json_type: sa.types.TypeEngine[Any]) -> None:
    artifacts = _document_artifacts_table(json_type)
    statements = _document_statements_table(json_type)
    labels = _document_statement_labels_table()
    rows = bind.execute(
        sa.select(
            artifacts.c.document_id,
            artifacts.c.ocr_markdown,
            artifacts.c.resolved_statements_json,
        ).where(artifacts.c.resolved_statements_json.is_not(None))
    )
    for row in rows:
        existing_count = bind.execute(
            sa.select(sa.func.count())
            .select_from(statements)
            .where(statements.c.document_id == row.document_id)
        ).scalar_one()
        if existing_count:
            continue

        payload = _sanitize_resolved_statements(row.resolved_statements_json)
        if payload is None:
            continue
        raw_statements = payload.get("statements")
        if not isinstance(raw_statements, list):
            continue

        source_hash = _canonical_json_sha256(payload)
        line_starts = _line_starts(row.ocr_markdown)
        output_indices: set[int] = set()
        references_by_index: dict[int, list[int]] = {}
        used_by_by_index: dict[int, list[int]] = {}
        for fallback_index, raw_statement in enumerate(raw_statements):
            if not isinstance(raw_statement, dict):
                continue
            statement_index = _int_or_none(raw_statement.get("index"))
            output_index = (
                statement_index if statement_index is not None else fallback_index
            )
            output_indices.add(output_index)
            references_by_index[output_index] = _reference_pointer_indices(
                raw_statement.get("references")
            )
            used_by_by_index[output_index] = _used_by_pointer_indices(
                raw_statement.get("used_by")
            )
        references_by_index = {
            source_index: [
                target_index
                for target_index in reference_indices
                if target_index in output_indices
            ]
            for source_index, reference_indices in references_by_index.items()
        }
        used_by_by_index = {
            target_index: [
                source_index
                for source_index in source_indices
                if source_index in output_indices
            ]
            for target_index, source_indices in used_by_by_index.items()
        }
        for source_index, reference_indices in references_by_index.items():
            for target_index in reference_indices:
                used_by_by_index[target_index] = _dedupe_ints(
                    [*used_by_by_index.get(target_index, []), source_index]
                )

        for fallback_index, raw_statement in enumerate(raw_statements):
            if not isinstance(raw_statement, dict):
                continue
            document_offsets = raw_statement.get("document_offsets")
            proof_document_offsets = raw_statement.get("proof_document_offsets")
            statement_index = _int_or_none(raw_statement.get("index"))
            output_index = (
                statement_index if statement_index is not None else fallback_index
            )
            markdown_start_offset = (
                _int_or_none(raw_statement.get("markdown_start_offset"))
                if "markdown_start_offset" in raw_statement
                else _offset_value(document_offsets, "start")
            )
            markdown_end_offset = (
                _int_or_none(raw_statement.get("markdown_end_offset"))
                if "markdown_end_offset" in raw_statement
                else _offset_value(document_offsets, "end")
            )
            markdown_start_line, markdown_end_line = _span_line_numbers(
                line_starts=line_starts,
                start=markdown_start_offset,
                end=markdown_end_offset,
            )
            if markdown_start_line is None:
                markdown_start_line = _int_or_none(
                    raw_statement.get("markdown_start_line")
                )
            if markdown_end_line is None:
                markdown_end_line = _int_or_none(raw_statement.get("markdown_end_line"))

            pdf_regions = _normalize_regions(
                _list_of_dicts(
                    raw_statement.get("pdf_regions")
                    if "pdf_regions" in raw_statement
                    else raw_statement.get("highlight_regions")
                ),
                source="statement_highlight",
            )
            line_regions = _normalize_regions(
                _list_of_dicts(raw_statement.get("line_regions")),
                source="alignment",
            )
            page_indices = _page_indices_from_regions(pdf_regions, line_regions)
            page_start_index, page_end_index = _page_bounds(page_indices)

            proof_markdown_start_offset = (
                _int_or_none(raw_statement.get("proof_markdown_start_offset"))
                if "proof_markdown_start_offset" in raw_statement
                else _offset_value(proof_document_offsets, "start")
            )
            proof_markdown_end_offset = (
                _int_or_none(raw_statement.get("proof_markdown_end_offset"))
                if "proof_markdown_end_offset" in raw_statement
                else _offset_value(proof_document_offsets, "end")
            )
            proof_markdown_start_line, proof_markdown_end_line = _span_line_numbers(
                line_starts=line_starts,
                start=proof_markdown_start_offset,
                end=proof_markdown_end_offset,
            )
            if proof_markdown_start_line is None:
                proof_markdown_start_line = _int_or_none(
                    raw_statement.get("proof_markdown_start_line")
                )
            if proof_markdown_end_line is None:
                proof_markdown_end_line = _int_or_none(
                    raw_statement.get("proof_markdown_end_line")
                )

            proof_pdf_regions = _normalize_regions(
                _list_of_dicts(
                    raw_statement.get("proof_pdf_regions")
                    if "proof_pdf_regions" in raw_statement
                    else raw_statement.get("proof_highlight_regions")
                ),
                source="statement_highlight",
            )
            proof_line_regions = _normalize_regions(
                _list_of_dicts(raw_statement.get("proof_line_regions")),
                source="alignment",
            )
            proof_page_indices = _page_indices_from_regions(
                proof_pdf_regions, proof_line_regions
            )
            proof_page_start_index, proof_page_end_index = _page_bounds(
                proof_page_indices
            )
            statement_id = uuid4()
            statement_type = _str_or_none(raw_statement.get("type"))
            author_label = _str_or_none(raw_statement.get("author_label"))
            system_number = _str_or_none(raw_statement.get("system_number"))
            bind.execute(
                statements.insert().values(
                    id=statement_id,
                    document_id=row.document_id,
                    statement_index=output_index,
                    statement_type=statement_type,
                    author_label=author_label,
                    system_number=system_number,
                    statement_text=_statement_text(raw_statement),
                    proof_text=_str_or_none(raw_statement.get("proof")),
                    markdown_start_offset=markdown_start_offset,
                    markdown_end_offset=markdown_end_offset,
                    markdown_start_line=markdown_start_line,
                    markdown_end_line=markdown_end_line,
                    page_start_index=page_start_index,
                    page_end_index=page_end_index,
                    page_indices_json=page_indices,
                    pdf_regions_json=pdf_regions,
                    line_regions_json=line_regions,
                    proof_markdown_start_offset=proof_markdown_start_offset,
                    proof_markdown_end_offset=proof_markdown_end_offset,
                    proof_markdown_start_line=proof_markdown_start_line,
                    proof_markdown_end_line=proof_markdown_end_line,
                    proof_page_start_index=proof_page_start_index,
                    proof_page_end_index=proof_page_end_index,
                    proof_page_indices_json=proof_page_indices,
                    proof_pdf_regions_json=proof_pdf_regions,
                    proof_line_regions_json=proof_line_regions,
                    equations_json=_list_or_none(raw_statement.get("equations")),
                    references_json=references_by_index.get(output_index, []),
                    used_by_json=used_by_by_index.get(output_index, []),
                    source_resolved_statements_sha256=source_hash,
                )
            )
            for label_row in _build_label_rows(
                statement_id=statement_id,
                document_id=row.document_id,
                statement_type=statement_type,
                author_label=author_label,
                system_number=system_number,
            ):
                bind.execute(labels.insert().values(**label_row))


def upgrade() -> None:
    bind = op.get_bind()
    json_type = _json_type(bind.dialect.name)

    _backfill_legacy_artifact_json(bind, json_type)

    with op.batch_alter_table("document_artifacts") as batch_op:
        batch_op.drop_column("resolved_statements_json")


def downgrade() -> None:
    bind = op.get_bind()
    json_type = _json_type(bind.dialect.name)

    with op.batch_alter_table("document_artifacts") as batch_op:
        batch_op.add_column(
            sa.Column("resolved_statements_json", json_type, nullable=True)
        )
