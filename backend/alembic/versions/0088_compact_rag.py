"""publish minimal RAG rows and resumable checkpoint authority

Revision ID: 0088_compact_rag
Revises: 0087_compact_statement_index
"""

from __future__ import annotations

from collections import defaultdict
import json
import math
from typing import Any, NamedTuple

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision = "0088_compact_rag"
down_revision = "0087_compact_statement_index"
branch_labels = None
depends_on = None


_ALIGNMENT_VERSION = 10
_ALIGNMENT_SHARD_VERSION = 6
_PDF_LINE_INDEX_VERSION = 2

_REMOVED_CHUNK_COLUMNS = (
    "source_offsets",
    "markdown_start_line",
    "markdown_end_line",
    "page_start_index",
    "page_end_index",
    "page_indices_json",
    "pdf_regions_json",
    "line_regions_json",
    "statement_indices_json",
    "math_spans_json",
    "is_oversized",
    "created_at",
    "updated_at",
)


def _json_type(dialect_name: str) -> sa.types.TypeEngine[Any]:
    return postgresql.JSONB() if dialect_name == "postgresql" else sa.JSON()


def _decoded(value: object) -> object:
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def _span(start: object, end: object, *, text_length: int) -> tuple[int, int] | None:
    if (
        isinstance(start, int)
        and not isinstance(start, bool)
        and isinstance(end, int)
        and not isinstance(end, bool)
        and 0 <= start < end <= text_length
    ):
        return start, end
    return None


def _source_span(value: object, *, text_length: int) -> tuple[int, int] | None:
    value = _decoded(value)
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("legacy source offsets are malformed")
    accepted = _span(value.get("start"), value.get("end"), text_length=text_length)
    if accepted is None:
        raise ValueError("legacy source offsets are invalid")
    return accepted


def _integer_list(value: object) -> list[int] | None:
    value = _decoded(value)
    if value is None:
        return None
    if not isinstance(value, list) or any(
        not isinstance(item, int) or isinstance(item, bool) or item < 0
        for item in value
    ):
        raise ValueError("legacy statement owners are malformed")
    if len(value) != len(set(value)):
        raise ValueError("legacy statement owners contain duplicates")
    return value


def _canonical_memberships(value: object) -> list[dict[str, Any]] | None:
    value = _decoded(value)
    if value is None:
        return None
    if not isinstance(value, list):
        raise ValueError("statement-part membership is malformed")
    output: list[dict[str, Any]] = []
    prior_index = -1
    for item in value:
        if not isinstance(item, dict) or set(item) != {"statement_index", "parts"}:
            raise ValueError("statement-part membership is malformed")
        statement_index = item["statement_index"]
        parts = item["parts"]
        if (
            not isinstance(statement_index, int)
            or isinstance(statement_index, bool)
            or statement_index <= prior_index
            or not isinstance(parts, list)
            or not parts
            or parts != [part for part in ("statement", "proof") if part in parts]
        ):
            raise ValueError("statement-part membership is not canonical")
        prior_index = statement_index
        output.append({"statement_index": statement_index, "parts": parts})
    return output


def _derived_memberships(
    chunk_span: tuple[int, int],
    statement_parts: list[tuple[int, str, int, int]],
) -> list[dict[str, Any]]:
    chunk_start, chunk_end = chunk_span
    parts_by_owner: dict[int, set[str]] = defaultdict(set)
    for statement_index, part, start, end in statement_parts:
        if chunk_start <= start and end <= chunk_end:
            parts_by_owner[statement_index].add(part)
    return [
        {
            "statement_index": statement_index,
            "parts": [
                part
                for part in ("statement", "proof")
                if part in parts_by_owner[statement_index]
            ],
        }
        for statement_index in sorted(parts_by_owner)
    ]


def _range_is_alignment_covered(
    markdown: str,
    mappings: list[tuple[int, int]],
    accepted: tuple[int, int],
) -> bool:
    start, end = accepted
    cursor = start
    found_geometry = False
    for map_start, map_end in sorted(mappings):
        if map_end <= cursor or map_start >= end:
            continue
        found_geometry = True
        if map_start > cursor and markdown[cursor:map_start].strip():
            return False
        cursor = max(cursor, min(end, map_end))
        if cursor >= end:
            break
    return found_geometry and (cursor >= end or not markdown[cursor:end].strip())


def _strict_nonnegative_integer(value: object, *, field: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{field} must be a non-negative integer")
    return value


def _strict_bbox(value: object, *, field: str) -> tuple[float, float, float, float]:
    if not isinstance(value, list) or len(value) != 4:
        raise ValueError(f"{field} must contain four numbers")
    if not all(
        isinstance(item, int | float)
        and not isinstance(item, bool)
        and math.isfinite(float(item))
        for item in value
    ):
        raise ValueError(f"{field} must contain four finite numbers")
    bbox = tuple(float(item) for item in value)
    if bbox[0] > bbox[2] or bbox[1] > bbox[3]:
        raise ValueError(f"{field} has inverted coordinates")
    return bbox  # type: ignore[return-value]


class _MappingGeometry(NamedTuple):
    markdown_start: int
    markdown_end: int
    page_index: int
    bbox: tuple[float, float, float, float]
    global_line_index: int | None
    block_index: int | None
    line_index: int | None


def _canonical_pdf_geometry(
    payload: object,
) -> tuple[
    set[int],
    dict[
        int,
        tuple[int, int, int, tuple[float, float, float, float]],
    ],
]:
    """Freeze canonical PDF-line hydration used by the steady resolver."""

    payload = _decoded(payload)
    if not isinstance(payload, dict):
        raise ValueError("canonical PDF line index is unavailable")
    pages = payload.get("pages")
    lines = payload.get("lines")
    if not isinstance(pages, list) or not isinstance(lines, list):
        raise ValueError("canonical PDF line index is malformed")
    page_indices: list[int] = []
    for page in pages:
        if not isinstance(page, dict):
            raise ValueError("canonical PDF page metadata is malformed")
        for field in ("width", "height"):
            dimension = page.get(field)
            if (
                not isinstance(dimension, int | float)
                or isinstance(dimension, bool)
                or not math.isfinite(float(dimension))
                or dimension < 0
            ):
                raise ValueError(f"canonical PDF page {field} must be non-negative")
        page_indices.append(
            _strict_nonnegative_integer(
                page.get("page_index"), field="canonical PDF page_index"
            )
        )
    if len(page_indices) != len(set(page_indices)):
        raise ValueError("canonical PDF line index contains duplicate pages")
    page_set = set(page_indices)
    lines_by_index: dict[
        int,
        tuple[int, int, int, tuple[float, float, float, float]],
    ] = {}
    for line in lines:
        if not isinstance(line, dict):
            raise ValueError("canonical PDF line is malformed")
        global_index = _strict_nonnegative_integer(
            line.get("global_line_index"), field="canonical global_pdf_line_index"
        )
        page_index = _strict_nonnegative_integer(
            line.get("page_index"), field="canonical line page_index"
        )
        block_index = _strict_nonnegative_integer(
            line.get("block_index"), field="canonical line block_index"
        )
        line_index = _strict_nonnegative_integer(
            line.get("line_index"), field="canonical line line_index"
        )
        if not isinstance(line.get("text"), str):
            raise ValueError("canonical PDF line text must be a string")
        if "norm" in line and not isinstance(line["norm"], str):
            raise ValueError("canonical PDF line norm must be a string")
        if page_index not in page_set:
            raise ValueError("canonical PDF line references an unknown page")
        if global_index in lines_by_index:
            raise ValueError("canonical PDF line index contains duplicate lines")
        lines_by_index[global_index] = (
            page_index,
            block_index,
            line_index,
            _strict_bbox(line.get("bbox_2d"), field="canonical PDF line bbox_2d"),
        )
    return page_set, lines_by_index


def _validated_alignment_mappings(
    payload: object,
    *,
    page_index: int,
    markdown: str,
    canonical_lines: dict[
        int,
        tuple[int, int, int, tuple[float, float, float, float]],
    ],
) -> list[_MappingGeometry]:
    """Freeze compact-shard hydration without importing mutable app code."""

    payload = _decoded(payload)
    if not isinstance(payload, dict) or set(payload) != {"version", "mappings"}:
        raise ValueError("alignment JSON has a non-canonical shape")
    if payload.get("version") != _ALIGNMENT_SHARD_VERSION:
        raise ValueError("alignment shard version is stale")
    raw_mappings = payload.get("mappings")
    if not isinstance(raw_mappings, list):
        raise ValueError("alignment mappings are malformed")
    mappings: list[_MappingGeometry] = []
    for item in raw_mappings:
        if not isinstance(item, dict) or set(item) not in (
            {"markdown_start", "markdown_end", "global_pdf_line_index"},
            {
                "markdown_start",
                "markdown_end",
                "global_pdf_line_index",
                "page_index",
                "inferred_bbox",
            },
        ):
            raise ValueError("alignment mapping has a non-canonical shape")
        start = _strict_nonnegative_integer(
            item.get("markdown_start"), field="alignment markdown_start"
        )
        end = _strict_nonnegative_integer(
            item.get("markdown_end"), field="alignment markdown_end"
        )
        if start >= end or end > len(markdown):
            raise ValueError("alignment mapping range is malformed")
        global_index = item.get("global_pdf_line_index")
        if global_index is None:
            inferred_page = _strict_nonnegative_integer(
                item.get("page_index"), field="inferred alignment page_index"
            )
            if inferred_page != page_index:
                raise ValueError("inferred alignment belongs to another page")
            mappings.append(
                _MappingGeometry(
                    start,
                    end,
                    inferred_page,
                    _strict_bbox(
                        item.get("inferred_bbox"), field="inferred alignment bbox"
                    ),
                    None,
                    None,
                    None,
                )
            )
            continue
        global_index = _strict_nonnegative_integer(
            global_index, field="alignment global_pdf_line_index"
        )
        canonical = canonical_lines.get(global_index)
        if canonical is None:
            raise ValueError("alignment references a missing canonical PDF line")
        canonical_page, block_index, line_index, bbox = canonical
        if canonical_page != page_index:
            raise ValueError("canonical PDF line belongs to another page")
        mappings.append(
            _MappingGeometry(
                start,
                end,
                canonical_page,
                bbox,
                global_index,
                block_index,
                line_index,
            )
        )
    return mappings


def _alignment_ranges(
    bind: Any,
) -> tuple[dict[Any, list[_MappingGeometry]], set[Any]]:
    mappings_by_document: dict[Any, list[_MappingGeometry]] = defaultdict(list)
    invalid: set[Any] = set()
    pages_by_document: dict[Any, set[int]] = defaultdict(set)
    expected_pages_by_document: dict[Any, set[int]] = {}
    build_ids_by_document: dict[Any, set[Any]] = defaultdict(set)
    for row in bind.execute(
        sa.text(
            "SELECT p.document_id, p.page_index, p.alignment_version, "
            "p.pipeline_generation_id AS alignment_generation_id, p.ocr_revision, "
            "p.alignment_build_id, p.alignment_json, "
            "d.pipeline_generation_id, a.ocr_revision AS source_revision, "
            "a.ocr_markdown, a.pdf_line_index_json, a.pdf_line_index_version "
            "FROM document_alignment_pages AS p "
            "JOIN documents AS d ON d.id = p.document_id "
            "JOIN document_artifacts AS a ON a.document_id = p.document_id "
            "ORDER BY p.document_id, p.page_index"
        )
    ).mappings():
        document_id = row["document_id"]
        try:
            markdown = row["ocr_markdown"]
            if not isinstance(markdown, str) or not markdown.strip():
                raise ValueError("OCR Markdown is unavailable")
            if row["pdf_line_index_version"] != _PDF_LINE_INDEX_VERSION:
                raise ValueError("canonical PDF line index version is stale")
            if (
                row["alignment_version"] != _ALIGNMENT_VERSION
                or str(row["alignment_generation_id"])
                != str(row["pipeline_generation_id"])
                or row["ocr_revision"] != row["source_revision"]
            ):
                raise ValueError("alignment row is stale")
            if row["alignment_build_id"] is None:
                raise ValueError("alignment build identity is unavailable")
            expected_pages, canonical_lines = _canonical_pdf_geometry(
                row["pdf_line_index_json"]
            )
            expected_pages_by_document[document_id] = expected_pages
            page_index = _strict_nonnegative_integer(
                row["page_index"], field="alignment page_index"
            )
            if page_index not in expected_pages:
                raise ValueError("alignment row references an unknown PDF page")
            pages_by_document[document_id].add(page_index)
            build_ids_by_document[document_id].add(row["alignment_build_id"])
            mappings_by_document[document_id].extend(
                _validated_alignment_mappings(
                    row["alignment_json"],
                    page_index=page_index,
                    markdown=markdown,
                    canonical_lines=canonical_lines,
                )
            )
        except (KeyError, TypeError, ValueError):
            invalid.add(document_id)
    for document_id in set(expected_pages_by_document) | set(pages_by_document):
        if (
            pages_by_document.get(document_id)
            != expected_pages_by_document.get(document_id)
            or len(build_ids_by_document.get(document_id, set())) != 1
        ):
            invalid.add(document_id)
    return mappings_by_document, invalid


def _geometry_for_span(
    mappings: list[_MappingGeometry],
    span: tuple[int, int],
) -> list[_MappingGeometry]:
    start, end = span
    found: dict[
        tuple[object, ...],
        _MappingGeometry,
    ] = {}
    for item in mappings:
        if item.markdown_start >= end or item.markdown_end <= start:
            continue
        found[(item.page_index, item.global_line_index, item.bbox)] = item
    return sorted(
        found.values(),
        key=lambda item: (
            item.page_index,
            item.bbox[1],
            item.bbox[0],
            item.bbox[3],
            item.bbox[2],
            item.global_line_index if item.global_line_index is not None else math.inf,
        ),
    )


def _legacy_geometry_matches(
    *,
    pdf_regions: object,
    line_regions: object,
    expected: list[_MappingGeometry],
) -> bool:
    """Prove copied legacy geometry equals current resolver output."""

    decoded_pdf = _decoded(pdf_regions)
    decoded_lines = _decoded(line_regions)
    if (
        not expected
        or not isinstance(decoded_pdf, list)
        or not isinstance(decoded_lines, list)
        or len(decoded_pdf) != len(expected)
        or len(decoded_lines) != len(expected)
    ):
        return False
    try:
        for stored, item in zip(decoded_pdf, expected, strict=True):
            if not isinstance(stored, dict):
                return False
            if (
                _strict_nonnegative_integer(
                    stored.get("page_index"), field="legacy PDF page_index"
                )
                != item.page_index
                or _strict_bbox(stored.get("bbox_2d"), field="legacy PDF bbox")
                != item.bbox
            ):
                return False
        for stored, item in zip(decoded_lines, expected, strict=True):
            if not isinstance(stored, dict):
                return False
            if (
                _strict_nonnegative_integer(
                    stored.get("page_index"), field="legacy line page_index"
                )
                != item.page_index
                or _strict_bbox(stored.get("bbox_2d"), field="legacy line bbox")
                != item.bbox
            ):
                return False
            stored_global = stored.get("global_line_index")
            stored_block = stored.get("block_index")
            stored_line = stored.get("line_index")
            if item.global_line_index is None:
                if any(
                    value is not None
                    for value in (stored_global, stored_block, stored_line)
                ):
                    return False
            elif (
                stored_global != item.global_line_index
                or stored_block != item.block_index
                or stored_line != item.line_index
            ):
                return False
    except (TypeError, ValueError):
        return False
    return True


def _statement_parts(bind: Any) -> dict[Any, list[tuple[int, str, int, int]]]:
    output: dict[Any, list[tuple[int, str, int, int]]] = defaultdict(list)
    for row in bind.execute(
        sa.text(
            "SELECT document_id, statement_index, markdown_start_offset, "
            "markdown_end_offset, proof_text, proof_markdown_start_offset, "
            "proof_markdown_end_offset FROM document_statements "
            "ORDER BY document_id, statement_index"
        )
    ).mappings():
        output[row["document_id"]].append(
            (
                row["statement_index"],
                "statement",
                row["markdown_start_offset"],
                row["markdown_end_offset"],
            )
        )
        if row["proof_text"] is not None:
            output[row["document_id"]].append(
                (
                    row["statement_index"],
                    "proof",
                    row["proof_markdown_start_offset"],
                    row["proof_markdown_end_offset"],
                )
            )
    return output


def _conversion_plan(
    bind: Any,
) -> tuple[list[dict[str, Any]], set[Any]]:
    alignments, invalid_alignment = _alignment_ranges(bind)
    statements = _statement_parts(bind)
    updates: list[dict[str, Any]] = []
    reindex: set[Any] = set()
    chunk_spans_by_document: dict[Any, list[tuple[Any, tuple[int, int]]]] = defaultdict(
        list
    )
    rows = bind.execute(
        sa.text(
            "SELECT c.id, c.document_id, c.text, c.search_text, c.source_offsets, "
            "c.markdown_start_offset, c.markdown_end_offset, "
            "c.pdf_regions_json, c.line_regions_json, c.statement_indices_json, "
            "c.statement_part_memberships_json, c.embedding, "
            "d.status, d.rag_indexing_state, d.pipeline_generation_id, "
            "d.rag_indexing_run_token, d.rag_embedding_plan_key, a.ocr_markdown "
            "FROM document_chunks AS c JOIN documents AS d ON d.id = c.document_id "
            "LEFT JOIN document_artifacts AS a ON a.document_id = c.document_id "
            "ORDER BY c.document_id, c.chunk_id"
        )
    ).mappings()
    for row in rows:
        document_id = row["document_id"]
        if document_id in reindex:
            continue
        try:
            if document_id in invalid_alignment:
                raise ValueError("alignment is not current and compact")
            markdown = row["ocr_markdown"]
            if not isinstance(markdown, str):
                raise ValueError("OCR Markdown is unavailable")
            if (
                row["status"] != "indexed"
                or row["rag_indexing_state"] != "completed"
                or row["pipeline_generation_id"] is None
                or row["rag_indexing_run_token"] is None
                or not isinstance(row["rag_embedding_plan_key"], str)
                or len(row["rag_embedding_plan_key"]) != 64
                or row["embedding"] is None
                or not isinstance(row["text"], str)
                or not isinstance(row["search_text"], str)
                or not row["search_text"].strip()
            ):
                raise ValueError("chunk is not a complete current final row")
            markdown_span = _span(
                row["markdown_start_offset"],
                row["markdown_end_offset"],
                text_length=len(markdown),
            )
            legacy_span = _source_span(row["source_offsets"], text_length=len(markdown))
            accepted_span = markdown_span or legacy_span
            if accepted_span is None or (
                markdown_span is not None
                and legacy_span is not None
                and markdown_span != legacy_span
            ):
                raise ValueError("chunk Markdown ranges are unsafe")
            if row["text"] != markdown[slice(*accepted_span)]:
                raise ValueError("chunk text does not match current OCR Markdown")
            mappings = alignments.get(document_id, [])
            mapping_ranges = [
                (mapping.markdown_start, mapping.markdown_end) for mapping in mappings
            ]
            if not _range_is_alignment_covered(markdown, mapping_ranges, accepted_span):
                raise ValueError("chunk Markdown range is not alignment-covered")
            resolved_geometry = _geometry_for_span(mappings, accepted_span)
            if not _legacy_geometry_matches(
                pdf_regions=row["pdf_regions_json"],
                line_regions=row["line_regions_json"],
                expected=resolved_geometry,
            ):
                raise ValueError(
                    "legacy copied geometry differs from current alignment output"
                )
            derived = _derived_memberships(
                accepted_span,
                statements.get(document_id, []),
            )
            canonical = _canonical_memberships(row["statement_part_memberships_json"])
            if canonical is not None and canonical != derived:
                raise ValueError("stored statement-part membership disagrees")
            bare_indices = _integer_list(row["statement_indices_json"])
            derived_indices = [item["statement_index"] for item in derived]
            if bare_indices is not None and sorted(bare_indices) != derived_indices:
                raise ValueError("legacy statement owners disagree with compact spans")
            updates.append(
                {
                    "chunk_id": row["id"],
                    "document_id": document_id,
                    "markdown_start_offset": accepted_span[0],
                    "markdown_end_offset": accepted_span[1],
                    "memberships": derived,
                }
            )
            chunk_spans_by_document[document_id].append((row["id"], accepted_span))
        except (KeyError, TypeError, ValueError):
            reindex.add(document_id)
    for document_id, parts in statements.items():
        if document_id in reindex or document_id not in chunk_spans_by_document:
            continue
        try:
            for _statement_index, _part, part_start, part_end in parts:
                if (
                    not isinstance(part_start, int)
                    or isinstance(part_start, bool)
                    or not isinstance(part_end, int)
                    or isinstance(part_end, bool)
                    or part_start < 0
                    or part_start >= part_end
                ):
                    raise ValueError("statement-part span is malformed")
                containers = [
                    chunk_id
                    for chunk_id, (chunk_start, chunk_end) in (
                        chunk_spans_by_document[document_id]
                    )
                    if chunk_start <= part_start and part_end <= chunk_end
                ]
                if len(containers) != 1:
                    raise ValueError(
                        "statement-part span is not owned by exactly one chunk"
                    )
        except (TypeError, ValueError):
            reindex.add(document_id)
    return [row for row in updates if row["document_id"] not in reindex], reindex


def upgrade() -> None:
    bind = op.get_bind()
    updates, reindex = _conversion_plan(bind)
    json_type = _json_type(bind.dialect.name)
    for row in updates:
        bind.execute(
            sa.text(
                "UPDATE document_chunks SET markdown_start_offset = :start, "
                "markdown_end_offset = :end, statement_part_memberships_json = "
                ":memberships WHERE id = :chunk_id"
            ).bindparams(sa.bindparam("memberships", type_=json_type)),
            {
                "start": row["markdown_start_offset"],
                "end": row["markdown_end_offset"],
                "memberships": row["memberships"],
                "chunk_id": row["chunk_id"],
            },
        )
    for document_id in reindex:
        bind.execute(
            sa.text("DELETE FROM document_chunks WHERE document_id = :document_id"),
            {"document_id": document_id},
        )
        bind.execute(
            sa.text(
                "UPDATE documents SET status = 'indexing_failed', "
                "rag_indexing_state = 'interrupted', rag_embedding_plan_key = NULL, "
                "processing_progress_json = NULL WHERE id = :document_id"
            ),
            {"document_id": document_id},
        )

    with op.batch_alter_table("document_chunks") as batch_op:
        batch_op.alter_column(
            "markdown_start_offset", existing_type=sa.Integer(), nullable=False
        )
        batch_op.alter_column(
            "markdown_end_offset", existing_type=sa.Integer(), nullable=False
        )
        batch_op.alter_column(
            "statement_part_memberships_json",
            existing_type=json_type,
            nullable=False,
        )
        batch_op.create_check_constraint(
            "ck_document_chunks_markdown_offsets",
            "markdown_start_offset >= 0 AND "
            "markdown_start_offset < markdown_end_offset",
        )
        for column in _REMOVED_CHUNK_COLUMNS:
            batch_op.drop_column(column)

    with op.batch_alter_table("document_artifacts") as batch_op:
        batch_op.drop_column("rag_manifest_json")


def downgrade() -> None:
    bind = op.get_bind()
    json_type = _json_type(bind.dialect.name)
    with op.batch_alter_table("document_artifacts") as batch_op:
        batch_op.add_column(sa.Column("rag_manifest_json", json_type, nullable=True))

    with op.batch_alter_table("document_chunks") as batch_op:
        batch_op.drop_constraint("ck_document_chunks_markdown_offsets", type_="check")
        batch_op.alter_column(
            "statement_part_memberships_json",
            existing_type=json_type,
            nullable=True,
        )
        batch_op.alter_column(
            "markdown_end_offset", existing_type=sa.Integer(), nullable=True
        )
        batch_op.alter_column(
            "markdown_start_offset", existing_type=sa.Integer(), nullable=True
        )
        batch_op.add_column(sa.Column("source_offsets", json_type, nullable=True))
        for column in (
            "markdown_start_line",
            "markdown_end_line",
            "page_start_index",
            "page_end_index",
        ):
            batch_op.add_column(sa.Column(column, sa.Integer(), nullable=True))
        for column in (
            "page_indices_json",
            "pdf_regions_json",
            "line_regions_json",
            "statement_indices_json",
            "math_spans_json",
        ):
            batch_op.add_column(sa.Column(column, json_type, nullable=True))
        batch_op.add_column(
            sa.Column(
                "is_oversized",
                sa.Boolean(),
                nullable=False,
                server_default=sa.false(),
            )
        )
        for column in ("created_at", "updated_at"):
            batch_op.add_column(
                sa.Column(
                    column,
                    sa.DateTime(timezone=True),
                    nullable=False,
                    server_default=sa.func.now(),
                )
            )

    for row in bind.execute(
        sa.text(
            "SELECT id, markdown_start_offset, markdown_end_offset, "
            "statement_part_memberships_json FROM document_chunks"
        )
    ).mappings():
        memberships = _canonical_memberships(row["statement_part_memberships_json"])
        bind.execute(
            sa.text(
                "UPDATE document_chunks SET source_offsets = :source_offsets, "
                "statement_indices_json = :statement_indices WHERE id = :chunk_id"
            ).bindparams(
                sa.bindparam("source_offsets", type_=json_type),
                sa.bindparam("statement_indices", type_=json_type),
            ),
            {
                "source_offsets": {
                    "start": row["markdown_start_offset"],
                    "end": row["markdown_end_offset"],
                },
                "statement_indices": [
                    item["statement_index"] for item in memberships or []
                ],
                "chunk_id": row["id"],
            },
        )
