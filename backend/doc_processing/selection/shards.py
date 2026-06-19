from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import math
from typing import Any, NotRequired, TypeGuard, TypedDict, cast

from doc_processing.selection.source_hashes import (
    AlignmentSourceHashes,
    AlignmentSourceHashesJson,
)

SELECTION_ALIGNMENT_VERSION = 7
SELECTION_ALIGNMENT_SHARD_VERSION = 2


class SelectionAlignmentShardInvariantError(ValueError):
    """Selection alignment shard data violated the stable shard contract."""


class SelectionAlignmentMarkdownOffsetsJson(TypedDict):
    start: int
    end: int


class SelectionAlignmentFragmentJson(TypedDict):
    text: NotRequired[str]
    markdown_offsets: NotRequired[SelectionAlignmentMarkdownOffsetsJson]
    sentence_indices: NotRequired[list[int]]


class SelectionAlignmentLineJson(TypedDict):
    page_index: int
    bbox_2d: list[float]
    global_line_index: NotRequired[int]
    block_index: NotRequired[int]
    line_index: NotRequired[int]
    text: NotRequired[str]
    text_excerpt: NotRequired[str]
    markdown_fragments: NotRequired[list[SelectionAlignmentFragmentJson]]
    match_modes: NotRequired[list[str]]


class SelectionAlignmentBuildSummaryJson(TypedDict):
    line_count: int
    mapped_line_count: int


class SelectionAlignmentPageShardJson(TypedDict):
    source_alignment_version: int
    source_hashes: AlignmentSourceHashesJson
    page_index: int
    lines: list[SelectionAlignmentLineJson]
    version: NotRequired[int]
    document_id: NotRequired[str]
    build_summary: NotRequired[SelectionAlignmentBuildSummaryJson]


@dataclass(frozen=True, slots=True)
class MaterializedSelectionAlignmentPageSummary:
    """Summary columns materialized on alignment rows, independent of shard JSON."""

    page_index: int
    mapped_line_count: int
    markdown_start_offset: int | None
    markdown_end_offset: int | None
    markdown_start_line: int | None
    markdown_end_line: int | None
    confidence: str | None

    def __post_init__(self) -> None:
        _require_non_bool_int(self.page_index, "selection alignment page_index")
        _require_non_bool_int(
            self.mapped_line_count,
            "selection alignment mapped_line_count",
        )
        if self.mapped_line_count < 0:
            raise SelectionAlignmentShardInvariantError(
                "selection alignment mapped_line_count must be non-negative"
            )
        _validate_page_summary(
            page_index=self.page_index,
            mapped_line_count=self.mapped_line_count,
            markdown_start_offset=self.markdown_start_offset,
            markdown_end_offset=self.markdown_end_offset,
            markdown_start_line=self.markdown_start_line,
            markdown_end_line=self.markdown_end_line,
            confidence=self.confidence,
        )

    @property
    def is_mapped(self) -> bool:
        return self.markdown_start_offset is not None

    def as_read_model(self) -> dict[str, int | str]:
        if not self.is_mapped:
            raise SelectionAlignmentShardInvariantError(
                f"current alignment page {self.page_index} summary is unmapped"
            )
        assert self.markdown_start_offset is not None
        assert self.markdown_end_offset is not None
        assert self.markdown_start_line is not None
        assert self.markdown_end_line is not None
        assert self.confidence is not None
        return {
            "page_index": self.page_index,
            "markdown_start_offset": self.markdown_start_offset,
            "markdown_end_offset": self.markdown_end_offset,
            "markdown_start_line": self.markdown_start_line,
            "markdown_end_line": self.markdown_end_line,
            "confidence": self.confidence,
        }


@dataclass(frozen=True, slots=True)
class SelectionAlignmentPageShard:
    page_index: int
    alignment_json: SelectionAlignmentPageShardJson
    source_hashes: AlignmentSourceHashes
    pdf_line_count: int
    mapped_line_count: int
    markdown_start_offset: int | None
    markdown_end_offset: int | None
    markdown_start_line: int | None
    markdown_end_line: int | None
    confidence: str | None

    def __post_init__(self) -> None:
        _require_non_bool_int(self.page_index, "selection alignment page_index")
        if not isinstance(self.source_hashes, AlignmentSourceHashes):
            raise TypeError(
                "SelectionAlignmentPageShard.source_hashes must be "
                "AlignmentSourceHashes."
            )
        _require_non_bool_int(self.pdf_line_count, "selection alignment pdf_line_count")
        _require_non_bool_int(
            self.mapped_line_count,
            "selection alignment mapped_line_count",
        )
        if self.pdf_line_count < 0 or self.mapped_line_count < 0:
            raise SelectionAlignmentShardInvariantError(
                "selection alignment line counts must be non-negative"
            )
        if self.mapped_line_count > self.pdf_line_count:
            raise SelectionAlignmentShardInvariantError(
                "selection alignment mapped_line_count cannot exceed pdf_line_count"
            )

        _validate_current_page_shard(
            self.alignment_json,
            page_index=self.page_index,
            source_hashes=self.source_hashes,
            pdf_line_count=self.pdf_line_count,
            mapped_line_count=self.mapped_line_count,
        )
        MaterializedSelectionAlignmentPageSummary(
            page_index=self.page_index,
            mapped_line_count=self.mapped_line_count,
            markdown_start_offset=self.markdown_start_offset,
            markdown_end_offset=self.markdown_end_offset,
            markdown_start_line=self.markdown_start_line,
            markdown_end_line=self.markdown_end_line,
            confidence=self.confidence,
        )
        object.__setattr__(self, "alignment_json", deepcopy(self.alignment_json))

    @property
    def alignment_version(self) -> int:
        version = self.alignment_json.get("source_alignment_version")
        assert isinstance(version, int) and not isinstance(version, bool)
        return version

    @property
    def is_mapped(self) -> bool:
        return self.summary.is_mapped

    @property
    def summary(self) -> MaterializedSelectionAlignmentPageSummary:
        return MaterializedSelectionAlignmentPageSummary(
            page_index=self.page_index,
            mapped_line_count=self.mapped_line_count,
            markdown_start_offset=self.markdown_start_offset,
            markdown_end_offset=self.markdown_end_offset,
            markdown_start_line=self.markdown_start_line,
            markdown_end_line=self.markdown_end_line,
            confidence=self.confidence,
        )

    @classmethod
    def from_stored_fields(
        cls,
        *,
        page_index: int,
        alignment_version: int,
        source_ocr_markdown_sha256: str | None,
        source_ocr_blocks_sha256: str | None,
        source_pdf_sha256: str | None,
        pdf_line_count: int,
        mapped_line_count: int,
        markdown_start_offset: int | None,
        markdown_end_offset: int | None,
        markdown_start_line: int | None,
        markdown_end_line: int | None,
        confidence: str | None,
        alignment_json: dict[str, Any],
    ) -> SelectionAlignmentPageShard:
        try:
            source_hashes = AlignmentSourceHashes(
                ocr_markdown_sha256=_required_stored_source_hash(
                    source_ocr_markdown_sha256,
                    field_name="source_ocr_markdown_sha256",
                    page_index=page_index,
                ),
                ocr_blocks_sha256=_required_stored_source_hash(
                    source_ocr_blocks_sha256,
                    field_name="source_ocr_blocks_sha256",
                    page_index=page_index,
                ),
                source_pdf_sha256=_required_stored_source_hash(
                    source_pdf_sha256,
                    field_name="source_pdf_sha256",
                    page_index=page_index,
                ),
            )
        except ValueError as exc:
            raise SelectionAlignmentShardInvariantError(str(exc)) from exc
        shard = cls(
            page_index=page_index,
            alignment_json=cast(SelectionAlignmentPageShardJson, alignment_json),
            source_hashes=source_hashes,
            pdf_line_count=pdf_line_count,
            mapped_line_count=mapped_line_count,
            markdown_start_offset=markdown_start_offset,
            markdown_end_offset=markdown_end_offset,
            markdown_start_line=markdown_start_line,
            markdown_end_line=markdown_end_line,
            confidence=confidence,
        )
        if shard.alignment_version != alignment_version:
            raise SelectionAlignmentShardInvariantError(
                f"current alignment page {page_index} alignment_version must match "
                "alignment_json.source_alignment_version"
            )
        return shard


def _required_stored_source_hash(
    value: str | None,
    *,
    field_name: str,
    page_index: int,
) -> str:
    if value is None:
        raise SelectionAlignmentShardInvariantError(
            f"current alignment page {page_index} {field_name} must be present"
        )
    return value


def _validate_current_page_shard(
    shard: object,
    *,
    page_index: int,
    source_hashes: AlignmentSourceHashes,
    pdf_line_count: int,
    mapped_line_count: int,
) -> None:
    if not isinstance(shard, dict):
        raise SelectionAlignmentShardInvariantError(
            f"current alignment page {page_index} alignment_json must be a mapping"
        )
    version = shard.get("source_alignment_version")
    _require_non_bool_int(
        version,
        f"current alignment page {page_index} alignment_json.source_alignment_version",
    )
    if version != SELECTION_ALIGNMENT_VERSION:
        raise SelectionAlignmentShardInvariantError(
            f"current alignment page {page_index} alignment_json.source_alignment_version "
            f"must be {SELECTION_ALIGNMENT_VERSION}"
        )
    shard_hashes = shard.get("source_hashes")
    if shard_hashes != source_hashes.as_alignment_json():
        raise SelectionAlignmentShardInvariantError(
            f"current alignment page {page_index} alignment_json.source_hashes "
            "must match row source hashes"
        )
    lines = shard.get("lines")
    if not isinstance(lines, list):
        raise SelectionAlignmentShardInvariantError(
            f"current alignment page {page_index} alignment_json.lines must be a list"
        )
    shard_page_index = shard.get("page_index")
    _require_non_bool_int(
        shard_page_index,
        f"current alignment page {page_index} alignment_json.page_index",
    )
    if shard_page_index != page_index:
        raise SelectionAlignmentShardInvariantError(
            f"current alignment page {page_index} alignment_json.page_index "
            "must match row page_index"
        )
    actual_mapped_line_count = 0
    for line_offset, line in enumerate(lines):
        if _validate_alignment_line(
            line,
            page_index=page_index,
            line_offset=line_offset,
        ):
            actual_mapped_line_count += 1
    if len(lines) != pdf_line_count:
        raise SelectionAlignmentShardInvariantError(
            f"current alignment page {page_index} pdf_line_count must match "
            "alignment_json.lines"
        )
    if actual_mapped_line_count != mapped_line_count:
        raise SelectionAlignmentShardInvariantError(
            f"current alignment page {page_index} mapped_line_count must match "
            "alignment_json.lines"
        )


def _validate_alignment_line(
    line: object,
    *,
    page_index: int,
    line_offset: int,
) -> bool:
    if not isinstance(line, dict):
        raise SelectionAlignmentShardInvariantError(
            f"current alignment page {page_index} line {line_offset} must be a mapping"
        )
    line_page_index = line.get("page_index")
    _require_non_bool_int(
        line_page_index,
        f"current alignment page {page_index} line {line_offset}.page_index",
    )
    if line_page_index != page_index:
        raise SelectionAlignmentShardInvariantError(
            f"current alignment page {page_index} line {line_offset}.page_index "
            "must match row page_index"
        )
    for field in ("global_line_index", "block_index", "line_index"):
        if field in line:
            _require_non_bool_int(
                line.get(field),
                f"current alignment page {page_index} line {line_offset}.{field}",
            )
    _require_bbox(
        line.get("bbox_2d"),
        f"current alignment page {page_index} line {line_offset}.bbox_2d",
    )
    if not isinstance(line.get("text"), str) and not isinstance(
        line.get("text_excerpt"),
        str,
    ):
        raise SelectionAlignmentShardInvariantError(
            f"current alignment page {page_index} line {line_offset} "
            "requires a string text or text_excerpt"
        )
    if "markdown_fragments" not in line:
        return False
    return _validate_alignment_fragments(
        line.get("markdown_fragments"),
        page_index=page_index,
        line_offset=line_offset,
    )


def _validate_alignment_fragments(
    fragments: object,
    *,
    page_index: int,
    line_offset: int,
) -> bool:
    if not isinstance(fragments, list):
        raise SelectionAlignmentShardInvariantError(
            f"current alignment page {page_index} line {line_offset} "
            "markdown_fragments must be a list"
        )
    mapped = False
    for fragment_offset, fragment in enumerate(fragments):
        if not isinstance(fragment, dict):
            raise SelectionAlignmentShardInvariantError(
                f"current alignment page {page_index} line {line_offset} "
                f"fragment {fragment_offset} must be a mapping"
            )
        if _validate_fragment_offsets(
            fragment.get("markdown_offsets"),
            page_index=page_index,
            line_offset=line_offset,
            fragment_offset=fragment_offset,
        ):
            mapped = True
        sentence_indices = fragment.get("sentence_indices")
        if sentence_indices is not None:
            _validate_sentence_indices(
                sentence_indices,
                page_index=page_index,
                line_offset=line_offset,
                fragment_offset=fragment_offset,
            )
    return mapped


def _validate_fragment_offsets(
    offsets: object,
    *,
    page_index: int,
    line_offset: int,
    fragment_offset: int,
) -> bool:
    if offsets is None:
        return False
    context = (
        f"current alignment page {page_index} line {line_offset} "
        f"fragment {fragment_offset}.markdown_offsets"
    )
    if not isinstance(offsets, dict):
        raise SelectionAlignmentShardInvariantError(f"{context} must be a mapping")
    start = offsets.get("start")
    end = offsets.get("end")
    if not _is_non_bool_int(start) or not _is_non_bool_int(end):
        raise SelectionAlignmentShardInvariantError(
            f"{context} must contain integer start and end"
        )
    if start >= end:
        raise SelectionAlignmentShardInvariantError(
            f"{context} must satisfy start < end"
        )
    return True


def _validate_sentence_indices(
    sentence_indices: object,
    *,
    page_index: int,
    line_offset: int,
    fragment_offset: int,
) -> None:
    context = (
        f"current alignment page {page_index} line {line_offset} "
        f"fragment {fragment_offset}.sentence_indices"
    )
    if not isinstance(sentence_indices, list):
        raise SelectionAlignmentShardInvariantError(f"{context} must be a list")
    if not all(_is_non_bool_int(sentence_id) for sentence_id in sentence_indices):
        raise SelectionAlignmentShardInvariantError(
            f"{context} must contain only integer indices"
        )


def _validate_page_summary(
    *,
    page_index: int,
    mapped_line_count: int,
    markdown_start_offset: int | None,
    markdown_end_offset: int | None,
    markdown_start_line: int | None,
    markdown_end_line: int | None,
    confidence: str | None,
) -> None:
    context = f"current alignment page {page_index} summary"
    values = {
        "markdown_start_offset": markdown_start_offset,
        "markdown_end_offset": markdown_end_offset,
        "markdown_start_line": markdown_start_line,
        "markdown_end_line": markdown_end_line,
    }
    if mapped_line_count == 0:
        if (
            any(value is not None for value in values.values())
            or confidence is not None
        ):
            raise SelectionAlignmentShardInvariantError(
                f"{context} requires empty markdown bounds and confidence "
                "when no lines are mapped"
            )
        return

    if not all(value is not None for value in values.values()):
        raise SelectionAlignmentShardInvariantError(
            f"{context} requires complete markdown offsets and line bounds"
        )
    for field, value in values.items():
        if not _is_non_bool_int(value):
            raise SelectionAlignmentShardInvariantError(
                f"{context}.{field} must be an int"
            )
    assert markdown_start_offset is not None
    assert markdown_end_offset is not None
    assert markdown_start_line is not None
    assert markdown_end_line is not None
    if markdown_start_offset >= markdown_end_offset:
        raise SelectionAlignmentShardInvariantError(
            f"{context} requires markdown_start_offset < markdown_end_offset"
        )
    if markdown_start_line > markdown_end_line:
        raise SelectionAlignmentShardInvariantError(
            f"{context} requires markdown_start_line <= markdown_end_line"
        )
    if confidence not in {"high", "medium"}:
        raise SelectionAlignmentShardInvariantError(
            f"{context}.confidence must be high or medium"
        )


def _require_bbox(value: object, context: str) -> None:
    if not isinstance(value, list) or len(value) != 4:
        raise SelectionAlignmentShardInvariantError(
            f"{context} must be a list of four finite numbers"
        )
    if not all(_is_finite_non_bool_number(item) for item in value):
        raise SelectionAlignmentShardInvariantError(
            f"{context} must be a list of four finite numbers"
        )


def _require_non_bool_int(value: object, context: str) -> None:
    if not _is_non_bool_int(value):
        raise SelectionAlignmentShardInvariantError(f"{context} must be an integer")


def _is_non_bool_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_non_bool_number(value: object) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(value)
    )
