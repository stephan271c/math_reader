"""MinerU adapter for the canonical OCR provider contract."""

from __future__ import annotations

from collections.abc import Collection
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
import html
import json
from pathlib import Path
import re
from typing import Literal, Protocol, TypeAlias, cast

from app.db.sanitization import strip_nul_chars, strip_nul_chars_from_string
from app.ingestion.ocr_providers.contracts import (
    OcrObservabilityValue,
    OcrParseResult,
    OcrProviderIdentity,
    OcrProviderMetadata,
    OcrProviderUnavailableError,
)
from app.ingestion.ocr_providers.mineru_runtime import (
    MINERU_MAX_CONTENT_LIST_BYTES,
    MINERU_MAX_MARKDOWN_BYTES,
    MINERU_PROVIDER_NAME,
    MineruInvocationSettings,
    MineruRawOutputDescriptor,
    MineruRawOutputMetadata,
    MineruRuntimeError,
)
from app.settings.ocr import MineruRuntimeStatus
from doc_processing.layout.bbox_index import parse_external_ocr_blocks_payload
from doc_processing.matching.text_spans import find_strict_full_text_span


CanonicalLabel: TypeAlias = Literal["text", "formula", "table", "image"]
RawBlock: TypeAlias = dict[str, object]

_SUPPORTED_BLOCK_TYPES = {
    "title",
    "paragraph",
    "list",
    "index",
    "code",
    "algorithm",
    "equation_interline",
    "table",
    "image",
    "chart",
}
_DISCARDED_DECORATION_TYPES = {
    "page_header",
    "page_footer",
    "page_number",
    "page_aside_text",
    "page_footnote",
}
_COMMON_BLOCK_KEYS = {"type", "content", "bbox"}
_COMMON_OPTIONAL_BLOCK_KEYS = {"anchor", "sub_type"}
_TEMP_IMAGE_ONLY_LINE_RE = re.compile(
    r"(?m)^[ \t]*!\[[^\]\r\n]*\]\("
    r"[ \t]*(?:<)?(?:\./)?images/[^\r\n)>]+(?:>)?"
    r"(?:[ \t]+[\"'][^\"'\r\n]*[\"'])?[ \t]*\)"
    r"[ \t]*(?P<line_end>\r?\n|$)"
)
_UNESCAPED_MARKDOWN_CHAR_RE = re.compile(r"(?<!\\)([_*])")
_LEADING_MARKDOWN_LIST_MARKER_RE = re.compile(r"(?m)^([ \t]*)([-+])(?=\s)")
_ALIGNMENT_PREVIEW_CHARS = 120


class _MineruRunner(Protocol):
    readiness: MineruRuntimeStatus
    invocation: MineruInvocationSettings

    def run_pdf(
        self,
        source_pdf: bytes,
    ) -> AbstractAsyncContextManager[MineruRawOutputDescriptor]: ...


@dataclass(frozen=True, slots=True)
class _BlockCandidate:
    page_index: int
    source_index: int
    label: CanonicalLabel
    native_label: str
    bbox: list[int]
    expected_content: str | None


def _require_list(value: object, *, context: str) -> list[object]:
    if not isinstance(value, list):
        raise MineruRuntimeError(f"{context} must be a list.")
    return cast(list[object], value)


def _require_block(value: object, *, context: str) -> RawBlock:
    if not isinstance(value, dict):
        raise MineruRuntimeError(f"{context} must be an object.")
    return cast(RawBlock, value)


def _require_string(value: object, *, context: str) -> str:
    if not isinstance(value, str):
        raise MineruRuntimeError(f"{context} must be a string.")
    return value


def _require_nonempty_string(value: object, *, context: str) -> str:
    text = _require_string(value, context=context)
    if not text.strip():
        raise MineruRuntimeError(f"{context} must be non-empty.")
    return text


def _require_meaningful_rendered(content: str, *, context: str) -> str:
    if not content.strip():
        raise MineruRuntimeError(f"{context} must contain meaningful content.")
    return content


def _require_exact_keys(
    value: RawBlock,
    *,
    required: set[str],
    optional: Collection[str] = (),
    context: str,
) -> None:
    keys = set(value)
    missing = required - keys
    extra = keys - required - set(optional)
    if missing:
        raise MineruRuntimeError(f"{context} missing fields: {sorted(missing)!r}.")
    if extra:
        raise MineruRuntimeError(f"{context} has unknown fields: {sorted(extra)!r}.")


def _require_bbox(block: RawBlock, *, context: str) -> list[int]:
    value = block.get("bbox")
    if not isinstance(value, list) or len(value) != 4:
        raise MineruRuntimeError(
            f"{context}.bbox must contain exactly four integer coordinates."
        )
    if any(isinstance(coord, bool) or not isinstance(coord, int) for coord in value):
        raise MineruRuntimeError(
            f"{context}.bbox must contain exactly four integer coordinates."
        )

    bbox = cast(list[int], value)
    if any(coord < 0 or coord > 1000 for coord in bbox):
        raise MineruRuntimeError(
            f"{context}.bbox coordinates must be within the 0-1000 domain."
        )
    x0, y0, x1, y1 = bbox
    if x0 >= x1 or y0 >= y1:
        raise MineruRuntimeError(f"{context}.bbox must satisfy x0 < x1 and y0 < y1.")
    return list(bbox)


def _validate_common_optional_fields(block: RawBlock, *, context: str) -> None:
    if "anchor" in block:
        _require_nonempty_string(block["anchor"], context=f"{context}.anchor")
    if "sub_type" in block:
        subtype = _require_nonempty_string(
            block["sub_type"], context=f"{context}.sub_type"
        )
        native_label = block.get("type")
        if native_label != "image" or subtype != "seal":
            raise MineruRuntimeError(
                f"{context}.sub_type has unsupported value: {subtype!r}."
            )


def _markdown_text(content: str) -> str:
    escaped = _UNESCAPED_MARKDOWN_CHAR_RE.sub(r"\\\1", content)
    return _LEADING_MARKDOWN_LIST_MARKER_RE.sub(r"\1\\\2", escaped)


def _render_spans(
    value: object,
    *,
    context: str,
    escape_markdown_text: bool = True,
    html_escape_equations: bool = False,
    separate_text_spans: bool = False,
    space_equation_boundaries: bool = True,
) -> str:
    spans = _require_list(value, context=context)
    rendered: list[str] = []
    previous_span_type: str | None = None

    def append(fragment: str, *, span_type: str) -> None:
        needs_separator = (
            rendered
            and not rendered[-1].endswith(tuple(" \t\r\n"))
            and not fragment.startswith(tuple(" \t\r\n"))
        )
        if (
            needs_separator
            and separate_text_spans
            and span_type == previous_span_type == "text"
        ):
            rendered.append("\n")
        elif needs_separator and (
            span_type == previous_span_type == "equation_inline"
            or space_equation_boundaries
            and (
                span_type == "equation_inline"
                or previous_span_type == "equation_inline"
            )
        ):
            rendered.append(" ")
        rendered.append(fragment)

    for span_index, raw_span in enumerate(spans):
        span_context = f"{context}[{span_index}]"
        span = _require_block(raw_span, context=span_context)
        span_type = _require_string(span.get("type"), context=f"{span_context}.type")
        if span_type in {"text", "equation_inline"}:
            _require_exact_keys(
                span,
                required={"type", "content"},
                context=span_context,
            )
            content = _require_string(
                span["content"], context=f"{span_context}.content"
            )
            if span_type == "equation_inline":
                content = _require_nonempty_string(
                    content, context=f"{span_context}.content"
                )
                equation = (
                    html.escape(content, quote=False)
                    if html_escape_equations
                    else content
                )
                append(f"${equation}$", span_type=span_type)
            elif escape_markdown_text:
                append(_markdown_text(content), span_type=span_type)
            else:
                append(content, span_type=span_type)
            previous_span_type = span_type
            continue
        if span_type == "hyperlink":
            _require_exact_keys(
                span,
                required={"type", "content", "url"},
                optional={"children"},
                context=span_context,
            )
            content = _require_nonempty_string(
                span["content"], context=f"{span_context}.content"
            )
            url = _require_nonempty_string(span["url"], context=f"{span_context}.url")
            label = _markdown_text(content)
            if "children" in span:
                children = _require_list(
                    span["children"], context=f"{span_context}.children"
                )
                child_text: list[str] = []
                child_rendered: list[str] = []
                for child_index, raw_child in enumerate(children):
                    child_context = f"{span_context}.children[{child_index}]"
                    child = _require_block(raw_child, context=child_context)
                    _require_exact_keys(
                        child,
                        required={"type", "content"},
                        context=child_context,
                    )
                    if child.get("type") != "text":
                        raise MineruRuntimeError(
                            f"{child_context}.type has unsupported value: "
                            f"{child.get('type')!r}."
                        )
                    child_content = _require_nonempty_string(
                        child["content"], context=f"{child_context}.content"
                    )
                    child_text.append(child_content)
                    child_rendered.append(_markdown_text(child_content))
                if "".join(child_text) != content:
                    raise MineruRuntimeError(
                        f"{span_context}.content must equal its hyperlink children."
                    )
                label = "".join(child_rendered)
            append(f"[{label}]({url})", span_type=span_type)
            previous_span_type = span_type
            continue
        raise MineruRuntimeError(
            f"{span_context}.type has unsupported value: {span_type!r}."
        )
    return "".join(rendered)


def _validate_image_source(value: object, *, context: str) -> None:
    image_source = _require_block(value, context=context)
    _require_exact_keys(image_source, required={"path"}, context=context)
    _require_nonempty_string(image_source["path"], context=f"{context}.path")


def _candidate(
    *,
    page_index: int,
    source_index: int,
    label: CanonicalLabel,
    native_label: str,
    bbox: list[int],
    content: str | None,
) -> _BlockCandidate:
    return _BlockCandidate(
        page_index=page_index,
        source_index=source_index,
        label=label,
        native_label=native_label,
        bbox=bbox,
        expected_content=content,
    )


def _caption_candidates(
    content: RawBlock,
    *,
    field: str,
    page_index: int,
    source_index: int,
    bbox: list[int],
    context: str,
) -> list[_BlockCandidate]:
    if field not in content:
        return []
    rendered = _render_spans(
        content[field],
        context=f"{context}.{field}",
        separate_text_spans=True,
    )
    if not rendered.strip():
        return []
    return [
        _candidate(
            page_index=page_index,
            source_index=source_index,
            label="text",
            native_label=field,
            bbox=bbox,
            content=rendered,
        )
    ]


def _list_content(content: RawBlock, *, context: str) -> str:
    _require_exact_keys(
        content,
        required={"list_type", "list_items"},
        context=context,
    )
    list_type = _require_string(content["list_type"], context=f"{context}.list_type")
    if list_type not in {"text_list", "reference_list"}:
        raise MineruRuntimeError(
            f"{context}.list_type has unsupported value: {list_type!r}."
        )
    items = _require_list(content["list_items"], context=f"{context}.list_items")
    rendered_items: list[str] = []
    for item_index, raw_item in enumerate(items):
        item_context = f"{context}.list_items[{item_index}]"
        item = _require_block(raw_item, context=item_context)
        _require_exact_keys(
            item,
            required={"item_type", "item_content"},
            context=item_context,
        )
        item_type = _require_string(
            item["item_type"], context=f"{item_context}.item_type"
        )
        if item_type != "text":
            raise MineruRuntimeError(
                f"{item_context}.item_type has unsupported value: {item_type!r}."
            )
        rendered_items.append(
            _require_meaningful_rendered(
                _render_spans(
                    item["item_content"], context=f"{item_context}.item_content"
                ),
                context=f"{item_context}.item_content",
            ).rstrip()
        )
    separator = "  \n" if list_type == "text_list" else "\n\n"
    return separator.join(rendered_items)


def _textual_candidates(
    block: RawBlock,
    *,
    native_label: str,
    page_index: int,
    source_index: int,
    bbox: list[int],
    context: str,
) -> list[_BlockCandidate]:
    content = _require_block(block["content"], context=f"{context}.content")
    content_context = f"{context}.content"
    if native_label == "title":
        _require_exact_keys(
            content,
            required={"title_content", "level"},
            context=content_context,
        )
        level = content["level"]
        if isinstance(level, bool) or not isinstance(level, int) or not 1 <= level <= 6:
            raise MineruRuntimeError(
                f"{content_context}.level must be an integer from 1 through 6."
            )
        rendered = _render_spans(
            content["title_content"], context=f"{content_context}.title_content"
        )
        _require_meaningful_rendered(
            rendered, context=f"{content_context}.title_content"
        )
        expected = f"{'#' * level} {rendered}"
        label: CanonicalLabel = "text"
    elif native_label == "paragraph":
        _require_exact_keys(
            content,
            required={"paragraph_content"},
            context=content_context,
        )
        expected = _render_spans(
            content["paragraph_content"],
            context=f"{content_context}.paragraph_content",
        )
        _require_meaningful_rendered(
            expected, context=f"{content_context}.paragraph_content"
        )
        label = "text"
    elif native_label in {"list", "index"}:
        expected = _list_content(content, context=content_context)
        label = "text"
    elif native_label == "equation_interline":
        _require_exact_keys(
            content,
            required={"math_content", "math_type"},
            optional={"image_source"},
            context=content_context,
        )
        if content["math_type"] != "latex":
            raise MineruRuntimeError(
                f"{content_context}.math_type has unsupported value: "
                f"{content['math_type']!r}."
            )
        if "image_source" in content:
            _validate_image_source(
                content["image_source"], context=f"{content_context}.image_source"
            )
        math = _require_nonempty_string(
            content["math_content"], context=f"{content_context}.math_content"
        )
        expected = f"$$\n{math}\n$$"
        label = "formula"
    else:
        raise AssertionError(f"Unhandled simple MinerU block: {native_label}")
    return [
        _candidate(
            page_index=page_index,
            source_index=source_index,
            label=label,
            native_label=native_label,
            bbox=bbox,
            content=expected,
        )
    ]


def _code_candidates(
    block: RawBlock,
    *,
    native_label: Literal["code", "algorithm"],
    page_index: int,
    source_index: int,
    bbox: list[int],
    context: str,
) -> list[_BlockCandidate]:
    content = _require_block(block["content"], context=f"{context}.content")
    content_context = f"{context}.content"
    body_field = f"{native_label}_content"
    caption_field = f"{native_label}_caption"
    footnote_field = f"{native_label}_footnote"
    optional = {caption_field, footnote_field}
    if native_label == "code":
        optional.add("code_language")
    _require_exact_keys(
        content,
        required={body_field},
        optional=optional,
        context=content_context,
    )
    candidates = _caption_candidates(
        content,
        field=caption_field,
        page_index=page_index,
        source_index=source_index,
        bbox=bbox,
        context=content_context,
    )
    body = _render_spans(
        content[body_field],
        context=f"{content_context}.{body_field}",
        escape_markdown_text=native_label != "code",
        html_escape_equations=native_label == "algorithm",
        space_equation_boundaries=native_label != "algorithm",
    )
    _require_meaningful_rendered(body, context=f"{content_context}.{body_field}")
    if native_label == "code":
        language = ""
        if "code_language" in content:
            language = _require_string(
                content["code_language"], context=f"{content_context}.code_language"
            )
        rendered_body = f"```{language}\n{body}\n```"
    else:
        rendered_body = (
            '<div class="mineru-algorithm" '
            'style="white-space: pre-wrap; font-family:monospace;">\n'
            f"{body}\n</div>"
        )
    candidates.append(
        _candidate(
            page_index=page_index,
            source_index=source_index,
            label="text",
            native_label=native_label,
            bbox=bbox,
            content=rendered_body,
        )
    )
    candidates.extend(
        _caption_candidates(
            content,
            field=footnote_field,
            page_index=page_index,
            source_index=source_index,
            bbox=bbox,
            context=content_context,
        )
    )
    return candidates


def _table_candidates(
    block: RawBlock,
    *,
    page_index: int,
    source_index: int,
    bbox: list[int],
    context: str,
) -> list[_BlockCandidate]:
    content = _require_block(block["content"], context=f"{context}.content")
    content_context = f"{context}.content"
    _require_exact_keys(
        content,
        required={"html"},
        optional={
            "image_source",
            "table_caption",
            "table_footnote",
            "table_type",
            "table_nest_level",
        },
        context=content_context,
    )
    if "image_source" in content:
        _validate_image_source(
            content["image_source"], context=f"{content_context}.image_source"
        )
    if "table_type" in content:
        table_type = _require_string(
            content["table_type"], context=f"{content_context}.table_type"
        )
        if table_type not in {"simple_table", "complex_table"}:
            raise MineruRuntimeError(
                f"{content_context}.table_type has unsupported value: {table_type!r}."
            )
    if "table_nest_level" in content:
        nest_level = content["table_nest_level"]
        if isinstance(nest_level, bool) or not isinstance(nest_level, int):
            raise MineruRuntimeError(
                f"{content_context}.table_nest_level must be an integer."
            )
    candidates = _caption_candidates(
        content,
        field="table_caption",
        page_index=page_index,
        source_index=source_index,
        bbox=bbox,
        context=content_context,
    )
    html = _require_nonempty_string(content["html"], context=f"{content_context}.html")
    candidates.append(
        _candidate(
            page_index=page_index,
            source_index=source_index,
            label="table",
            native_label="table",
            bbox=bbox,
            content=html,
        )
    )
    candidates.extend(
        _caption_candidates(
            content,
            field="table_footnote",
            page_index=page_index,
            source_index=source_index,
            bbox=bbox,
            context=content_context,
        )
    )
    return candidates


def _visual_candidates(
    block: RawBlock,
    *,
    native_label: Literal["image", "chart"],
    page_index: int,
    source_index: int,
    bbox: list[int],
    context: str,
) -> list[_BlockCandidate]:
    content = _require_block(block["content"], context=f"{context}.content")
    content_context = f"{context}.content"
    caption_field = f"{native_label}_caption"
    footnote_field = f"{native_label}_footnote"
    _require_exact_keys(
        content,
        required=set(),
        optional={"image_source", "content", caption_field, footnote_field},
        context=content_context,
    )
    if "image_source" in content:
        _validate_image_source(
            content["image_source"], context=f"{content_context}.image_source"
        )
    candidates = [
        _candidate(
            page_index=page_index,
            source_index=source_index,
            label="image",
            native_label=native_label,
            bbox=bbox,
            content=None,
        )
    ]
    if "content" in content:
        visual_text = _require_string(
            content["content"], context=f"{content_context}.content"
        )
        if visual_text.strip():
            candidates.append(
                _candidate(
                    page_index=page_index,
                    source_index=source_index,
                    label="table" if "<table" in visual_text.lower() else "text",
                    native_label=f"{native_label}_content",
                    bbox=bbox,
                    content=visual_text,
                )
            )
    candidates.extend(
        _caption_candidates(
            content,
            field=caption_field,
            page_index=page_index,
            source_index=source_index,
            bbox=bbox,
            context=content_context,
        )
    )
    candidates.extend(
        _caption_candidates(
            content,
            field=footnote_field,
            page_index=page_index,
            source_index=source_index,
            bbox=bbox,
            context=content_context,
        )
    )
    return candidates


def _convert_v2(payload: object) -> list[list[_BlockCandidate]]:
    raw_pages = _require_list(payload, context="MinerU v2 content list")
    if not raw_pages:
        raise MineruRuntimeError(
            "MinerU v2 content list must contain at least one page."
        )
    pages: list[list[_BlockCandidate]] = []
    for page_index, raw_page in enumerate(raw_pages):
        entries = _require_list(raw_page, context=f"MinerU v2 page [{page_index}]")
        page: list[_BlockCandidate] = []
        for source_index, raw_entry in enumerate(entries):
            context = f"MinerU v2 block [{page_index}][{source_index}]"
            block = _require_block(raw_entry, context=context)
            _require_exact_keys(
                block,
                required=_COMMON_BLOCK_KEYS,
                optional=_COMMON_OPTIONAL_BLOCK_KEYS,
                context=context,
            )
            native_label = _require_string(block["type"], context=f"{context}.type")
            if native_label not in _SUPPORTED_BLOCK_TYPES | _DISCARDED_DECORATION_TYPES:
                raise MineruRuntimeError(
                    f"{context}.type has unsupported value: {native_label!r}."
                )
            _validate_common_optional_fields(block, context=context)
            bbox = _require_bbox(block, context=context)
            _require_block(block["content"], context=f"{context}.content")
            if native_label in _DISCARDED_DECORATION_TYPES:
                continue
            if native_label in {
                "title",
                "paragraph",
                "list",
                "index",
                "equation_interline",
            }:
                page.extend(
                    _textual_candidates(
                        block,
                        native_label=native_label,
                        page_index=page_index,
                        source_index=source_index,
                        bbox=bbox,
                        context=context,
                    )
                )
            elif native_label in {"code", "algorithm"}:
                page.extend(
                    _code_candidates(
                        block,
                        native_label=cast(Literal["code", "algorithm"], native_label),
                        page_index=page_index,
                        source_index=source_index,
                        bbox=bbox,
                        context=context,
                    )
                )
            elif native_label == "table":
                page.extend(
                    _table_candidates(
                        block,
                        page_index=page_index,
                        source_index=source_index,
                        bbox=bbox,
                        context=context,
                    )
                )
            else:
                page.extend(
                    _visual_candidates(
                        block,
                        native_label=cast(Literal["image", "chart"], native_label),
                        page_index=page_index,
                        source_index=source_index,
                        bbox=bbox,
                        context=context,
                    )
                )
        pages.append(page)
    return pages


def _safe_preview(content: str) -> str:
    bounded = content[:_ALIGNMENT_PREVIEW_CHARS]
    suffix = "..." if len(content) > _ALIGNMENT_PREVIEW_CHARS else ""
    return f"{bounded!r}{suffix}"


def _canonical_pages(
    candidate_pages: list[list[_BlockCandidate]],
    *,
    markdown: str,
    content_list_version: str,
) -> list[list[RawBlock]]:
    pages: list[list[RawBlock]] = []
    cursor = 0
    for candidates in candidate_pages:
        page: list[RawBlock] = []
        for candidate in candidates:
            content = candidate.expected_content
            canonical_content: str | None = None
            if content is not None:
                if not content.strip():
                    raise MineruRuntimeError(
                        "MinerU textual block was empty after conversion: "
                        f"content_list_version={content_list_version}, "
                        f"page={candidate.page_index}, "
                        f"source_block={candidate.source_index}, "
                        f"native_label={candidate.native_label!r}."
                    )
                span = find_strict_full_text_span(markdown, content, start_at=cursor)
                if span is None:
                    raise MineruRuntimeError(
                        "MinerU textual block did not align monotonically: "
                        f"content_list_version={content_list_version}, "
                        f"page={candidate.page_index}, "
                        f"source_block={candidate.source_index}, "
                        f"native_label={candidate.native_label!r}, "
                        f"content_preview={_safe_preview(content)}."
                    )
                start, end = span
                canonical_content = markdown[start:end]
                cursor = end
            x0, y0, x1, y1 = candidate.bbox
            page.append(
                {
                    "index": len(page),
                    "label": candidate.label,
                    "native_label": candidate.native_label,
                    "bbox_2d": list(candidate.bbox),
                    "polygon": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
                    "content": canonical_content,
                }
            )
        pages.append(page)
    return pages


def _normalize_markdown(markdown: str) -> str:
    without_nuls = strip_nul_chars_from_string(markdown)
    return _TEMP_IMAGE_ONLY_LINE_RE.sub(
        lambda match: match.group("line_end"), without_nuls
    )


def normalize_mineru_output(
    *,
    markdown: str,
    content_list: object,
    metadata: MineruRawOutputMetadata,
) -> OcrParseResult:
    """Admit one runner-selected MinerU v2 output into canonical OCR data."""

    if metadata.content_list_version != "v2":
        raise MineruRuntimeError(
            "MinerU content-list version was unsupported: "
            f"{metadata.content_list_version!r}."
        )
    normalized_markdown = _normalize_markdown(markdown)
    if not normalized_markdown.strip():
        raise MineruRuntimeError(
            "MinerU Markdown output was empty after normalization."
        )
    sanitized_content_list = strip_nul_chars(content_list)
    candidate_pages = _convert_v2(sanitized_content_list)
    raw_pages = _canonical_pages(
        candidate_pages,
        markdown=normalized_markdown,
        content_list_version=metadata.content_list_version,
    )
    try:
        blocks = parse_external_ocr_blocks_payload(raw_pages)
    except ValueError as exc:
        raise MineruRuntimeError(
            f"MinerU canonical OCR conversion failed: {exc}"
        ) from exc
    return OcrParseResult(
        markdown=normalized_markdown,
        blocks=blocks,
        provider_name=metadata.provider,
        provider_version=metadata.version,
        provider_metadata=OcrProviderMetadata(
            method=metadata.method,
            backend=metadata.backend,
            effort=metadata.effort,
            content_list_version=metadata.content_list_version,
        ),
    )


def _read_bounded_bytes(path: Path, *, limit: int, description: str) -> bytes:
    try:
        with path.open("rb") as stream:
            payload = stream.read(limit + 1)
    except OSError as exc:
        raise MineruRuntimeError(
            f"MinerU selected {description} output could not be read."
        ) from exc
    if len(payload) > limit:
        raise MineruRuntimeError(
            f"MinerU selected {description} output exceeded the {limit}-byte limit."
        )
    return payload


class MineruProvider:
    """Run MinerU and admit its selected v2 output as canonical OCR data."""

    def __init__(
        self,
        readiness: MineruRuntimeStatus,
        *,
        runner: _MineruRunner | None,
    ) -> None:
        if readiness.available and runner is None:
            raise ValueError("Available MinerU provider requires a raw runner.")
        if not readiness.available and runner is not None:
            raise ValueError("Unavailable MinerU provider cannot have a raw runner.")
        if runner is not None and runner.readiness != readiness:
            raise ValueError("MinerU provider readiness must match its raw runner.")
        self.readiness = readiness
        self.runner = runner
        self._invocation = (
            runner.invocation if runner is not None else MineruInvocationSettings()
        )
        self._identity = OcrProviderIdentity(
            name=MINERU_PROVIDER_NAME,
            version=readiness.version,
        )

    @property
    def identity(self) -> OcrProviderIdentity:
        return self._identity

    async def ensure_ready(self, *, verify_generation: bool = True) -> None:
        del verify_generation
        if not self.readiness.available:
            raise OcrProviderUnavailableError(
                f"MinerU OCR execution is unavailable: {self.readiness.reason}"
            )

    async def parse_pdf(self, source_pdf: bytes) -> OcrParseResult:
        runner = self.runner
        if runner is None:
            raise OcrProviderUnavailableError(
                f"MinerU OCR execution is unavailable: {self.readiness.reason}"
            )
        async with runner.run_pdf(source_pdf) as output:
            markdown_bytes = _read_bounded_bytes(
                output.markdown_path,
                limit=MINERU_MAX_MARKDOWN_BYTES,
                description="Markdown",
            )
            content_list_bytes = _read_bounded_bytes(
                output.content_list_path,
                limit=MINERU_MAX_CONTENT_LIST_BYTES,
                description="v2 content-list",
            )
            try:
                markdown = markdown_bytes.decode("utf-8")
            except UnicodeError as exc:
                raise MineruRuntimeError(
                    "MinerU selected Markdown output was not valid UTF-8."
                ) from exc
            try:
                content_list_text = content_list_bytes.decode("utf-8")
                content_list = json.loads(content_list_text)
            except (UnicodeError, json.JSONDecodeError) as exc:
                raise MineruRuntimeError(
                    "MinerU selected v2 content-list output was malformed."
                ) from exc
            return normalize_mineru_output(
                markdown=markdown,
                content_list=content_list,
                metadata=output.metadata,
            )

    def runtime_observability_payload(
        self,
        *,
        verify_generation: bool,
    ) -> dict[str, OcrObservabilityValue]:
        invocation_fields = self._invocation.observability_fields()
        return {
            **{
                key: value
                for key, value in invocation_fields.items()
                if key not in {"ocr_provider", "ocr_provider_version"}
            },
            "verify_generation": verify_generation,
        }
