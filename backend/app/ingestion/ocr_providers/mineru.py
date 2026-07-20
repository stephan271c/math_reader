"""MinerU adapter for the canonical OCR provider contract."""

from __future__ import annotations

from dataclasses import dataclass
import html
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
    MINERU_PROVIDER_NAME,
    MineruInvocationSettings,
    MineruRawOutput,
    MineruRawOutputMetadata,
    MineruRuntimeError,
)
from app.settings.ocr import MineruRuntimeStatus
from doc_processing.layout.bbox_index import parse_external_ocr_blocks_payload
from doc_processing.matching.text_spans import find_strict_full_text_span


CanonicalLabel: TypeAlias = Literal["text", "formula", "table", "image"]
RawBlock: TypeAlias = dict[str, object]
_RenderedMember: TypeAlias = tuple[
    CanonicalLabel,
    str,
    str,
    str,
    str | None,
]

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

    async def run_pdf(
        self,
        source_pdf: bytes,
    ) -> MineruRawOutput: ...


@dataclass(frozen=True, slots=True)
class _BlockCandidate:
    page_index: int
    source_index: int
    label: CanonicalLabel
    native_label: str
    member_key: str
    member_context: str
    bbox: list[int]
    expected_content: str | None


def _as_list(value: object, *, context: str) -> list[object]:
    if not isinstance(value, list):
        raise MineruRuntimeError(f"{context} must be a list.")
    return cast(list[object], value)


def _as_block(value: object, *, context: str) -> RawBlock:
    if not isinstance(value, dict):
        raise MineruRuntimeError(f"{context} must be an object.")
    return cast(RawBlock, value)


def _as_string(value: object, *, context: str) -> str:
    if not isinstance(value, str):
        raise MineruRuntimeError(f"{context} must be a string.")
    return value


def _bbox(value: object, *, context: str) -> list[int]:
    if (
        not isinstance(value, list)
        or len(value) != 4
        or any(isinstance(coord, bool) or not isinstance(coord, int) for coord in value)
    ):
        raise MineruRuntimeError(
            f"{context} must contain exactly four integer coordinates."
        )
    bbox = cast(list[int], value)
    if any(coord < 0 or coord > 1000 for coord in bbox):
        raise MineruRuntimeError(
            f"{context} coordinates must be within the 0-1000 domain."
        )
    x0, y0, x1, y1 = bbox
    if x0 >= x1 or y0 >= y1:
        raise MineruRuntimeError(f"{context} must satisfy x0 < x1 and y0 < y1.")
    return list(bbox)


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
    rendered: list[str] = []
    previous_span_type: str | None = None

    def append(fragment: str, *, span_type: str) -> None:
        nonlocal previous_span_type
        if not fragment:
            return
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
        previous_span_type = span_type

    for span_index, raw_span in enumerate(_as_list(value, context=context)):
        span_context = f"{context}[{span_index}]"
        span = _as_block(raw_span, context=span_context)
        span_type = _as_string(span["type"], context=f"{span_context}.type")
        if span_type == "text":
            content = _as_string(span["content"], context=f"{span_context}.content")
            append(
                _markdown_text(content) if escape_markdown_text else content,
                span_type=span_type,
            )
        elif span_type == "equation_inline":
            content = _as_string(span["content"], context=f"{span_context}.content")
            if content.strip():
                equation = (
                    html.escape(content, quote=False)
                    if html_escape_equations
                    else content
                )
                append(f"${equation}$", span_type=span_type)
        elif span_type == "hyperlink":
            content = _as_string(span["content"], context=f"{span_context}.content")
            label = _markdown_text(content)
            if "children" in span:
                label = _render_spans(
                    span["children"],
                    context=f"{span_context}.children",
                )
            if not label.strip():
                continue
            url = _as_string(span["url"], context=f"{span_context}.url")
            append(f"[{label}]({url})", span_type=span_type)
        else:
            raise MineruRuntimeError(
                f"{span_context}.type has unsupported value: {span_type!r}."
            )
    return "".join(rendered)


def _caption_members(
    content: RawBlock,
    *,
    field: str,
    context: str,
) -> list[_RenderedMember]:
    members: list[_RenderedMember] = []
    for span_index, span in enumerate(
        _as_list(content.get(field, []), context=f"{context}.{field}")
    ):
        member_context = f"{context}.{field}[{span_index}]"
        rendered = _render_spans([span], context=f"{context}.{field}")
        if rendered.strip():
            members.append(("text", field, field, member_context, rendered))
    return members


def _list_content(content: RawBlock, *, context: str) -> str:
    rendered_items: list[str] = []
    for item_index, raw_item in enumerate(
        _as_list(content["list_items"], context=f"{context}.list_items")
    ):
        item_context = f"{context}.list_items[{item_index}]"
        item = _as_block(raw_item, context=item_context)
        item_type = _as_string(item["item_type"], context=f"{item_context}.item_type")
        if item_type != "text":
            raise MineruRuntimeError(
                f"{item_context}.item_type has unsupported value: {item_type!r}."
            )
        rendered = _render_spans(
            item["item_content"], context=f"{item_context}.item_content"
        ).rstrip()
        if rendered.strip():
            rendered_items.append(rendered)
    if not rendered_items:
        return ""
    list_type = _as_string(content["list_type"], context=f"{context}.list_type")
    if list_type not in {"text_list", "reference_list"}:
        raise MineruRuntimeError(
            f"{context}.list_type has unsupported value: {list_type!r}."
        )
    return ("  \n" if list_type == "text_list" else "\n\n").join(rendered_items)


def _simple_members(
    content: RawBlock,
    *,
    native_label: str,
    context: str,
) -> list[_RenderedMember]:
    if native_label == "title":
        rendered = _render_spans(
            content["title_content"], context=f"{context}.title_content"
        )
        if not rendered.strip():
            return []
        level = content["level"]
        if isinstance(level, bool) or not isinstance(level, int) or not 1 <= level <= 6:
            raise MineruRuntimeError(
                f"{context}.level must be an integer from 1 through 6."
            )
        expected = f"{'#' * level} {rendered}"
        label: CanonicalLabel = "text"
    elif native_label == "paragraph":
        expected = _render_spans(
            content["paragraph_content"], context=f"{context}.paragraph_content"
        )
        label = "text"
    elif native_label in {"list", "index"}:
        expected = _list_content(content, context=context)
        label = "text"
    elif native_label == "equation_interline":
        math = _as_string(content["math_content"], context=f"{context}.math_content")
        if not math.strip():
            return []
        math_type = _as_string(content["math_type"], context=f"{context}.math_type")
        if math_type != "latex":
            raise MineruRuntimeError(
                f"{context}.math_type has unsupported value: {math_type!r}."
            )
        expected = f"$$\n{math}\n$$"
        label = "formula"
    else:
        raise AssertionError(f"Unhandled simple MinerU block: {native_label}")
    if not expected.strip():
        return []
    return [(label, native_label, native_label, context, expected)]


def _code_members(
    content: RawBlock,
    *,
    native_label: Literal["code", "algorithm"],
    context: str,
) -> list[_RenderedMember]:
    body_field = f"{native_label}_content"
    caption_field = f"{native_label}_caption"
    footnote_field = f"{native_label}_footnote"
    members = _caption_members(content, field=caption_field, context=context)
    body = _render_spans(
        content[body_field],
        context=f"{context}.{body_field}",
        escape_markdown_text=native_label != "code",
        html_escape_equations=native_label == "algorithm",
        space_equation_boundaries=native_label != "algorithm",
    )
    if body.strip():
        if native_label == "code":
            language = _as_string(
                content.get("code_language", ""),
                context=f"{context}.code_language",
            )
            rendered_body = f"```{language}\n{body}\n```"
        else:
            rendered_body = (
                '<div class="mineru-algorithm" '
                'style="white-space: pre-wrap; font-family:monospace;">\n'
                f"{body}\n</div>"
            )
        members.append(
            (
                "text",
                native_label,
                native_label,
                f"{context}.{body_field}",
                rendered_body,
            )
        )
    members.extend(_caption_members(content, field=footnote_field, context=context))
    return members


def _table_members(content: RawBlock, *, context: str) -> list[_RenderedMember]:
    members = _caption_members(content, field="table_caption", context=context)
    table_html = _as_string(content["html"], context=f"{context}.html")
    if table_html.strip():
        members.append(("table", "table", "table", f"{context}.html", table_html))
    members.extend(_caption_members(content, field="table_footnote", context=context))
    return members


def _visual_members(
    content: RawBlock,
    *,
    native_label: Literal["image", "chart"],
    context: str,
) -> list[_RenderedMember]:
    members: list[_RenderedMember] = [
        ("image", native_label, native_label, context, None)
    ]
    visual_text = _as_string(content.get("content", ""), context=f"{context}.content")
    if visual_text.strip():
        members.append(
            (
                "table" if "<table" in visual_text.lower() else "text",
                f"{native_label}_content",
                f"{native_label}_content",
                f"{context}.content",
                visual_text,
            )
        )
    members.extend(
        _caption_members(content, field=f"{native_label}_caption", context=context)
    )
    members.extend(
        _caption_members(content, field=f"{native_label}_footnote", context=context)
    )
    return members


def _block_members(
    block: RawBlock,
    *,
    native_label: str,
    context: str,
) -> list[_RenderedMember]:
    content = _as_block(block["content"], context=f"{context}.content")
    content_context = f"{context}.content"
    if native_label in {
        "title",
        "paragraph",
        "list",
        "index",
        "equation_interline",
    }:
        return _simple_members(
            content,
            native_label=native_label,
            context=content_context,
        )
    if native_label in {"code", "algorithm"}:
        return _code_members(
            content,
            native_label=cast(Literal["code", "algorithm"], native_label),
            context=content_context,
        )
    if native_label == "table":
        return _table_members(content, context=content_context)
    return _visual_members(
        content,
        native_label=cast(Literal["image", "chart"], native_label),
        context=content_context,
    )


def _convert_v2(payload: object) -> list[list[list[_BlockCandidate]]]:
    raw_pages = _as_list(payload, context="MinerU v2 content list")
    if not raw_pages:
        raise MineruRuntimeError(
            "MinerU v2 content list must contain at least one page."
        )
    pages: list[list[list[_BlockCandidate]]] = []
    for page_index, raw_page in enumerate(raw_pages):
        entries = _as_list(raw_page, context=f"MinerU v2 page [{page_index}]")
        page: list[list[_BlockCandidate]] = []
        for source_index, raw_entry in enumerate(entries):
            context = f"MinerU v2 block [{page_index}][{source_index}]"
            block = _as_block(raw_entry, context=context)
            native_label = _as_string(block["type"], context=f"{context}.type")
            if native_label in _DISCARDED_DECORATION_TYPES:
                continue
            if native_label not in _SUPPORTED_BLOCK_TYPES:
                raise MineruRuntimeError(
                    f"{context}.type has unsupported value: {native_label!r}."
                )
            members = _block_members(
                block,
                native_label=native_label,
                context=context,
            )
            if not members:
                continue
            bbox = _bbox(block["bbox"], context=f"{context}.bbox")
            page.append(
                [
                    _BlockCandidate(
                        page_index=page_index,
                        source_index=source_index,
                        label=label,
                        native_label=member_native_label,
                        member_key=member_key,
                        member_context=member_context,
                        bbox=bbox,
                        expected_content=expected_content,
                    )
                    for (
                        label,
                        member_native_label,
                        member_key,
                        member_context,
                        expected_content,
                    ) in members
                ]
            )
        pages.append(page)
    return pages


def _safe_preview(content: str) -> str:
    bounded = content[:_ALIGNMENT_PREVIEW_CHARS]
    suffix = "..." if len(content) > _ALIGNMENT_PREVIEW_CHARS else ""
    return f"{bounded!r}{suffix}"


def _alignment_context(
    candidate: _BlockCandidate,
    *,
    content_list_version: str,
) -> str:
    return (
        f"content_list_version={content_list_version}, "
        f"page={candidate.page_index}, "
        f"source_block={candidate.source_index}, "
        f"native_label={candidate.native_label!r}, "
        f"member={candidate.member_context!r}"
    )


def _canonical_block(
    candidate: _BlockCandidate,
    *,
    index: int,
    content: str | None,
) -> RawBlock:
    x0, y0, x1, y1 = candidate.bbox
    return {
        "index": index,
        "label": candidate.label,
        "native_label": candidate.native_label,
        "bbox_2d": list(candidate.bbox),
        "polygon": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
        "content": content,
    }


def _canonical_pages(
    candidate_pages: list[list[list[_BlockCandidate]]],
    *,
    markdown: str,
    content_list_version: str,
) -> list[list[RawBlock]]:
    pages: list[list[RawBlock]] = []
    cursor = 0
    for candidate_groups in candidate_pages:
        page: list[RawBlock] = []
        for candidates in candidate_groups:
            field_cursors: dict[str, int] = {}
            located: list[tuple[int, int, _BlockCandidate]] = []
            images: list[_BlockCandidate] = []
            for candidate in candidates:
                content = candidate.expected_content
                if content is None:
                    images.append(candidate)
                    continue
                search_at = field_cursors.get(candidate.member_key, cursor)
                span = find_strict_full_text_span(markdown, content, start_at=search_at)
                if span is None:
                    raise MineruRuntimeError(
                        "MinerU textual member did not align monotonically: "
                        f"{_alignment_context(candidate, content_list_version=content_list_version)}, "
                        f"content_preview={_safe_preview(content)}."
                    )
                start, end = span
                field_cursors[candidate.member_key] = end
                located.append((start, end, candidate))

            located.sort(key=lambda item: (item[0], item[1]))
            for previous, current in zip(located, located[1:]):
                if current[0] < previous[1]:
                    raise MineruRuntimeError(
                        "MinerU textual members overlapped after alignment: "
                        f"{_alignment_context(current[2], content_list_version=content_list_version)}, "
                        f"previous_member={previous[2].member_context!r}."
                    )

            for image_candidate in images:
                page.append(
                    _canonical_block(image_candidate, index=len(page), content=None)
                )

            runs: list[tuple[int, int, _BlockCandidate]] = []
            for start, end, candidate in located:
                if (
                    runs
                    and runs[-1][2].member_key == candidate.member_key
                    and runs[-1][2].label == candidate.label
                    and not markdown[runs[-1][1] : start].strip()
                ):
                    run_start, _, run_candidate = runs[-1]
                    runs[-1] = (run_start, end, run_candidate)
                else:
                    runs.append((start, end, candidate))
            for start, end, candidate in runs:
                page.append(
                    _canonical_block(
                        candidate,
                        index=len(page),
                        content=markdown[start:end],
                    )
                )
            if located:
                cursor = located[-1][1]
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
    try:
        candidate_pages = _convert_v2(sanitized_content_list)
    except (KeyError, IndexError, TypeError) as exc:
        raise MineruRuntimeError(
            "MinerU v2 content list had a malformed shape."
        ) from exc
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
        output = await runner.run_pdf(source_pdf)
        return normalize_mineru_output(
            markdown=output.markdown,
            content_list=output.content_list,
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
