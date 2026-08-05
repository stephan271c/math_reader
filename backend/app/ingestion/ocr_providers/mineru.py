"""MinerU adapter for the canonical OCR provider contract."""

from __future__ import annotations

from dataclasses import dataclass
import html
import re
from typing import Literal, Protocol, TypeAlias, cast

from app.db.sanitization import strip_nul_chars_from_string
from app.ingestion.ocr_providers.contracts import (
    OcrDiagnosticValue,
    OcrParseResult,
    OcrProviderIdentity,
    OcrProviderMetadata,
    OcrProviderUnavailableError,
)
from app.ingestion.ocr_providers.mineru_runtime import (
    MINERU_CONTENT_LIST_VERSION,
    MINERU_PROVIDER_NAME,
    MineruExecutionContext,
    MineruInvocationSettings,
    MineruRawOutput,
    MineruRuntimeError,
    UnavailableMineruRuntime,
)
from doc_processing.layout.artifacts.ocr_blocks import (
    OcrBlocksPayload,
    OcrPageBlocks,
    OcrTextBlock,
)
from doc_processing.layout.artifacts.ocr_content import CanonicalOcrContent
from doc_processing.matching.text_spans import find_strict_full_text_span


CanonicalLabel: TypeAlias = Literal["text", "formula", "table"]
RawBlock: TypeAlias = dict[str, object]
_RenderedBody: TypeAlias = tuple[CanonicalLabel, str, str, str]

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
    @property
    def execution_context(self) -> MineruExecutionContext: ...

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
    member_context: str
    bbox: list[int]
    expected_content: str


def _as_list(value: object, *, context: str) -> list[object]:
    if not isinstance(value, list):
        raise MineruRuntimeError(f"{context} must be a list.")
    return cast(list[object], value)


def _as_block(value: object, *, context: str) -> RawBlock:
    if not isinstance(value, dict):
        raise MineruRuntimeError(f"{context} must be an object.")
    return cast(RawBlock, value)


def _as_string(
    value: object,
    *,
    context: str,
    strip_nuls: bool = False,
) -> str:
    if not isinstance(value, str):
        raise MineruRuntimeError(f"{context} must be a string.")
    return strip_nul_chars_from_string(value) if strip_nuls else value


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


def _markdown_text(content: str, *, initial_line_start: bool) -> str:
    escaped = _UNESCAPED_MARKDOWN_CHAR_RE.sub(r"\\\1", content)
    if initial_line_start:
        return _LEADING_MARKDOWN_LIST_MARKER_RE.sub(r"\1\\\2", escaped)
    # A provider text span can start in the middle of a rendered paragraph,
    # commonly immediately after an inline equation. Prefix it with a non-line
    # character while applying the multiline rule so only real later line starts
    # are escaped.
    return _LEADING_MARKDOWN_LIST_MARKER_RE.sub(
        r"\1\\\2",
        f"\x01{escaped}",
    )[1:]


def _line_start_after(fragment: str, *, initially: bool) -> bool:
    if "\n" in fragment:
        return not fragment.rsplit("\n", 1)[-1].strip(" \t\r")
    if not initially:
        return False
    return not fragment.strip(" \t\r")


def _render_spans(
    value: object,
    *,
    context: str,
    escape_markdown_text: bool = True,
    html_escape_equations: bool = False,
    initial_line_start: bool = True,
    separate_text_spans: bool = False,
    space_equation_boundaries: bool = True,
) -> str:
    rendered: list[str] = []
    previous_span_type: str | None = None
    at_line_start = initial_line_start

    def append(
        fragment: str,
        *,
        span_type: str,
        escape_text: bool = False,
    ) -> None:
        nonlocal at_line_start, previous_span_type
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
            at_line_start = True
        elif needs_separator and (
            span_type == previous_span_type == "equation_inline"
            or space_equation_boundaries
            and (
                span_type == "equation_inline"
                or previous_span_type == "equation_inline"
            )
        ):
            rendered.append(" ")
            at_line_start = False
        if escape_text:
            fragment = _markdown_text(
                fragment,
                initial_line_start=at_line_start,
            )
        rendered.append(fragment)
        at_line_start = _line_start_after(fragment, initially=at_line_start)
        previous_span_type = span_type

    for span_index, raw_span in enumerate(_as_list(value, context=context)):
        span_context = f"{context}[{span_index}]"
        span = _as_block(raw_span, context=span_context)
        span_type = _as_string(span["type"], context=f"{span_context}.type")
        if span_type == "text":
            content = _as_string(
                span["content"],
                context=f"{span_context}.content",
                strip_nuls=True,
            )
            append(
                content,
                span_type=span_type,
                escape_text=escape_markdown_text,
            )
        elif span_type == "equation_inline":
            content = _as_string(
                span["content"],
                context=f"{span_context}.content",
                strip_nuls=True,
            )
            if content.strip():
                equation = (
                    html.escape(content, quote=False)
                    if html_escape_equations
                    else content
                )
                append(f"${equation}$", span_type=span_type)
        elif span_type == "hyperlink":
            content = _as_string(
                span["content"],
                context=f"{span_context}.content",
                strip_nuls=True,
            )
            label = _markdown_text(content, initial_line_start=False)
            if "children" in span:
                label = _render_spans(
                    span["children"],
                    context=f"{span_context}.children",
                    initial_line_start=False,
                )
            if not label.strip():
                continue
            url = _as_string(
                span["url"],
                context=f"{span_context}.url",
                strip_nuls=True,
            )
            append(f"[{label}]({url})", span_type=span_type)
        else:
            raise MineruRuntimeError(
                f"{span_context}.type has unsupported value: {span_type!r}."
            )
    return "".join(rendered)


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


def _render_simple_block(
    content: RawBlock,
    *,
    native_label: str,
    context: str,
) -> _RenderedBody | None:
    if native_label == "title":
        rendered = _render_spans(
            content["title_content"],
            context=f"{context}.title_content",
            initial_line_start=False,
        )
        if not rendered.strip():
            return None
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
        math = _as_string(
            content["math_content"],
            context=f"{context}.math_content",
            strip_nuls=True,
        )
        if not math.strip():
            return None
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
        return None
    return label, native_label, context, expected


def _render_code_body(
    content: RawBlock,
    *,
    native_label: Literal["code", "algorithm"],
    context: str,
) -> _RenderedBody | None:
    body_field = f"{native_label}_content"
    body = _render_spans(
        content[body_field],
        context=f"{context}.{body_field}",
        escape_markdown_text=native_label != "code",
        html_escape_equations=native_label == "algorithm",
        space_equation_boundaries=native_label != "algorithm",
    )
    if not body.strip():
        return None
    if native_label == "code":
        language = _as_string(
            content.get("code_language", ""),
            context=f"{context}.code_language",
            strip_nuls=True,
        )
        rendered_body = f"```{language}\n{body}\n```"
    else:
        rendered_body = (
            '<div class="mineru-algorithm" '
            'style="white-space: pre-wrap; font-family:monospace;">\n'
            f"{body}\n</div>"
        )
    return "text", native_label, f"{context}.{body_field}", rendered_body


def _render_visual_body(
    content: RawBlock,
    *,
    native_label: Literal["image", "chart"],
    context: str,
) -> _RenderedBody | None:
    visual_text = _as_string(
        content.get("content", ""),
        context=f"{context}.content",
        strip_nuls=True,
    )
    if not visual_text.strip():
        return None
    return (
        "table" if "<table" in visual_text.lower() else "text",
        f"{native_label}_content",
        f"{context}.content",
        visual_text,
    )


def _render_block(
    block: RawBlock,
    *,
    native_label: str,
    context: str,
) -> _RenderedBody | None:
    content = _as_block(block["content"], context=f"{context}.content")
    content_context = f"{context}.content"
    if native_label in {
        "title",
        "paragraph",
        "list",
        "index",
        "equation_interline",
    }:
        return _render_simple_block(
            content,
            native_label=native_label,
            context=content_context,
        )
    # V2 compound captions lack an independent trustworthy bbox and may merge
    # captions or preceding prose. Their text stays Markdown-only; only the body
    # gets geometry.
    if native_label in {"code", "algorithm"}:
        return _render_code_body(
            content,
            native_label=cast(Literal["code", "algorithm"], native_label),
            context=content_context,
        )
    if native_label == "table":
        table_html = _as_string(
            content["html"],
            context=f"{content_context}.html",
            strip_nuls=True,
        )
        if not table_html.strip():
            return None
        return "table", "table", f"{content_context}.html", table_html
    return _render_visual_body(
        content,
        native_label=cast(Literal["image", "chart"], native_label),
        context=content_context,
    )


def _convert_v2(payload: object) -> list[list[_BlockCandidate]]:
    raw_pages = _as_list(payload, context="MinerU v2 content list")
    if not raw_pages:
        raise MineruRuntimeError(
            "MinerU v2 content list must contain at least one page."
        )
    pages: list[list[_BlockCandidate]] = []
    # In v2 the outer array position is the page index; paired block objects do
    # not need a redundant page_idx field.
    for page_index, raw_page in enumerate(raw_pages):
        entries = _as_list(raw_page, context=f"MinerU v2 page [{page_index}]")
        page: list[_BlockCandidate] = []
        for source_index, raw_entry in enumerate(entries):
            context = f"MinerU v2 block [{page_index}][{source_index}]"
            block = _as_block(raw_entry, context=context)
            native_label = _as_string(block["type"], context=f"{context}.type")
            if native_label in _DISCARDED_DECORATION_TYPES:
                # Paired Markdown omits page numbers, footnotes, and asides, so
                # they cannot provide geometry or advance the alignment cursor.
                continue
            if native_label not in _SUPPORTED_BLOCK_TYPES:
                raise MineruRuntimeError(
                    f"{context}.type has unsupported value: {native_label!r}."
                )
            rendered_body = _render_block(
                block,
                native_label=native_label,
                context=context,
            )
            if rendered_body is None:
                continue
            bbox = _bbox(block["bbox"], context=f"{context}.bbox")
            label, body_native_label, body_context, expected_content = rendered_body
            page.append(
                _BlockCandidate(
                    page_index=page_index,
                    source_index=source_index,
                    label=label,
                    native_label=body_native_label,
                    member_context=body_context,
                    bbox=bbox,
                    expected_content=expected_content,
                )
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
    content: str,
) -> OcrTextBlock:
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
    candidate_pages: list[list[_BlockCandidate]],
    *,
    markdown: str,
    content_list_version: str,
) -> OcrBlocksPayload:
    pages: OcrBlocksPayload = []
    cursor = 0
    for candidates in candidate_pages:
        page: OcrPageBlocks = []
        for candidate in candidates:
            span = find_strict_full_text_span(
                markdown,
                candidate.expected_content,
                start_at=cursor,
            )
            if span is None:
                raise MineruRuntimeError(
                    "MinerU textual member did not align monotonically: "
                    f"{_alignment_context(candidate, content_list_version=content_list_version)}, "
                    f"content_preview={_safe_preview(candidate.expected_content)}."
                )
            start, cursor = span
            page.append(
                _canonical_block(
                    candidate,
                    index=len(page),
                    content=markdown[start:cursor],
                )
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
    invocation: MineruInvocationSettings,
) -> OcrParseResult:
    """Admit one runner-selected MinerU v2 output into canonical OCR data."""

    normalized_markdown = _normalize_markdown(markdown)
    if not normalized_markdown.strip():
        raise MineruRuntimeError(
            "MinerU Markdown output was empty after normalization."
        )
    try:
        candidate_pages = _convert_v2(content_list)
    except (KeyError, IndexError, TypeError) as exc:
        raise MineruRuntimeError(
            "MinerU v2 content list had a malformed shape."
        ) from exc
    blocks = _canonical_pages(
        candidate_pages,
        markdown=normalized_markdown,
        content_list_version=MINERU_CONTENT_LIST_VERSION,
    )
    try:
        return OcrParseResult(
            content=CanonicalOcrContent.from_owned(
                markdown=normalized_markdown,
                blocks=blocks,
            ),
            provider_metadata=OcrProviderMetadata(
                method=invocation.method,
                backend=invocation.backend,
                effort=invocation.effort,
                content_list_version=MINERU_CONTENT_LIST_VERSION,
            ),
        )
    except ValueError as exc:
        raise MineruRuntimeError(
            f"MinerU canonical OCR conversion failed: {exc}"
        ) from exc


class MineruProvider:
    """Run MinerU and admit its selected v2 output as canonical OCR data."""

    __slots__ = ("_runner",)

    _runner: _MineruRunner

    def __init__(
        self,
        runner: _MineruRunner,
    ) -> None:
        self._runner = runner

    @property
    def identity(self) -> OcrProviderIdentity:
        context = self._runner.execution_context
        return OcrProviderIdentity(
            name=MINERU_PROVIDER_NAME,
            version=context.runtime.version,
        )

    async def ensure_ready(self, *, verify_generation: bool = True) -> None:
        del verify_generation

    async def parse_pdf(self, source_pdf: bytes) -> OcrParseResult:
        context = self._runner.execution_context
        output = await self._runner.run_pdf(source_pdf)
        return normalize_mineru_output(
            markdown=output.markdown,
            content_list=output.content_list,
            invocation=context.invocation,
        )

    def runtime_diagnostic_fields(
        self,
        *,
        verify_generation: bool,
    ) -> dict[str, OcrDiagnosticValue]:
        context = self._runner.execution_context
        return {
            **context.invocation.diagnostic_fields(),
            "verify_generation": verify_generation,
        }


class UnavailableMineruProvider:
    """Expose one captured operational MinerU failure at the readiness boundary."""

    def __init__(self, readiness: UnavailableMineruRuntime) -> None:
        self.readiness = readiness
        self._identity = OcrProviderIdentity(name=MINERU_PROVIDER_NAME)
        self._invocation = MineruInvocationSettings()

    @property
    def identity(self) -> OcrProviderIdentity:
        return self._identity

    async def ensure_ready(self, *, verify_generation: bool = True) -> None:
        del verify_generation
        raise OcrProviderUnavailableError(
            f"MinerU OCR execution is unavailable: {self.readiness.reason}"
        )

    async def parse_pdf(self, source_pdf: bytes) -> OcrParseResult:
        del source_pdf
        raise OcrProviderUnavailableError(
            f"MinerU OCR execution is unavailable: {self.readiness.reason}"
        )

    def runtime_diagnostic_fields(
        self,
        *,
        verify_generation: bool,
    ) -> dict[str, OcrDiagnosticValue]:
        return {
            **self._invocation.diagnostic_fields(),
            "verify_generation": verify_generation,
        }
