"""MinerU adapter for the canonical OCR provider contract."""

from __future__ import annotations

from contextlib import AbstractAsyncContextManager
import json
from typing import Literal, Protocol, TypeAlias, cast

from app.ingestion.ocr_providers.contracts import (
    OcrObservabilityValue,
    OcrParseResult,
    OcrProviderIdentity,
)
from app.ingestion.ocr_providers.mineru_runtime import (
    MINERU_PROVIDER_NAME,
    MineruInvocationSettings,
    MineruRawOutputDescriptor,
    MineruRawOutputMetadata,
    MineruRuntimeError,
)
from app.settings.ocr import MineruRuntimeStatus
from doc_processing.layout.bbox_index import parse_external_ocr_blocks_payload


CanonicalLabel: TypeAlias = Literal["text", "formula", "table", "image"]
RawBlock: TypeAlias = dict[str, object]
RawPages: TypeAlias = list[list[RawBlock]]

_LABEL_BY_V2_TYPE: dict[str, CanonicalLabel] = {
    "title": "text",
    "paragraph": "text",
    "list": "text",
    "index": "text",
    "code": "text",
    "algorithm": "text",
    "equation_interline": "formula",
    "table": "table",
    "image": "image",
    "chart": "image",
}
_LABEL_BY_V1_TYPE: dict[str, CanonicalLabel] = {
    "text": "text",
    "ref_text": "text",
    "list": "text",
    "code": "text",
    "equation": "formula",
    "table": "table",
    "image": "image",
    "chart": "image",
}
_V2_SPAN_FIELD = {
    "title": "title_content",
    "paragraph": "paragraph_content",
    "code": "code_content",
    "algorithm": "algorithm_content",
}


class _MineruRunner(Protocol):
    readiness: MineruRuntimeStatus
    invocation: MineruInvocationSettings

    def run_pdf(
        self,
        source_pdf: bytes,
    ) -> AbstractAsyncContextManager[MineruRawOutputDescriptor]: ...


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


def _flatten_v2_spans(value: object, *, context: str) -> str:
    spans = _require_list(value, context=context)
    parts: list[str] = []
    for span_index, raw_span in enumerate(spans):
        span_context = f"{context}[{span_index}]"
        span = _require_block(raw_span, context=span_context)
        parts.append(
            _require_string(span.get("content"), context=f"{span_context}.content")
        )
    return "".join(parts)


def _v2_content(block: RawBlock, native_label: str, *, context: str) -> str | None:
    content = _require_block(block.get("content"), context=f"{context}.content")

    if native_label in ("image", "chart"):
        return None
    if span_field := _V2_SPAN_FIELD.get(native_label):
        return _flatten_v2_spans(
            content.get(span_field),
            context=f"{context}.content.{span_field}",
        )
    if native_label in ("list", "index"):
        raw_items = _require_list(
            content.get("list_items"),
            context=f"{context}.content.list_items",
        )
        items: list[str] = []
        for item_index, raw_item in enumerate(raw_items):
            item_context = f"{context}.content.list_items[{item_index}]"
            item = _require_block(raw_item, context=item_context)
            items.append(
                _flatten_v2_spans(
                    item.get("item_content"),
                    context=f"{item_context}.item_content",
                )
            )
        return "\n".join(items)
    if native_label == "equation_interline":
        return _require_string(
            content.get("math_content"),
            context=f"{context}.content.math_content",
        )
    if native_label == "table":
        return _require_string(
            content.get("html"),
            context=f"{context}.content.html",
        )
    raise AssertionError(f"Unmapped supported MinerU v2 type: {native_label}")


def _v1_content(block: RawBlock, native_label: str, *, context: str) -> str | None:
    if native_label in ("image", "chart"):
        return None
    if native_label in ("text", "ref_text", "equation"):
        return _require_string(block.get("text"), context=f"{context}.text")
    if native_label == "table":
        return _require_string(block.get("table_body"), context=f"{context}.table_body")
    if native_label == "code":
        return _require_string(block.get("code_body"), context=f"{context}.code_body")
    if native_label == "list":
        raw_items = _require_list(
            block.get("list_items"), context=f"{context}.list_items"
        )
        return "\n".join(
            _require_string(item, context=f"{context}.list_items[{item_index}]")
            for item_index, item in enumerate(raw_items)
        )
    raise AssertionError(f"Unmapped supported MinerU v1 type: {native_label}")


def _canonical_block(
    block: RawBlock,
    *,
    index: int,
    label: CanonicalLabel,
    native_label: str,
    content: str | None,
    context: str,
) -> RawBlock:
    bbox = _require_bbox(block, context=context)
    x0, y0, x1, y1 = bbox
    return {
        "index": index,
        "label": label,
        "native_label": native_label,
        "bbox_2d": bbox,
        "polygon": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
        "content": content,
    }


def _convert_v2(payload: object) -> RawPages:
    raw_pages = _require_list(payload, context="MinerU v2 content list")
    pages: RawPages = []
    for page_index, raw_page in enumerate(raw_pages):
        page_entries = _require_list(raw_page, context=f"MinerU v2 page [{page_index}]")
        page: list[RawBlock] = []
        for source_index, raw_entry in enumerate(page_entries):
            context = f"MinerU v2 block [{page_index}][{source_index}]"
            block = _require_block(raw_entry, context=context)
            native_label = _require_string(block.get("type"), context=f"{context}.type")
            label = _LABEL_BY_V2_TYPE.get(native_label)
            if label is None:
                continue
            page.append(
                _canonical_block(
                    block,
                    index=len(page),
                    label=label,
                    native_label=native_label,
                    content=_v2_content(block, native_label, context=context),
                    context=context,
                )
            )
        pages.append(page)
    return pages


def _convert_v1(payload: object) -> RawPages:
    raw_entries = _require_list(payload, context="MinerU v1 content list")
    entries: list[tuple[RawBlock, int, str]] = []
    max_page_index = -1
    for source_index, raw_entry in enumerate(raw_entries):
        context = f"MinerU v1 block [{source_index}]"
        block = _require_block(raw_entry, context=context)
        page_index = block.get("page_idx")
        if (
            isinstance(page_index, bool)
            or not isinstance(page_index, int)
            or page_index < 0
        ):
            raise MineruRuntimeError(
                f"{context}.page_idx must be a nonnegative integer."
            )
        entries.append((block, page_index, context))
        max_page_index = max(max_page_index, page_index)

    pages: RawPages = [[] for _ in range(max_page_index + 1)]
    for block, page_index, context in entries:
        native_label = _require_string(block.get("type"), context=f"{context}.type")
        label = _LABEL_BY_V1_TYPE.get(native_label)
        if label is None:
            continue
        page = pages[page_index]
        page.append(
            _canonical_block(
                block,
                index=len(page),
                label=label,
                native_label=native_label,
                content=_v1_content(block, native_label, context=context),
                context=context,
            )
        )
    return pages


def normalize_mineru_output(
    *,
    markdown: str,
    content_list: object,
    metadata: MineruRawOutputMetadata,
) -> OcrParseResult:
    """Map one runner-selected MinerU output directly into canonical OCR data."""

    if metadata.content_list_version == "v2":
        raw_pages = _convert_v2(content_list)
    elif metadata.content_list_version == "v1":
        raw_pages = _convert_v1(content_list)
    else:
        raise MineruRuntimeError(
            "MinerU content-list version was unsupported: "
            f"{metadata.content_list_version!r}."
        )

    try:
        blocks = parse_external_ocr_blocks_payload(raw_pages)
    except ValueError as exc:
        raise MineruRuntimeError(
            f"MinerU canonical OCR conversion failed: {exc}"
        ) from exc
    return OcrParseResult(
        markdown=markdown,
        blocks=blocks,
        provider_name=metadata.provider,
        provider_version=metadata.version,
    )


class MineruProvider:
    """Run MinerU and convert its selected raw output into canonical OCR data."""

    def __init__(self, runner: _MineruRunner) -> None:
        version = runner.readiness.version
        if version is None:
            raise ValueError("MinerU provider requires a versioned ready runtime.")
        self.runner = runner
        self._identity = OcrProviderIdentity(
            name=MINERU_PROVIDER_NAME,
            version=version,
        )

    @property
    def identity(self) -> OcrProviderIdentity:
        return self._identity

    async def ensure_ready(self, *, verify_generation: bool = True) -> None:
        del verify_generation

    async def parse_pdf(self, source_pdf: bytes) -> OcrParseResult:
        async with self.runner.run_pdf(source_pdf) as output:
            try:
                markdown = output.markdown_path.read_bytes().decode("utf-8")
                content_list = json.loads(output.content_list_path.read_bytes())
            except (OSError, UnicodeError, json.JSONDecodeError) as exc:
                raise MineruRuntimeError(
                    "MinerU selected raw output could not be read."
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
        return {
            **self.runner.invocation.observability_fields(),
            "ocr_provider_version": self.identity.version,
            "verify_generation": verify_generation,
        }
