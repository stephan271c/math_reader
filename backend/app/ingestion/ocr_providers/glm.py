"""GLM-OCR adapter for the canonical OCR provider contract."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from types import TracebackType
from typing import Protocol, cast

from app.core.config import Settings
from app.db.sanitization import strip_nul_chars_from_string
from app.ingestion.ocr_providers.contracts import (
    OcrParseResult,
    OcrRawResult,
)
from app.ingestion.ocr_providers.glm_runtime import GLM_OCR_MODEL, GlmOcrRuntimeManager
from doc_processing.layout.artifacts.ocr_blocks import (
    OcrBlocksPayload,
    parse_external_ocr_blocks_payload,
)
from doc_processing.layout.artifacts.ocr_content import CanonicalOcrContent


logger = logging.getLogger(__name__)


def normalize_glm_output(result: OcrRawResult) -> OcrParseResult:
    """Retain Markdown even when individual provider geometry cannot be used."""
    blocks: OcrBlocksPayload = []
    if not isinstance(result.blocks, list):
        logger.warning("GLM geometry omitted: invalid page-list shape.")
    else:
        for page_index, raw_page in enumerate(result.blocks):
            blocks.append([])
            if not isinstance(raw_page, list):
                logger.warning(
                    "GLM geometry omitted: page=%d reason=invalid_page", page_index
                )
                continue
            for block_index, raw_block in enumerate(raw_page):
                try:
                    page = parse_external_ocr_blocks_payload(
                        [[raw_block]],
                        # Extra provider metadata does not invalidate geometry.
                        discard_block_keys=raw_block.keys()
                        if isinstance(raw_block, dict)
                        else (),
                        normalize_text=strip_nul_chars_from_string,
                    )[0]
                except ValueError:
                    logger.warning(
                        "GLM geometry omitted: page=%d source_block=%d reason=invalid_block",
                        page_index,
                        block_index,
                    )
                    continue
                blocks[-1].extend(page)
    return OcrParseResult(
        content=CanonicalOcrContent.from_owned(
            markdown=strip_nul_chars_from_string(result.markdown or ""),
            blocks=blocks,
        )
    )


class _GlmOcrResponse(Protocol):
    markdown_result: str | None
    json_result: object


class _GlmOcrParser(Protocol):
    def __enter__(self) -> _GlmOcrParser: ...

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None: ...

    def parse(
        self,
        path: str,
        *,
        save_layout_visualization: bool,
    ) -> _GlmOcrResponse: ...


def _build_glm_ocr_parser(
    *,
    mode: str,
    model: str,
    ocr_api_host: str,
    ocr_api_port: int,
    connect_timeout_seconds: int,
    layout_device: str,
    enable_layout: bool,
) -> _GlmOcrParser:
    # Keep importing the optional provider SDK at the concrete adapter boundary.
    from glmocr import GlmOcr

    return cast(
        _GlmOcrParser,
        GlmOcr(
            mode=mode,
            model=model,
            ocr_api_host=ocr_api_host,
            ocr_api_port=ocr_api_port,
            _dotted={
                "pipeline.ocr_api.connect_timeout": connect_timeout_seconds,
            },
            layout_device=layout_device,
            enable_layout=enable_layout,
        ),
    )


class GlmOcrProvider:
    """Invoke GLM-OCR and admit its raw response into canonical OCR data."""

    name = "glmocr"
    normalize = staticmethod(normalize_glm_output)

    def __init__(
        self,
        settings: Settings,
        *,
        runtime_manager: GlmOcrRuntimeManager,
    ) -> None:
        self.settings = settings
        self.runtime_manager = runtime_manager

    async def ensure_ready(self, *, verify_generation: bool = True) -> None:
        await self.runtime_manager.ensure_runtime_async(
            verify_generation=verify_generation
        )

    async def parse_pdf(self, source_pdf: bytes) -> OcrRawResult:
        return await asyncio.to_thread(self._parse_pdf_sync, source_pdf)

    def _parse_pdf_sync(self, source_pdf: bytes) -> OcrRawResult:
        with TemporaryDirectory(prefix="math-reader-ocr-") as temp_dir:
            input_pdf_path = Path(temp_dir) / "source.pdf"
            input_pdf_path.write_bytes(source_pdf)
            return self._parse_path(input_pdf_path)

    def _parse_path(self, input_pdf_path: Path) -> OcrRawResult:
        with _build_glm_ocr_parser(
            mode="selfhosted",
            model=GLM_OCR_MODEL,
            ocr_api_host=self.settings.ocr_api_host,
            ocr_api_port=self.settings.ocr_api_port,
            # The SDK performs a second generation preflight after Math Reader's
            # runtime probe, so both checks need the same cold-start budget.
            connect_timeout_seconds=self.settings.ocr_startup_timeout_seconds,
            layout_device=self.settings.ocr_layout_device,
            enable_layout=self.settings.ocr_enable_layout,
        ) as parser:
            response = parser.parse(
                str(input_pdf_path),
                save_layout_visualization=False,
            )

        return OcrRawResult(
            markdown=response.markdown_result, blocks=response.json_result
        )
