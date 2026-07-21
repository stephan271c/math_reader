"""Provider-neutral contracts for canonical OCR results."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol, TypeAlias

from doc_processing.layout.bbox_index import OcrBlocksPayload, iter_ocr_page_blocks


OcrObservabilityValue: TypeAlias = str | int | bool | None


class OcrProviderUnavailableError(RuntimeError):
    """The selected OCR provider cannot execute in the current process boot."""


@dataclass(frozen=True, slots=True)
class OcrProviderIdentity:
    """Stable provider identity available before runtime work begins."""

    name: str
    version: str | None = None

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("OCR provider name must be non-empty.")
        if self.version is not None and not self.version.strip():
            raise ValueError("OCR provider version must be non-empty when present.")

    def observability_fields(self) -> dict[str, str]:
        fields = {"ocr_provider": self.name}
        if self.version is not None:
            fields["ocr_provider_version"] = self.version
        return fields


@dataclass(frozen=True, slots=True)
class OcrProviderMetadata:
    """Narrow provider metadata attached to one canonical parse result."""

    model: str | None = None
    method: str | None = None
    backend: str | None = None
    effort: str | None = None
    content_list_version: str | None = None

    def __post_init__(self) -> None:
        for field_name, value in (
            ("model", self.model),
            ("method", self.method),
            ("backend", self.backend),
            ("effort", self.effort),
            ("content-list version", self.content_list_version),
        ):
            if value is not None and not value.strip():
                raise ValueError(
                    f"OCR provider {field_name} must be non-empty when present."
                )

    def observability_fields(self) -> dict[str, str]:
        return {
            key: value
            for key, value in (
                ("ocr_model", self.model),
                ("ocr_method", self.method),
                ("ocr_backend", self.backend),
                ("ocr_effort", self.effort),
                ("ocr_content_list_version", self.content_list_version),
            )
            if value is not None
        }


@dataclass(frozen=True, slots=True)
class OcrParseResult:
    """Canonical OCR artifact data admitted by one provider adapter."""

    markdown: str
    blocks: OcrBlocksPayload
    provider_name: str
    provider_version: str | None = None
    provider_metadata: OcrProviderMetadata = OcrProviderMetadata()

    def __post_init__(self) -> None:
        if not self.markdown.strip():
            raise ValueError("OCR markdown output was empty.")
        if not self.blocks:
            raise ValueError("OCR blocks output must contain at least one page.")
        if not any(iter_ocr_page_blocks(self.blocks)):
            raise ValueError(
                "OCR blocks output must contain at least one retained text block."
            )
        OcrProviderIdentity(self.provider_name, self.provider_version)

    def summary_payload(self) -> dict[str, int | str]:
        return {
            "markdown_char_count": len(self.markdown),
            "page_count": len(self.blocks),
            "block_count": sum(len(page) for page in self.blocks),
            **self.provider_metadata.observability_fields(),
        }


class OcrProvider(Protocol):
    """Small execution boundary used by the document OCR orchestrator."""

    @property
    def identity(self) -> OcrProviderIdentity: ...

    async def ensure_ready(self, *, verify_generation: bool = True) -> None: ...

    async def parse_pdf(self, source_pdf: bytes) -> OcrParseResult: ...

    def runtime_observability_payload(
        self,
        *,
        verify_generation: bool,
    ) -> Mapping[str, OcrObservabilityValue]: ...
