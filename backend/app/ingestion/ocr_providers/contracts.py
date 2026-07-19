"""Provider-neutral contracts for canonical OCR results."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol, TypeAlias

from doc_processing.layout.bbox_index import OcrBlocksPayload


OcrObservabilityValue: TypeAlias = str | int | bool | None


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

    def __post_init__(self) -> None:
        if self.model is not None and not self.model.strip():
            raise ValueError("OCR provider model must be non-empty when present.")

    def observability_fields(self) -> dict[str, str]:
        if self.model is None:
            return {}
        return {"ocr_model": self.model}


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
