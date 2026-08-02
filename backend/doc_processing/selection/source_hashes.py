"""Legacy downstream source-digest contracts retained through TODO 1607."""

from __future__ import annotations

from dataclasses import dataclass

from core.digests import canonical_json_sha256, sha256_hex
from doc_processing.layout.artifacts.ocr_blocks import OcrBlocksPayload

_SHA256_HEX_LENGTH = 64


@dataclass(frozen=True, slots=True)
class ArtifactSourceDigests:
    """Nullable source digests stored on partially populated document artifacts."""

    ocr_markdown_sha256: str | None
    ocr_blocks_sha256: str | None
    source_pdf_sha256: str | None

    def __post_init__(self) -> None:
        for field_name, value in (
            ("ArtifactSourceDigests.ocr_markdown_sha256", self.ocr_markdown_sha256),
            ("ArtifactSourceDigests.ocr_blocks_sha256", self.ocr_blocks_sha256),
            ("ArtifactSourceDigests.source_pdf_sha256", self.source_pdf_sha256),
        ):
            if value is not None:
                _require_sha256_hex(value, field_name)

    def as_artifact_update(self) -> dict[str, str | None]:
        return {
            "ocr_markdown_sha256": self.ocr_markdown_sha256,
            "ocr_blocks_sha256": self.ocr_blocks_sha256,
            "source_pdf_sha256": self.source_pdf_sha256,
        }


def compute_ocr_markdown_sha256(markdown_text: str) -> str:
    if not isinstance(markdown_text, str) or not markdown_text.strip():
        raise ValueError("OCR markdown hash requires non-empty OCR markdown.")
    return sha256_hex(markdown_text)


def _optional_sha256(data: bytes | str | None) -> str | None:
    return None if data is None else sha256_hex(data)


def _require_source_pdf(source_pdf: object, context: str) -> None:
    if not isinstance(source_pdf, bytes):
        raise TypeError(f"{context} must be non-empty bytes.")
    if not source_pdf:
        raise ValueError(f"{context} must be non-empty bytes.")


def _require_sha256_hex(value: object, context: str) -> None:
    if not isinstance(value, str):
        raise ValueError(f"{context} must be a SHA-256 hex digest.")
    if len(value) != _SHA256_HEX_LENGTH:
        raise ValueError(f"{context} must be a SHA-256 hex digest.")
    if value != value.lower():
        raise ValueError(f"{context} must be a lowercase SHA-256 hex digest.")
    if any(character not in "0123456789abcdef" for character in value):
        raise ValueError(f"{context} must be a SHA-256 hex digest.")


def build_artifact_source_digest_update(
    *,
    markdown_text: str | None,
    ocr_blocks: OcrBlocksPayload | None,
    source_pdf: bytes | None,
    trusted_source_pdf_sha256: str | None = None,
) -> ArtifactSourceDigests:
    if markdown_text is not None and not isinstance(markdown_text, str):
        raise TypeError("Artifact source digest markdown_text must be str or None.")
    if ocr_blocks is not None and not isinstance(ocr_blocks, list):
        raise TypeError("Artifact source digest ocr_blocks must be a list or None.")
    if source_pdf is not None and not isinstance(source_pdf, bytes):
        raise TypeError("Artifact source digest source_pdf must be bytes or None.")
    if trusted_source_pdf_sha256 is not None and source_pdf is None:
        raise ValueError("Trusted source PDF digest requires source PDF bytes.")
    return ArtifactSourceDigests(
        ocr_markdown_sha256=_optional_sha256(markdown_text),
        ocr_blocks_sha256=(
            None if ocr_blocks is None else canonical_json_sha256(ocr_blocks)
        ),
        source_pdf_sha256=(
            trusted_source_pdf_sha256
            if trusted_source_pdf_sha256 is not None
            else _optional_sha256(source_pdf)
        ),
    )
