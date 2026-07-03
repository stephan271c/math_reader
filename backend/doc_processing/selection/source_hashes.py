"""Source digest contracts for alignment cache invalidation.

Alignment source hashes identify the exact OCR markdown, OCR block payload, and
source PDF bytes used to build persisted page shards.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import json
from typing import Any, TypedDict

from doc_processing.layout.bbox_index import OcrBlocksPayload, iter_ocr_page_blocks

_SHA256_HEX_LENGTH = 64


class AlignmentSourceHashesJson(TypedDict):
    ocr_markdown_sha256: str
    ocr_blocks_sha256: str
    source_pdf_sha256: str


@dataclass(frozen=True, slots=True)
class AlignmentSourceHashes:
    """Required SHA-256 inputs for a fully buildable alignment snapshot."""

    ocr_markdown_sha256: str
    ocr_blocks_sha256: str
    source_pdf_sha256: str

    def __post_init__(self) -> None:
        _require_sha256_hex(
            self.ocr_markdown_sha256,
            "AlignmentSourceHashes.ocr_markdown_sha256",
        )
        _require_sha256_hex(
            self.ocr_blocks_sha256,
            "AlignmentSourceHashes.ocr_blocks_sha256",
        )
        _require_sha256_hex(
            self.source_pdf_sha256,
            "AlignmentSourceHashes.source_pdf_sha256",
        )

    def as_alignment_json(self) -> AlignmentSourceHashesJson:
        return {
            "ocr_markdown_sha256": self.ocr_markdown_sha256,
            "ocr_blocks_sha256": self.ocr_blocks_sha256,
            "source_pdf_sha256": self.source_pdf_sha256,
        }

    def as_artifact_update(self) -> dict[str, str]:
        return {
            "ocr_markdown_sha256": self.ocr_markdown_sha256,
            "ocr_blocks_sha256": self.ocr_blocks_sha256,
            "source_pdf_sha256": self.source_pdf_sha256,
        }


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


@dataclass(frozen=True, slots=True, init=False)
class AlignmentSourceSnapshot:
    """Owned source material and digests for building alignment shards.

    The OCR blocks payload is defensively copied so later caller mutations
    cannot change the source material after hashes have been computed.
    """

    markdown_text: str
    _ocr_blocks: OcrBlocksPayload = field(repr=False)
    source_pdf: bytes
    source_hashes: AlignmentSourceHashes = field(init=False)

    def __init__(
        self,
        *,
        markdown_text: str,
        ocr_blocks: OcrBlocksPayload,
        source_pdf: bytes,
    ) -> None:
        _require_alignment_ready_source_material(
            markdown_text=markdown_text,
            ocr_blocks=ocr_blocks,
            source_pdf=source_pdf,
            markdown_context=(
                "AlignmentSourceSnapshot requires non-empty OCR markdown."
            ),
            ocr_blocks_context=(
                "AlignmentSourceSnapshot requires OCR blocks page payload."
            ),
            retained_ocr_context=(
                "AlignmentSourceSnapshot requires at least one retained OCR text block."
            ),
            source_pdf_context="AlignmentSourceSnapshot.source_pdf",
        )
        owned_ocr_blocks = deepcopy(ocr_blocks)
        object.__setattr__(self, "markdown_text", markdown_text)
        object.__setattr__(self, "_ocr_blocks", owned_ocr_blocks)
        object.__setattr__(self, "source_pdf", source_pdf)
        object.__setattr__(
            self,
            "source_hashes",
            _build_alignment_source_hashes_from_ready_material(
                markdown_text=self.markdown_text,
                ocr_blocks=owned_ocr_blocks,
                source_pdf=self.source_pdf,
            ),
        )

    @property
    def ocr_blocks(self) -> OcrBlocksPayload:
        return deepcopy(self._ocr_blocks)


def _sha256(data: bytes | str) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def compute_ocr_markdown_sha256(markdown_text: str) -> str:
    if not isinstance(markdown_text, str) or not markdown_text.strip():
        raise ValueError("OCR markdown hash requires non-empty OCR markdown.")
    return _sha256(markdown_text)


def _optional_sha256(data: bytes | str | None) -> str | None:
    return None if data is None else _sha256(data)


def _canonical_json_sha256(payload: Any) -> str:
    return _sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")))


def _require_source_pdf(source_pdf: object, context: str) -> None:
    if not isinstance(source_pdf, bytes):
        raise TypeError(f"{context} must be non-empty bytes.")
    if not source_pdf:
        raise ValueError(f"{context} must be non-empty bytes.")


def _require_alignment_ocr_blocks_payload(payload: object, context: str) -> None:
    if not isinstance(payload, list):
        raise ValueError(context)
    if not payload:
        raise ValueError(context)


def _require_retained_ocr_text_blocks(payload: OcrBlocksPayload, context: str) -> None:
    try:
        if any(True for _page_block in iter_ocr_page_blocks(payload)):
            return
    except (KeyError, TypeError, AttributeError):
        pass
    raise ValueError(context)


def _require_alignment_ready_source_material(
    *,
    markdown_text: object,
    ocr_blocks: OcrBlocksPayload,
    source_pdf: object,
    markdown_context: str,
    ocr_blocks_context: str,
    retained_ocr_context: str,
    source_pdf_context: str,
) -> None:
    if not isinstance(markdown_text, str) or not markdown_text.strip():
        raise ValueError(markdown_context)
    _require_alignment_ocr_blocks_payload(ocr_blocks, ocr_blocks_context)
    _require_retained_ocr_text_blocks(ocr_blocks, retained_ocr_context)
    _require_source_pdf(source_pdf, source_pdf_context)


def _require_sha256_hex(value: object, context: str) -> None:
    if not isinstance(value, str):
        raise ValueError(f"{context} must be a SHA-256 hex digest.")
    if len(value) != _SHA256_HEX_LENGTH:
        raise ValueError(f"{context} must be a SHA-256 hex digest.")
    try:
        int(value, 16)
    except ValueError as exc:
        raise ValueError(f"{context} must be a SHA-256 hex digest.") from exc


def build_alignment_source_hashes(
    *,
    markdown_text: str,
    ocr_blocks: OcrBlocksPayload,
    source_pdf: bytes,
) -> AlignmentSourceHashes:
    _require_alignment_ready_source_material(
        markdown_text=markdown_text,
        ocr_blocks=ocr_blocks,
        source_pdf=source_pdf,
        markdown_context="Alignment source hashes require non-empty OCR markdown.",
        ocr_blocks_context="Alignment source hashes require OCR blocks page payload.",
        retained_ocr_context=(
            "Alignment source hashes require at least one retained OCR text block."
        ),
        source_pdf_context="Alignment source hashes source_pdf",
    )
    return _build_alignment_source_hashes_from_ready_material(
        markdown_text=markdown_text,
        ocr_blocks=ocr_blocks,
        source_pdf=source_pdf,
    )


def _build_alignment_source_hashes_from_ready_material(
    *,
    markdown_text: str,
    ocr_blocks: OcrBlocksPayload,
    source_pdf: bytes,
) -> AlignmentSourceHashes:
    return AlignmentSourceHashes(
        ocr_markdown_sha256=compute_ocr_markdown_sha256(markdown_text),
        ocr_blocks_sha256=_canonical_json_sha256(ocr_blocks),
        source_pdf_sha256=_sha256(source_pdf),
    )


def build_artifact_source_digest_update(
    *,
    markdown_text: str | None,
    ocr_blocks: OcrBlocksPayload | None,
    source_pdf: bytes | None,
) -> ArtifactSourceDigests:
    if markdown_text is not None and not isinstance(markdown_text, str):
        raise TypeError("Artifact source digest markdown_text must be str or None.")
    if ocr_blocks is not None and not isinstance(ocr_blocks, list):
        raise TypeError("Artifact source digest ocr_blocks must be a list or None.")
    if source_pdf is not None and not isinstance(source_pdf, bytes):
        raise TypeError("Artifact source digest source_pdf must be bytes or None.")
    return ArtifactSourceDigests(
        ocr_markdown_sha256=_optional_sha256(markdown_text),
        ocr_blocks_sha256=(
            None if ocr_blocks is None else _canonical_json_sha256(ocr_blocks)
        ),
        source_pdf_sha256=_optional_sha256(source_pdf),
    )
