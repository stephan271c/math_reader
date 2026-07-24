"""Validate source and annotated PDF uploads before artifacts are persisted."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from http import HTTPStatus
from typing import Self

import pymupdf
from fastapi import UploadFile

from app.documents.exceptions import InvalidPdfUploadError


@dataclass(frozen=True, slots=True)
class ValidatedPdfUpload:
    """Raw upload bytes plus PyMuPDF page count after boundary validation."""

    filename: str
    payload: bytes
    page_count: int


@dataclass(frozen=True, slots=True)
class ValidatedSourcePdf(ValidatedPdfUpload):
    """Validated original PDF bytes used for document identity and provenance."""

    title: str
    sha256: str

    @classmethod
    def from_bytes(
        cls,
        payload: bytes,
        *,
        filename: str,
        title: str,
        max_size_bytes: int,
        trusted_sha256: str | None = None,
    ) -> Self:
        normalized_title = title.strip()
        if not normalized_title:
            raise InvalidPdfUploadError(
                "Source PDF upload title is required.",
                reason="missing_pdf_upload_title",
                status_code=int(HTTPStatus.UNPROCESSABLE_ENTITY),
            )
        page_count = _validated_page_count(
            payload,
            max_size_bytes=max_size_bytes,
            purpose="Source",
        )
        sha256 = (
            hashlib.sha256(payload).hexdigest()
            if trusted_sha256 is None
            else _validated_sha256(trusted_sha256)
        )
        return cls(
            filename=_normalized_filename(filename),
            payload=payload,
            page_count=page_count,
            title=normalized_title,
            sha256=sha256,
        )


@dataclass(frozen=True, slots=True)
class ValidatedSourcePdfUpload(ValidatedSourcePdf):
    """UploadFile adapter for the shared validated source-PDF byte contract."""

    @classmethod
    async def from_upload(
        cls,
        upload: UploadFile,
        *,
        title: str,
        max_size_bytes: int,
    ) -> "ValidatedSourcePdfUpload":
        payload = await _read_bounded_upload(
            upload,
            max_size_bytes=max_size_bytes,
            purpose="Source",
        )
        return cls.from_bytes(
            payload,
            filename=_normalized_filename(upload.filename),
            title=title,
            max_size_bytes=max_size_bytes,
        )


@dataclass(frozen=True, slots=True)
class ValidatedAnnotatedPdfUpload(ValidatedPdfUpload):
    """Validated display PDF replacement that leaves source provenance unchanged."""

    @classmethod
    async def from_upload(
        cls,
        upload: UploadFile,
        *,
        max_size_bytes: int,
    ) -> "ValidatedAnnotatedPdfUpload":
        validated_upload = await _validated_upload(
            upload,
            max_size_bytes=max_size_bytes,
            purpose="Annotated",
        )
        return cls(
            filename=validated_upload.filename,
            payload=validated_upload.payload,
            page_count=validated_upload.page_count,
        )


async def _validated_upload(
    upload: UploadFile,
    *,
    max_size_bytes: int,
    purpose: str,
) -> ValidatedPdfUpload:
    payload = await _read_bounded_upload(
        upload,
        max_size_bytes=max_size_bytes,
        purpose=purpose,
    )
    filename = _normalized_filename(upload.filename)
    page_count = _validated_page_count(
        payload,
        max_size_bytes=max_size_bytes,
        purpose=purpose,
    )
    return ValidatedPdfUpload(
        filename=filename,
        payload=payload,
        page_count=page_count,
    )


async def _read_bounded_upload(
    upload: UploadFile,
    *,
    max_size_bytes: int,
    purpose: str,
) -> bytes:
    payload = await upload.read(max_size_bytes + 1)
    if len(payload) > max_size_bytes:
        raise InvalidPdfUploadError(
            f"{purpose} PDF upload exceeds the maximum allowed size.",
            reason="pdf_upload_too_large",
            status_code=int(HTTPStatus.REQUEST_ENTITY_TOO_LARGE),
        )
    return payload


def _normalized_filename(filename: str | None) -> str:
    normalized = (filename or "").strip()
    return normalized or "document.pdf"


def _validated_sha256(value: object) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or value != value.lower()
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError("Trusted source PDF digest must be lowercase SHA-256 hex.")
    return value


def _validated_page_count(
    payload: bytes,
    *,
    max_size_bytes: int,
    purpose: str,
) -> int:
    """Enforce upload invariants and return the readable PDF page count."""

    if not payload:
        raise InvalidPdfUploadError(
            f"{purpose} PDF upload is empty.",
            reason="empty_pdf_upload",
            status_code=int(HTTPStatus.UNPROCESSABLE_ENTITY),
        )
    if len(payload) > max_size_bytes:
        raise InvalidPdfUploadError(
            f"{purpose} PDF upload exceeds the maximum allowed size.",
            reason="pdf_upload_too_large",
            status_code=int(HTTPStatus.REQUEST_ENTITY_TOO_LARGE),
        )
    # The header check gives a precise client error; PyMuPDF remains the
    # authority for whether the PDF is actually readable.
    if not payload.startswith(b"%PDF"):
        raise InvalidPdfUploadError(
            f"{purpose} PDF upload does not look like a PDF.",
            reason="invalid_pdf_signature",
            status_code=int(HTTPStatus.UNPROCESSABLE_ENTITY),
        )

    try:
        document = pymupdf.open(stream=payload, filetype="pdf")
    except Exception as exc:
        raise InvalidPdfUploadError(
            f"{purpose} PDF upload is not readable.",
            reason="unreadable_pdf",
            status_code=int(HTTPStatus.UNPROCESSABLE_ENTITY),
        ) from exc

    try:
        page_count = len(document)
    finally:
        document.close()

    if page_count == 0:
        raise InvalidPdfUploadError(
            f"{purpose} PDF upload has no pages.",
            reason="empty_pdf_document",
            status_code=int(HTTPStatus.UNPROCESSABLE_ENTITY),
        )
    return page_count
