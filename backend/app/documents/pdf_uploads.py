from __future__ import annotations

from dataclasses import dataclass
from http import HTTPStatus

import pymupdf
from fastapi import UploadFile

from app.documents.exceptions import InvalidPdfUploadError


@dataclass(frozen=True, slots=True)
class ValidatedPdfUpload:
    filename: str
    payload: bytes
    page_count: int


@dataclass(frozen=True, slots=True)
class ValidatedSourcePdfUpload(ValidatedPdfUpload):
    title: str

    @classmethod
    async def from_upload(
        cls,
        upload: UploadFile,
        *,
        title: str,
        max_size_bytes: int,
    ) -> "ValidatedSourcePdfUpload":
        normalized_title = title.strip()
        if not normalized_title:
            raise InvalidPdfUploadError(
                "Source PDF upload title is required.",
                reason="missing_pdf_upload_title",
                status_code=int(HTTPStatus.UNPROCESSABLE_ENTITY),
            )
        validated_upload = await _validated_upload(
            upload,
            max_size_bytes=max_size_bytes,
            purpose="Source",
        )
        return cls(
            filename=validated_upload.filename,
            payload=validated_upload.payload,
            page_count=validated_upload.page_count,
            title=normalized_title,
        )


@dataclass(frozen=True, slots=True)
class ValidatedAnnotatedPdfUpload(ValidatedPdfUpload):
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
    payload = await upload.read()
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


def _normalized_filename(filename: str | None) -> str:
    normalized = (filename or "").strip()
    return normalized or "document.pdf"


def _validated_page_count(
    payload: bytes,
    *,
    max_size_bytes: int,
    purpose: str,
) -> int:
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
