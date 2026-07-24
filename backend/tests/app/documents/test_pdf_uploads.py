from __future__ import annotations

import hashlib
from http import HTTPStatus
from io import BytesIO
from types import SimpleNamespace

from fastapi import UploadFile
import pymupdf
import pytest
from starlette.datastructures import Headers

from app.documents.exceptions import InvalidPdfUploadError
from app.documents import pdf_uploads
from app.documents.pdf_uploads import (
    ValidatedAnnotatedPdfUpload,
    ValidatedSourcePdf,
    ValidatedSourcePdfUpload,
)


def _one_page_pdf() -> bytes:
    document = pymupdf.open()
    try:
        document.new_page(width=360, height=400)
        return document.tobytes()
    finally:
        document.close()


def _zero_page_pdf() -> bytes:
    return (
        b"%PDF-1.4\n"
        b"1 0 obj\n"
        b"<< /Type /Catalog /Pages 2 0 R >>\n"
        b"endobj\n"
        b"2 0 obj\n"
        b"<< /Type /Pages /Kids [] /Count 0 >>\n"
        b"endobj\n"
        b"xref\n"
        b"0 3\n"
        b"0000000000 65535 f \n"
        b"0000000009 00000 n \n"
        b"0000000058 00000 n \n"
        b"trailer\n"
        b"<< /Size 3 /Root 1 0 R >>\n"
        b"startxref\n"
        b"110\n"
        b"%%EOF\n"
    )


def _upload(
    payload: bytes,
    *,
    filename: str | None = "paper.pdf",
    content_type: str = "application/pdf",
) -> UploadFile:
    return UploadFile(
        file=BytesIO(payload),
        filename=filename,
        headers=Headers({"content-type": content_type}),
    )


class _ReadSizeRecordingStream(BytesIO):
    def __init__(self, payload: bytes) -> None:
        super().__init__(payload)
        self.read_sizes: list[int] = []

    def read(self, size: int = -1) -> bytes:
        self.read_sizes.append(size)
        if size < 0:
            raise AssertionError("PDF uploads must never use an unbounded read.")
        return super().read(size)


def _instrumented_upload(payload: bytes) -> tuple[UploadFile, _ReadSizeRecordingStream]:
    stream = _ReadSizeRecordingStream(payload)
    return (
        UploadFile(
            file=stream,
            filename="paper.pdf",
            headers=Headers({"content-type": "application/pdf"}),
        ),
        stream,
    )


async def test_source_pdf_upload_accepts_valid_pdf() -> None:
    payload = _one_page_pdf()

    upload = await ValidatedSourcePdfUpload.from_upload(
        _upload(payload),
        title=" Paper Title ",
        max_size_bytes=len(payload),
    )

    assert upload.filename == "paper.pdf"
    assert upload.title == "Paper Title"
    assert upload.payload == payload
    assert upload.page_count == 1
    assert upload.sha256 == hashlib.sha256(payload).hexdigest()


def test_source_pdf_bytes_use_the_same_validation_contract() -> None:
    payload = _one_page_pdf()

    source = ValidatedSourcePdf.from_bytes(
        payload,
        filename=" exact-version.pdf ",
        title=" Metadata title ",
        max_size_bytes=len(payload),
    )

    assert source.filename == "exact-version.pdf"
    assert source.title == "Metadata title"
    assert source.payload == payload
    assert source.page_count == 1
    assert source.sha256 == hashlib.sha256(payload).hexdigest()


def test_source_pdf_bytes_reuse_a_trusted_acquisition_digest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _one_page_pdf()
    trusted_sha256 = hashlib.sha256(payload).hexdigest()

    def fail_rehash(payload: bytes) -> object:
        del payload
        raise AssertionError("trusted acquired PDF must not be hashed again")

    monkeypatch.setattr(
        pdf_uploads,
        "hashlib",
        SimpleNamespace(sha256=fail_rehash),
    )

    source = ValidatedSourcePdf.from_bytes(
        payload,
        filename="exact-version.pdf",
        title="Metadata title",
        max_size_bytes=len(payload),
        trusted_sha256=trusted_sha256,
    )

    assert source.sha256 == trusted_sha256


def test_source_pdf_bytes_reject_noncanonical_trusted_digest() -> None:
    payload = _one_page_pdf()

    with pytest.raises(ValueError, match="lowercase SHA-256"):
        ValidatedSourcePdf.from_bytes(
            payload,
            filename="exact-version.pdf",
            title="Metadata title",
            max_size_bytes=len(payload),
            trusted_sha256="A" * 64,
        )


async def test_pdf_upload_accepts_valid_pdf_regardless_of_content_type() -> None:
    payload = _one_page_pdf()

    upload = await ValidatedAnnotatedPdfUpload.from_upload(
        _upload(payload, content_type="text/plain"),
        max_size_bytes=len(payload),
    )

    assert upload.payload == payload
    assert upload.page_count == 1


async def test_pdf_upload_normalizes_blank_filename() -> None:
    payload = _one_page_pdf()

    upload = await ValidatedAnnotatedPdfUpload.from_upload(
        _upload(payload, filename="  "),
        max_size_bytes=len(payload),
    )

    assert upload.filename == "document.pdf"


@pytest.mark.parametrize(
    ("payload", "max_size_bytes", "reason", "status_code"),
    [
        (b"", 100, "empty_pdf_upload", int(HTTPStatus.UNPROCESSABLE_ENTITY)),
        (
            b"not a pdf",
            100,
            "invalid_pdf_signature",
            int(HTTPStatus.UNPROCESSABLE_ENTITY),
        ),
        (
            b"%PDF-1.4 not readable",
            100,
            "unreadable_pdf",
            int(HTTPStatus.UNPROCESSABLE_ENTITY),
        ),
        (
            _zero_page_pdf(),
            1_000,
            "empty_pdf_document",
            int(HTTPStatus.UNPROCESSABLE_ENTITY),
        ),
    ],
)
async def test_pdf_upload_rejects_invalid_payloads(
    payload: bytes,
    max_size_bytes: int,
    reason: str,
    status_code: int,
) -> None:
    with pytest.raises(InvalidPdfUploadError) as exc_info:
        await ValidatedAnnotatedPdfUpload.from_upload(
            _upload(payload),
            max_size_bytes=max_size_bytes,
        )

    assert exc_info.value.details == {"reason": reason}
    assert exc_info.value.status_code == status_code


async def test_pdf_upload_rejects_oversized_payload() -> None:
    payload = _one_page_pdf()

    with pytest.raises(InvalidPdfUploadError) as exc_info:
        await ValidatedSourcePdfUpload.from_upload(
            _upload(payload),
            title="Paper",
            max_size_bytes=len(payload) - 1,
        )

    assert exc_info.value.details == {"reason": "pdf_upload_too_large"}
    assert exc_info.value.status_code == int(HTTPStatus.REQUEST_ENTITY_TOO_LARGE)


@pytest.mark.parametrize("upload_kind", ["source", "annotated"])
async def test_pdf_upload_reads_exact_limit_with_one_bounded_request(
    upload_kind: str,
) -> None:
    payload = _one_page_pdf()
    upload, stream = _instrumented_upload(payload)

    if upload_kind == "source":
        validated = await ValidatedSourcePdfUpload.from_upload(
            upload,
            title="Paper",
            max_size_bytes=len(payload),
        )
    else:
        validated = await ValidatedAnnotatedPdfUpload.from_upload(
            upload,
            max_size_bytes=len(payload),
        )

    assert validated.payload == payload
    assert stream.read_sizes == [len(payload) + 1]


@pytest.mark.parametrize("upload_kind", ["source", "annotated"])
async def test_pdf_upload_rejects_limit_plus_one_after_one_bounded_request(
    upload_kind: str,
) -> None:
    valid_pdf = _one_page_pdf()
    upload, stream = _instrumented_upload(valid_pdf + b"x")

    with pytest.raises(InvalidPdfUploadError) as exc_info:
        if upload_kind == "source":
            await ValidatedSourcePdfUpload.from_upload(
                upload,
                title="Paper",
                max_size_bytes=len(valid_pdf),
            )
        else:
            await ValidatedAnnotatedPdfUpload.from_upload(
                upload,
                max_size_bytes=len(valid_pdf),
            )

    assert exc_info.value.details == {"reason": "pdf_upload_too_large"}
    assert exc_info.value.status_code == int(HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
    assert stream.read_sizes == [len(valid_pdf) + 1]
