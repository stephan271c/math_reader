"""Immutable PDF serving and structured annotation route tests."""

from __future__ import annotations

import base64
import json

import pytest

from app.documents.exceptions import DocumentSelectionInvariantError
from app.documents.models import DocumentArtifact
from app.documents.schemas import (
    DOCUMENT_ANNOTATION_MAX_APPEARANCE_BYTES,
    DOCUMENT_ANNOTATION_MAX_REQUEST_BYTES,
    DOCUMENT_ANNOTATION_MAX_SNAPSHOT_BYTES,
    DOCUMENT_ANNOTATION_MAX_TEXT_LENGTH,
)


def _snapshot(annotation_id: str = "annotation-1") -> dict[str, object]:
    return {
        "version": 1,
        "annotations": [
            {
                "annotation": {
                    "id": annotation_id,
                    "pageIndex": 0,
                    "type": 9,
                    "rect": {
                        "origin": {"x": 1.0, "y": 2.0},
                        "size": {"width": 3.0, "height": 4.0},
                    },
                    "contents": "durable highlight",
                    "opacity": 0.5,
                },
            }
        ],
        "deleted_annotation_ids": [],
    }


async def test_get_document_pdf_returns_source_bytes(
    client,
    app_factory,
    pdf_bytes: bytes,
) -> None:
    document_id = await app_factory.create_ocr_pending_document(source_pdf=pdf_bytes)

    response = await client.get(f"/api/v1/documents/{document_id}/pdf")

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"
    assert "inline; filename=" in response.headers["content-disposition"]
    assert response.content == pdf_bytes


async def test_annotations_read_starts_empty_and_honors_etag(
    client,
    app_factory,
    pdf_bytes: bytes,
) -> None:
    document_id = await app_factory.create_ocr_pending_document(source_pdf=pdf_bytes)
    url = f"/api/v1/documents/{document_id}/annotations"

    response = await client.get(url)

    assert response.status_code == 200
    assert response.headers["etag"] == '"0"'
    assert response.json() == {
        "revision": 0,
        "snapshot": {
            "version": 1,
            "annotations": [],
            "deleted_annotation_ids": [],
        },
    }

    not_modified = await client.get(url, headers={"If-None-Match": 'W/"0"'})
    assert not_modified.status_code == 304
    assert not_modified.headers["etag"] == '"0"'
    assert not not_modified.content


async def test_annotations_etag_is_exposed_to_cross_origin_browser_clients(
    client,
    app_factory,
    pdf_bytes: bytes,
) -> None:
    document_id = await app_factory.create_ocr_pending_document(source_pdf=pdf_bytes)
    url = f"/api/v1/documents/{document_id}/annotations"
    origin = "http://localhost:3000"

    preflight = await client.options(
        url,
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "PUT",
            "Access-Control-Request-Headers": "content-type,if-none-match",
        },
    )
    assert preflight.status_code == 200
    assert preflight.headers["access-control-allow-origin"] == origin
    assert "PUT" in preflight.headers["access-control-allow-methods"]
    allowed_headers = {
        header.strip().lower()
        for header in preflight.headers["access-control-allow-headers"].split(",")
    }
    assert {"content-type", "if-none-match"}.issubset(allowed_headers)

    read = await client.get(url, headers={"Origin": origin})
    assert read.status_code == 200
    assert read.headers["etag"] == '"0"'
    exposed_read_headers = {
        header.strip().lower()
        for header in read.headers["access-control-expose-headers"].split(",")
    }
    assert "etag" in exposed_read_headers

    saved = await client.put(
        url,
        headers={"Origin": origin},
        json={
            "expected_revision": 0,
            "snapshot": {
                "version": 1,
                "annotations": [],
                "deleted_annotation_ids": [],
            },
        },
    )
    assert saved.status_code == 204
    assert saved.headers["etag"] == '"1"'
    exposed_save_headers = {
        header.strip().lower()
        for header in saved.headers["access-control-expose-headers"].split(",")
    }
    assert "etag" in exposed_save_headers


async def test_annotations_save_is_revision_fenced_and_survives_reopen(
    client,
    session_factory,
    app_factory,
    pdf_bytes: bytes,
) -> None:
    document_id = await app_factory.create_ocr_pending_document(source_pdf=pdf_bytes)
    url = f"/api/v1/documents/{document_id}/annotations"
    snapshot = _snapshot()

    saved = await client.put(
        url,
        json={"expected_revision": 0, "snapshot": snapshot},
    )

    assert saved.status_code == 204
    assert saved.headers["etag"] == '"1"'
    reopened = await client.get(url)
    assert reopened.status_code == 200
    assert reopened.json() == {"revision": 1, "snapshot": snapshot}

    stale = await client.put(
        url,
        json={"expected_revision": 0, "snapshot": _snapshot("stale")},
    )
    assert stale.status_code == 409
    assert stale.json()["error"] == {
        "code": "document_annotation_revision_conflict",
        "message": "Document annotations changed since they were loaded.",
        "details": {
            "document_id": str(document_id),
            "expected_revision": 0,
            "current_revision": 1,
        },
        "request_id": stale.json()["error"]["request_id"],
    }

    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, document_id)
        assert artifact is not None
        assert artifact.annotation_revision == 1
        assert artifact.annotations_json == snapshot


@pytest.mark.parametrize(
    ("mime_type", "appearance"),
    [
        ("image/png", b"\x89PNG\r\n\x1a\nappearance"),
        ("image/jpeg", b"\xff\xd8\xffappearance"),
        ("application/pdf", b"%PDF-1.7 appearance"),
    ],
)
async def test_stamp_appearance_formats_round_trip_exactly(
    client,
    app_factory,
    pdf_bytes: bytes,
    mime_type: str,
    appearance: bytes,
) -> None:
    document_id = await app_factory.create_ocr_pending_document(source_pdf=pdf_bytes)
    snapshot = {
        "version": 1,
        "annotations": [
            {
                "annotation": {
                    "id": f"stamp-{mime_type}",
                    "pageIndex": 0,
                    "type": 13,
                    "rect": {
                        "origin": {"x": 1.0, "y": 2.0},
                        "size": {"width": 3.0, "height": 4.0},
                    },
                },
                "appearance": {
                    "mime_type": mime_type,
                    "data_base64": base64.b64encode(appearance).decode("ascii"),
                },
            }
        ],
        "deleted_annotation_ids": [],
    }
    url = f"/api/v1/documents/{document_id}/annotations"

    saved = await client.put(
        url,
        json={"expected_revision": 0, "snapshot": snapshot},
    )

    assert saved.status_code == 204
    reopened = await client.get(url)
    assert reopened.status_code == 200
    assert reopened.json()["snapshot"] == snapshot


@pytest.mark.parametrize(
    "appearance",
    [
        {"mime_type": "application/pdf", "data_base64": "not base64!"},
        {
            "mime_type": "image/png",
            "data_base64": base64.b64encode(b"%PDF-1.7 mismatch").decode("ascii"),
        },
        {"mime_type": "image/gif", "data_base64": "R0lGODlh"},
    ],
)
async def test_stamp_rejects_malformed_binary_context(
    client,
    app_factory,
    pdf_bytes: bytes,
    appearance: dict[str, str],
) -> None:
    document_id = await app_factory.create_ocr_pending_document(source_pdf=pdf_bytes)
    snapshot = {
        "version": 1,
        "annotations": [
            {
                "annotation": {
                    "id": "stamp",
                    "pageIndex": 0,
                    "type": 13,
                    "rect": {
                        "origin": {"x": 1.0, "y": 2.0},
                        "size": {"width": 3.0, "height": 4.0},
                    },
                },
                "appearance": appearance,
            }
        ],
        "deleted_annotation_ids": [],
    }

    response = await client.put(
        f"/api/v1/documents/{document_id}/annotations",
        json={"expected_revision": 0, "snapshot": snapshot},
    )

    assert response.status_code == 422


async def test_stamp_rejects_oversized_decoded_appearance(
    client,
    app_factory,
    pdf_bytes: bytes,
) -> None:
    document_id = await app_factory.create_ocr_pending_document(source_pdf=pdf_bytes)
    appearance = b"%PDF-" + b"x" * DOCUMENT_ANNOTATION_MAX_APPEARANCE_BYTES
    snapshot = {
        "version": 1,
        "annotations": [
            {
                "annotation": {
                    "id": "oversized-stamp",
                    "pageIndex": 0,
                    "type": 13,
                    "rect": {
                        "origin": {"x": 1.0, "y": 2.0},
                        "size": {"width": 3.0, "height": 4.0},
                    },
                },
                "appearance": {
                    "mime_type": "application/pdf",
                    "data_base64": base64.b64encode(appearance).decode("ascii"),
                },
            }
        ],
        "deleted_annotation_ids": [],
    }

    response = await client.put(
        f"/api/v1/documents/{document_id}/annotations",
        json={"expected_revision": 0, "snapshot": snapshot},
    )

    assert response.status_code == 422


async def test_annotations_save_rejects_oversized_invalid_json_before_parsing(
    client,
    app_factory,
    pdf_bytes: bytes,
) -> None:
    document_id = await app_factory.create_ocr_pending_document(source_pdf=pdf_bytes)
    payload = b"{" + b"x" * DOCUMENT_ANNOTATION_MAX_REQUEST_BYTES

    response = await client.put(
        f"/api/v1/documents/{document_id}/annotations",
        content=payload,
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 413
    assert response.json()["error"]["code"] == "document_annotation_payload_too_large"


async def test_annotations_save_rejects_oversized_chunked_body(
    client,
    app_factory,
    pdf_bytes: bytes,
) -> None:
    document_id = await app_factory.create_ocr_pending_document(source_pdf=pdf_bytes)

    async def chunks():
        chunk = b" " * (DOCUMENT_ANNOTATION_MAX_REQUEST_BYTES // 2)
        yield chunk
        yield chunk
        yield b" {}"

    response = await client.put(
        f"/api/v1/documents/{document_id}/annotations",
        content=chunks(),
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 413
    assert response.json()["error"]["code"] == "document_annotation_payload_too_large"


async def test_annotations_save_accepts_exact_snapshot_size_with_envelope(
    client,
    app_factory,
    pdf_bytes: bytes,
) -> None:
    document_id = await app_factory.create_ocr_pending_document(source_pdf=pdf_bytes)
    annotations: list[dict[str, object]] = []
    snapshot: dict[str, object] = {
        "version": 1,
        "annotations": annotations,
        "deleted_annotation_ids": [],
    }
    while True:
        annotations.append(
            {
                **_snapshot(f"annotation-{len(annotations)}")["annotations"][0],
                "annotation": {
                    **_snapshot(f"annotation-{len(annotations)}")["annotations"][0][
                        "annotation"
                    ],
                    "contents": "x" * DOCUMENT_ANNOTATION_MAX_TEXT_LENGTH,
                },
            }
        )
        serialized = json.dumps(
            snapshot,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode()
        if len(serialized) >= DOCUMENT_ANNOTATION_MAX_SNAPSHOT_BYTES:
            overflow = len(serialized) - DOCUMENT_ANNOTATION_MAX_SNAPSHOT_BYTES
            last = annotations[-1]
            annotation = last["annotation"]
            assert isinstance(annotation, dict)
            contents = annotation["contents"]
            assert isinstance(contents, str)
            annotation["contents"] = contents[:-overflow]
            break

    serialized_snapshot = json.dumps(
        snapshot,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode()
    assert len(serialized_snapshot) == DOCUMENT_ANNOTATION_MAX_SNAPSHOT_BYTES
    request_body = b'{"expected_revision":0,"snapshot":' + serialized_snapshot + b"}"
    assert len(request_body) <= DOCUMENT_ANNOTATION_MAX_REQUEST_BYTES

    response = await client.put(
        f"/api/v1/documents/{document_id}/annotations",
        content=request_body,
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 204


@pytest.mark.parametrize(
    "path,method",
    [
        ("pdf/original", "get"),
        ("pdf/annotated", "put"),
        ("pdf/annotated", "delete"),
    ],
)
async def test_removed_pdf_routes_are_not_found(
    client,
    app_factory,
    pdf_bytes: bytes,
    path: str,
    method: str,
) -> None:
    document_id = await app_factory.create_ocr_pending_document(source_pdf=pdf_bytes)
    response = await client.request(method, f"/api/v1/documents/{document_id}/{path}")
    assert response.status_code == 404


async def test_get_document_pdf_returns_404_when_artifact_is_missing(
    client,
    app_factory,
) -> None:
    document_id = await app_factory.create_document(
        title="Broken Document",
        original_filename="broken.pdf",
    )

    response = await client.get(f"/api/v1/documents/{document_id}/pdf")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "document_pdf_not_found"


async def test_get_document_pdf_rejects_malformed_persisted_source_pdf(
    client,
    app_factory,
) -> None:
    document_id = await app_factory.create_ocr_pending_document(source_pdf=b"bad")

    with pytest.raises(DocumentSelectionInvariantError, match="source_pdf"):
        await client.get(f"/api/v1/documents/{document_id}/pdf")
