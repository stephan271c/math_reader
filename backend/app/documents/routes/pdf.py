"""Immutable source-PDF serving and structured annotation persistence routes."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Header, Request, Response, status
from fastapi.routing import APIRoute
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_session
from app.core.error_responses import error_response_metadata
from app.documents.exceptions import (
    DocumentAnnotationRevisionConflictError,
    DocumentAnnotationPayloadTooLargeError,
    DocumentNotFoundError,
    DocumentPdfNotFoundError,
    DocumentSelectionInvariantError,
)
from app.documents.repositories.artifacts import (
    DocumentAnnotationStateRow,
    DocumentArtifactRepository,
)
from app.documents.repositories.documents import DocumentsRepository
from app.documents.routes.helpers import require_source_pdf
from app.documents.schemas import (
    DocumentAnnotationSnapshot,
    DocumentAnnotationsRead,
    DOCUMENT_ANNOTATION_MAX_REQUEST_BYTES,
    SaveDocumentAnnotationsRequest,
)


async def _cache_bounded_annotation_body(request: Request) -> None:
    """Read at most one bounded annotation request before FastAPI validation."""

    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            declared_size = int(content_length)
        except ValueError:
            declared_size = 0
        if declared_size > DOCUMENT_ANNOTATION_MAX_REQUEST_BYTES:
            raise DocumentAnnotationPayloadTooLargeError()

    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > DOCUMENT_ANNOTATION_MAX_REQUEST_BYTES:
            raise DocumentAnnotationPayloadTooLargeError()
        body.extend(chunk)
    request._body = bytes(body)  # noqa: SLF001 - Starlette's documented body cache


class _BoundedAnnotationBodyRoute(APIRoute):
    """Cap annotation PUT bodies before JSON decoding and Pydantic validation."""

    def get_route_handler(self) -> Callable[[Request], Awaitable[Response]]:
        original_handler = super().get_route_handler()

        async def bounded_handler(request: Request) -> Response:
            if request.method == "PUT" and request.url.path.endswith("/annotations"):
                await _cache_bounded_annotation_body(request)
            return await original_handler(request)

        return bounded_handler


router = APIRouter(route_class=_BoundedAnnotationBodyRoute)


def _annotation_etag(revision: int) -> str:
    return f'"{revision}"'


def _etag_matches(if_none_match: str | None, etag: str) -> bool:
    if if_none_match is None:
        return False
    for raw_candidate in if_none_match.split(","):
        candidate = raw_candidate.strip()
        if candidate.startswith("W/"):
            candidate = candidate[2:].strip()
        if candidate in {"*", etag}:
            return True
    return False


def _require_annotation_state(
    state: DocumentAnnotationStateRow | None,
) -> tuple[DocumentAnnotationSnapshot, int]:
    if state is None:
        raise DocumentNotFoundError()
    if not state.has_source_pdf:
        raise DocumentPdfNotFoundError()
    if state.annotations_json is None or state.annotation_revision is None:
        raise DocumentSelectionInvariantError(
            f"Document annotation state is missing for document_id={state.document_id}."
        )
    try:
        snapshot = DocumentAnnotationSnapshot.model_validate(state.annotations_json)
    except ValueError as exc:
        raise DocumentSelectionInvariantError(
            f"Malformed persisted annotation state for document_id={state.document_id}."
        ) from exc
    return snapshot, state.annotation_revision


@router.get(
    "/documents/{document_id}/pdf",
    operation_id="getDocumentPdf",
    response_class=Response,
    responses={
        status.HTTP_200_OK: {
            "description": "Immutable source PDF bytes.",
            "content": {
                "application/pdf": {
                    "schema": {"type": "string", "format": "binary"},
                },
            },
        },
    },
)
async def get_document_pdf(
    document_id: UUID,
    session: AsyncSession = Depends(get_session),
) -> Response:
    """Serve the immutable source PDF without loading unrelated artifacts."""

    pdf = await require_source_pdf(DocumentsRepository(session), document_id)
    return pdf.to_response()


@router.get(
    "/documents/{document_id}/annotations",
    response_model=DocumentAnnotationsRead,
    response_model_exclude_none=True,
    response_model_exclude_defaults=True,
    operation_id="getDocumentAnnotations",
    responses={
        status.HTTP_200_OK: {
            "description": "Current structured annotation snapshot.",
            "headers": {"ETag": {"schema": {"type": "string"}}},
        },
        status.HTTP_304_NOT_MODIFIED: {
            "description": "Not modified.",
            "headers": {"ETag": {"schema": {"type": "string"}}},
        },
    },
)
async def get_document_annotations(
    document_id: UUID,
    response: Response,
    if_none_match: Annotated[str | None, Header(alias="If-None-Match")] = None,
    session: AsyncSession = Depends(get_session),
) -> DocumentAnnotationsRead | Response:
    """Read the bounded annotation overlay, conditionally by revision ETag."""

    state = await DocumentArtifactRepository(session).get_annotation_state(document_id)
    snapshot, revision = _require_annotation_state(state)
    etag = _annotation_etag(revision)
    if _etag_matches(if_none_match, etag):
        return Response(
            status_code=status.HTTP_304_NOT_MODIFIED, headers={"ETag": etag}
        )
    response.headers["ETag"] = etag
    return DocumentAnnotationsRead(revision=revision, snapshot=snapshot)


@router.put(
    "/documents/{document_id}/annotations",
    status_code=status.HTTP_204_NO_CONTENT,
    operation_id="saveDocumentAnnotations",
    responses={
        **error_response_metadata(status.HTTP_413_CONTENT_TOO_LARGE),
        status.HTTP_204_NO_CONTENT: {
            "description": "Annotation snapshot saved.",
            "headers": {"ETag": {"schema": {"type": "string"}}},
        },
    },
)
async def save_document_annotations(
    document_id: UUID,
    payload: SaveDocumentAnnotationsRequest,
    session: AsyncSession = Depends(get_session),
) -> Response:
    """Atomically replace annotations when the expected revision is current."""

    repository = DocumentArtifactRepository(session)
    state = await repository.get_annotation_state(document_id)
    _, current_revision = _require_annotation_state(state)
    if current_revision != payload.expected_revision:
        raise DocumentAnnotationRevisionConflictError(
            details={
                "document_id": str(document_id),
                "expected_revision": payload.expected_revision,
                "current_revision": current_revision,
            }
        )

    saved = await repository.replace_annotations_if_revision_matches(
        document_id=document_id,
        expected_revision=payload.expected_revision,
        annotations_json=payload.snapshot.model_dump(
            mode="json",
            exclude_none=True,
            exclude_defaults=True,
        ),
    )
    if not saved:
        latest_state = await repository.get_annotation_state(document_id)
        _, latest_revision = _require_annotation_state(latest_state)
        raise DocumentAnnotationRevisionConflictError(
            details={
                "document_id": str(document_id),
                "expected_revision": payload.expected_revision,
                "current_revision": latest_revision,
            }
        )

    await session.commit()
    new_revision = payload.expected_revision + 1
    return Response(
        status_code=status.HTTP_204_NO_CONTENT,
        headers={"ETag": _annotation_etag(new_revision)},
    )
