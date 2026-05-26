from __future__ import annotations

from uuid import UUID

from fastapi import (
    APIRouter,
    Body,
    Depends,
    File,
    HTTPException,
    Response,
    UploadFile,
    status,
)
from fastapi.exceptions import RequestValidationError
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_session
from app.core.config import get_settings
from app.documents.repository import DocumentsRepository
from app.documents.schemas import (
    DocumentAnnotationMetadata,
    DocumentChatAnchorCreate,
    DocumentChatAnchorRead,
    DocumentRead,
    DocumentStatementCatalogItem,
    DocumentStatementDetailRead,
    ResolvedSelectionResponse,
    SelectionResolveRequest,
)
from app.documents.selection_resolution import SelectionResolutionService
from app.ingestion.ingest import DocumentIngestService, DocumentOcrEnqueueError
from app.ingestion.schemas import (
    ExtractionPipelineConfig,
    resolve_extraction_pipeline_config,
)
from app.statement_index.context import statement_context
from app.statement_index.schemas import StatementCatalogRecord, StatementIndexRecord
from app.statement_index.service import StatementIndexService

router = APIRouter()


def _serialize_document(document, project_ids: list[UUID]) -> DocumentRead:
    return DocumentRead.model_validate(document).model_copy(
        update={"project_ids": project_ids}
    )


def _annotation_metadata(document_id: UUID, artifact) -> DocumentAnnotationMetadata:
    return DocumentAnnotationMetadata(
        document_id=document_id,
        annotation_revision=artifact.annotation_revision,
        annotated_pdf_sha256=artifact.annotated_pdf_sha256,
        has_annotated_pdf=artifact.annotated_pdf is not None,
    )


def _serialize_chat_anchor(anchor) -> DocumentChatAnchorRead:
    return DocumentChatAnchorRead(
        id=anchor.id,
        document_id=anchor.document_id,
        thread_id=anchor.thread_id,
        message_id=anchor.message_id,
        selected_text=anchor.selected_text,
        pages=anchor.pages_json,
        source_offsets=anchor.source_offsets_json,
        sentence_indices=anchor.sentence_indices_json,
        created_at=anchor.created_at,
        updated_at=anchor.updated_at,
    )


def _serialize_statement_catalog_item(
    statement: StatementCatalogRecord,
    *,
    document_title: str,
) -> DocumentStatementCatalogItem:
    return DocumentStatementCatalogItem(
        document_id=statement.document_id,
        document_title=document_title,
        statement_index=statement.statement_index,
        name=statement.name,
        statement_type=statement.statement_type,
        author_label=statement.author_label,
        system_number=statement.system_number,
        aliases=statement.aliases,
    )


def _serialize_statement_detail(
    statement: StatementIndexRecord,
    *,
    document_title: str,
) -> DocumentStatementDetailRead:
    context = statement_context(statement)
    return DocumentStatementDetailRead(
        document_id=UUID(context["document_id"]),
        document_title=document_title,
        statement_index=context["statement_index"],
        name=context["name"],
        statement_type=context["statement_type"],
        author_label=context["author_label"],
        system_number=context["system_number"],
        aliases=context["aliases"],
        statement_text=statement.statement_text,
        proof_text=statement.proof_text,
        references=statement.references,
        used_by=statement.used_by,
        page_indices=statement.page_indices,
        pdf_regions=statement.pdf_regions,
        line_regions=statement.line_regions,
        markdown_start_line=statement.markdown_start_line,
        markdown_end_line=statement.markdown_end_line,
        proof_page_indices=statement.proof_page_indices,
        proof_pdf_regions=statement.proof_pdf_regions,
        proof_line_regions=statement.proof_line_regions,
        proof_markdown_start_line=statement.proof_markdown_start_line,
        proof_markdown_end_line=statement.proof_markdown_end_line,
    )


def _pdf_response(*, document, content: bytes) -> Response:
    return Response(
        content=content,
        media_type=document.content_type or "application/pdf",
        headers={
            "Content-Disposition": f'inline; filename="{document.original_filename}"',
        },
    )


def _validate_pdf_upload(upload: UploadFile, payload: bytes) -> None:
    content_type = (upload.content_type or "").lower()
    filename = (upload.filename or "").lower()
    if content_type not in {"application/pdf", "application/octet-stream"} and not (
        filename.endswith(".pdf")
    ):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Annotated PDF upload must be a PDF file.",
        )
    if not payload.startswith(b"%PDF"):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Annotated PDF upload does not look like a PDF.",
        )


@router.get(
    "/documents",
    response_model=list[DocumentRead],
    operation_id="listDocuments",
)
async def list_documents(
    session: AsyncSession = Depends(get_session),
) -> list[DocumentRead]:
    repository = DocumentsRepository(session)
    documents = await repository.list()
    serialized: list[DocumentRead] = []
    for document in documents:
        project_ids = [link.project_id for link in document.project_links]
        serialized.append(_serialize_document(document, project_ids))
    return serialized


@router.get(
    "/documents/{document_id}",
    response_model=DocumentRead,
    operation_id="getDocument",
)
async def get_document(
    document_id: UUID, session: AsyncSession = Depends(get_session)
) -> DocumentRead:
    repository = DocumentsRepository(session)
    document = await repository.get_for_read(document_id)
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Document not found."
        )
    project_ids = [link.project_id for link in document.project_links]
    return _serialize_document(document, project_ids)


@router.get(
    "/documents/{document_id}/statement-catalog",
    response_model=list[DocumentStatementCatalogItem],
    operation_id="listDocumentStatementCatalog",
)
async def list_document_statement_catalog(
    document_id: UUID,
    session: AsyncSession = Depends(get_session),
) -> list[DocumentStatementCatalogItem]:
    repository = DocumentsRepository(session)
    document = await repository.get_basic(document_id)
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Document not found."
        )

    service = StatementIndexService(session)
    statements = await service.list_catalog_by_document(document_id=document_id)
    return [
        _serialize_statement_catalog_item(
            statement,
            document_title=document.title,
        )
        for statement in statements
    ]


@router.get(
    "/documents/{document_id}/statements/{statement_index}",
    response_model=DocumentStatementDetailRead,
    response_model_exclude_unset=True,
    operation_id="getDocumentStatementDetail",
)
async def get_document_statement_detail(
    document_id: UUID,
    statement_index: int,
    session: AsyncSession = Depends(get_session),
) -> DocumentStatementDetailRead:
    repository = DocumentsRepository(session)
    document = await repository.get_basic(document_id)
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Document not found."
        )

    service = StatementIndexService(session)
    statement = await service.get_statement_detail(
        document_id=document_id,
        statement_index=statement_index,
    )
    if statement is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Statement not found."
        )
    return _serialize_statement_detail(statement, document_title=document.title)


@router.get(
    "/documents/{document_id}/pdf",
    operation_id="getDocumentPdf",
    response_class=Response,
    responses={
        status.HTTP_200_OK: {
            "description": "Document PDF bytes.",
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
    repository = DocumentsRepository(session)
    document = await repository.get_for_pdf_read(document_id)
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Document not found."
        )
    if document.artifact is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document PDF not found.",
        )
    content = document.artifact.annotated_pdf or document.artifact.source_pdf
    if content is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document PDF not found.",
        )

    return _pdf_response(document=document, content=content)


@router.get(
    "/documents/{document_id}/pdf/original",
    operation_id="getOriginalDocumentPdf",
    response_class=Response,
    responses={
        status.HTTP_200_OK: {
            "description": "Original uploaded PDF bytes.",
            "content": {
                "application/pdf": {
                    "schema": {"type": "string", "format": "binary"},
                },
            },
        },
    },
)
async def get_original_document_pdf(
    document_id: UUID,
    session: AsyncSession = Depends(get_session),
) -> Response:
    repository = DocumentsRepository(session)
    document = await repository.get_for_pdf_read(document_id)
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Document not found."
        )
    if document.artifact is None or document.artifact.source_pdf is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document PDF not found.",
        )

    return _pdf_response(document=document, content=document.artifact.source_pdf)


@router.put(
    "/documents/{document_id}/pdf/annotated",
    response_model=DocumentAnnotationMetadata,
    operation_id="saveAnnotatedDocumentPdf",
)
async def save_annotated_document_pdf(
    document_id: UUID,
    file: UploadFile = File(...),
    session: AsyncSession = Depends(get_session),
) -> DocumentAnnotationMetadata:
    repository = DocumentsRepository(session)
    document = await repository.get_for_pdf_read(document_id)
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Document not found."
        )
    if document.artifact is None or document.artifact.source_pdf is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document PDF not found.",
        )

    payload = await file.read()
    _validate_pdf_upload(file, payload)
    artifact = await repository.store_annotated_pdf(
        document_id=document_id,
        annotated_pdf=payload,
    )
    await session.commit()
    return _annotation_metadata(document_id, artifact)


@router.delete(
    "/documents/{document_id}/pdf/annotated",
    response_model=DocumentAnnotationMetadata,
    operation_id="resetAnnotatedDocumentPdf",
)
async def reset_annotated_document_pdf(
    document_id: UUID,
    session: AsyncSession = Depends(get_session),
) -> DocumentAnnotationMetadata:
    repository = DocumentsRepository(session)
    document = await repository.get_for_pdf_read(document_id)
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Document not found."
        )
    if document.artifact is None or document.artifact.source_pdf is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document PDF not found.",
        )

    artifact = await repository.clear_annotated_pdf(document_id=document_id)
    await session.commit()
    return _annotation_metadata(document_id, artifact)


@router.post(
    "/documents/{document_id}/ocr/retry",
    response_model=DocumentRead,
    operation_id="retryDocumentOcr",
)
async def retry_document_ocr(
    document_id: UUID,
    extraction_config: ExtractionPipelineConfig | None = Body(default=None),
    session: AsyncSession = Depends(get_session),
) -> DocumentRead:
    try:
        resolved_extraction_config = resolve_extraction_pipeline_config(
            extraction_config,
            settings=get_settings(),
        )
    except ValidationError as exc:
        raise RequestValidationError(exc.errors()) from exc

    try:
        document = await DocumentIngestService(session).retry_ocr(
            document_id,
            extraction_config=resolved_extraction_config,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        ) from exc
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document PDF not found.",
        ) from exc
    except DocumentOcrEnqueueError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    project_ids = await DocumentsRepository(session).list_project_ids(document.id)
    return _serialize_document(document, project_ids)


@router.post(
    "/documents/{document_id}/selection/resolve",
    response_model=ResolvedSelectionResponse,
    response_model_exclude_unset=True,
    operation_id="resolveDocumentSelection",
)
async def resolve_document_selection(
    document_id: UUID,
    body: SelectionResolveRequest,
    session: AsyncSession = Depends(get_session),
) -> ResolvedSelectionResponse:
    """Resolve an EmbedPDF selection to OCR markdown sentence text."""
    repository = DocumentsRepository(session)
    document = await repository.get_for_selection_resolution(document_id)
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )

    artifact = document.artifact
    if artifact is None or artifact.ocr_markdown is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Document OCR artifacts are not yet available.",
        )

    service = SelectionResolutionService()
    try:
        result = await service.resolve_with_alignment(
            document=document,
            pages=body.pages,
            raw_text=body.text,
            session=session,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    return ResolvedSelectionResponse(**result)


async def _validate_chat_anchor_scope(
    repository: DocumentsRepository,
    *,
    document_id: UUID,
    thread_id: UUID,
    message_id: UUID | None = None,
) -> None:
    document = await repository.get_basic(document_id)
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )
    if await repository.get_thread(thread_id) is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Chat thread not found.",
        )
    if message_id is not None and (
        await repository.get_thread_message(thread_id=thread_id, message_id=message_id)
        is None
    ):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Chat message does not belong to this thread.",
        )


@router.get(
    "/documents/{document_id}/chat-anchors",
    response_model=list[DocumentChatAnchorRead],
    operation_id="listDocumentChatAnchors",
)
async def list_document_chat_anchors(
    document_id: UUID,
    session: AsyncSession = Depends(get_session),
) -> list[DocumentChatAnchorRead]:
    repository = DocumentsRepository(session)
    document = await repository.get_basic(document_id)
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )
    anchors = await repository.list_chat_anchors(document_id=document_id)
    return [_serialize_chat_anchor(anchor) for anchor in anchors]


@router.post(
    "/documents/{document_id}/chat-anchors",
    response_model=DocumentChatAnchorRead,
    status_code=status.HTTP_201_CREATED,
    operation_id="createDocumentChatAnchor",
)
async def create_document_chat_anchor(
    document_id: UUID,
    payload: DocumentChatAnchorCreate,
    session: AsyncSession = Depends(get_session),
) -> DocumentChatAnchorRead:
    repository = DocumentsRepository(session)
    await _validate_chat_anchor_scope(
        repository,
        document_id=document_id,
        thread_id=payload.thread_id,
        message_id=payload.message_id,
    )
    anchor = await repository.create_chat_anchor(
        document_id=document_id,
        thread_id=payload.thread_id,
        message_id=payload.message_id,
        selected_text=payload.selected_text,
        pages_json=[page.model_dump(mode="json") for page in payload.pages],
        source_offsets_json=payload.source_offsets,
        sentence_indices_json=payload.sentence_indices,
    )
    await session.commit()
    return _serialize_chat_anchor(anchor)


@router.delete(
    "/documents/{document_id}/chat-anchors/{anchor_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    operation_id="deleteDocumentChatAnchor",
)
async def delete_document_chat_anchor(
    document_id: UUID,
    anchor_id: UUID,
    session: AsyncSession = Depends(get_session),
) -> None:
    repository = DocumentsRepository(session)
    document = await repository.get_basic(document_id)
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )
    anchor = await repository.get_chat_anchor(anchor_id)
    if anchor is None or anchor.document_id != document_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Chat anchor not found.",
        )
    await repository.delete_chat_anchor(document_id=document_id, anchor_id=anchor_id)
    await session.commit()
