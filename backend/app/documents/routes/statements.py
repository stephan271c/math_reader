"""Statement extraction control and statement-index read routes."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Body, Depends, Request, Response, status
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_extraction_handoff_dispatcher, get_session
from app.api.extraction_config import (
    require_request_extraction_config,
    resolve_request_extraction_config,
)
from app.core.request_id import get_request_id
from app.document_pipeline.exceptions import DocumentPipelineDispatchError
from app.documents.alignment.reader import (
    AlignmentInvariantError,
    AlignmentUnavailableError,
)
from app.documents.exceptions import (
    DocumentAlignmentUnavailableError,
    DocumentStatementNotFoundError,
)
from app.documents.regions import RegionGeometryContractError
from app.documents.repositories.documents import DocumentsRepository
from app.documents.alignment.resolver import (
    MarkdownGeometrySpan,
    resolve_geometry_for_markdown_spans,
)
from app.documents.routes.helpers import require_basic_document
from app.documents.schemas import (
    DocumentStatementCitationTargetRead,
)
from app.ingestion.exceptions import DocumentStatementExtractionEnqueueError
from app.ingestion.ingest import DocumentIngestService
from app.ingestion.extraction_config_handoff import reference_from_admitted_config
from app.ingestion.extraction_config_dispatcher import ExtractionConfigHandoffDispatcher
from app.ingestion.schemas import ExtractionPipelineConfig
from app.documents.serialization.statements import (
    serialize_statement_citation_target,
)
from app.statement_index.queries import StatementIndexQueries
from app.statement_index.schemas import statement_source_span_offsets

router = APIRouter()


@router.post(
    "/documents/{document_id}/statements/resume",
    status_code=status.HTTP_202_ACCEPTED,
    response_class=Response,
    operation_id="resumeDocumentStatements",
)
async def resume_document_statements(
    document_id: UUID,
    request: Request,
    extraction_config: ExtractionPipelineConfig | None = Body(default=None),
    session: AsyncSession = Depends(get_session),
    handoff_dispatcher: ExtractionConfigHandoffDispatcher = Depends(
        get_extraction_handoff_dispatcher
    ),
) -> Response:
    """Start or resume statement extraction with explicit current settings.

    OCR-ready, failed, and explicitly retried pending documents require current
    persisted PDF-line-index metadata. Pending state is committed before broker
    publication so workers can load it from another session. If the process dies
    in that gap, the same endpoint republishes the pending resumable work.
    """
    ingest = DocumentIngestService(session)
    admission = await ingest.mark_statement_extraction_pending_for_resume(
        document_id,
    )
    if admission is None:
        resolved_extraction_config = require_request_extraction_config(
            await resolve_request_extraction_config(
                extraction_config,
                session=session,
                settings=request.app.state.settings,
            ),
            message="Statement extraction requires LLM extraction settings.",
        )
        admission = await ingest.mark_statement_extraction_pending_for_resume(
            document_id,
            extraction_config_reference=reference_from_admitted_config(
                resolved_extraction_config
            ),
        )
        if admission is None:
            raise RuntimeError("Statement extraction admission did not settle.")
    document = admission.document
    if admission.should_enqueue:
        admitted_reference = admission.extraction_config_reference
        if admitted_reference is None:
            raise RuntimeError("Statement extraction admission has no reference.")
        await session.commit()
        try:
            await handoff_dispatcher.dispatch_statement_reference(
                document_id,
                extraction_config_reference=admitted_reference,
                expected_generation_id=document.pipeline_generation_id,
                parent_request_id=get_request_id(request),
            )
        except DocumentPipelineDispatchError as exc:
            await ingest.record_statement_extraction_enqueue_failure(
                document_id,
                expected_generation_id=document.pipeline_generation_id,
            )
            await session.commit()
            raise DocumentStatementExtractionEnqueueError(document_id) from exc
    return Response(status_code=status.HTTP_202_ACCEPTED)


@router.get(
    "/documents/{document_id}/statements/{statement_index}/citation-target",
    response_model=DocumentStatementCitationTargetRead,
    response_model_exclude_unset=True,
    operation_id="getDocumentStatementCitationTarget",
)
async def get_document_statement_citation_target(
    document_id: UUID,
    statement_index: int,
    session: AsyncSession = Depends(get_session),
) -> DocumentStatementCitationTargetRead:
    """Return only the identity and preferred navigation target for a statement."""
    repository = DocumentsRepository(session)
    await require_basic_document(repository, document_id)

    queries = StatementIndexQueries(session)
    statement = await queries.get_statement(
        document_id=document_id,
        statement_index=statement_index,
    )
    if statement is None:
        raise DocumentStatementNotFoundError(
            details={
                "document_id": str(document_id),
                "statement_index": statement_index,
            }
        )
    spans = []
    for source_span in (statement.source_span, statement.proof_source_span):
        start, end = statement_source_span_offsets(source_span)
        if start is not None and end is not None:
            spans.append(MarkdownGeometrySpan(start, end))
    try:
        geometry = await resolve_geometry_for_markdown_spans(
            document_id,
            spans,
            session=session,
        )
        preferred_geometry = next(
            (item for item in geometry if item.line_regions or item.pdf_regions),
            None,
        )
        if preferred_geometry is None:
            raise AlignmentInvariantError(
                "Current alignment did not resolve statement citation geometry."
            )
        target = serialize_statement_citation_target(
            statement,
            line_regions=preferred_geometry.line_regions,
            pdf_regions=preferred_geometry.pdf_regions,
        )
        if not target.regions:
            raise AlignmentInvariantError(
                "Current alignment did not resolve drawable statement geometry."
            )
        return target
    except (
        AlignmentUnavailableError,
        AlignmentInvariantError,
        RegionGeometryContractError,
        ValidationError,
    ) as exc:
        raise DocumentAlignmentUnavailableError(
            details={"reason": "citation_geometry_unavailable"}
        ) from exc
