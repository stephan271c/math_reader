from __future__ import annotations

from app.arxiv.repository import ArxivDocumentSourceRepository
from app.documents.models import Document
from app.ingestion.tex_source import stage_document_tex_source_checkpoint
from doc_processing.arxiv import (
    ArxivIdentifier,
    ArxivSourceFetch,
    ArxivSourceMagicType,
    ResolvedArxivMetadata,
)
from doc_processing.reconciliation.contracts import RECONCILIATION_POLICY_VERSION
from doc_processing.reconciliation.observability import (
    ReconciliationObservabilitySummary,
)
from doc_processing.references.tex_overlay import TexReferenceProjectionTotals
from doc_processing.tex_source import TexCompilationArtifacts, TexExtractionResult


def _reconciliation_summary(
    *, projection: bool = True
) -> ReconciliationObservabilitySummary:
    return ReconciliationObservabilitySummary(
        policy_version=RECONCILIATION_POLICY_VERSION,
        reference_projection_totals=(
            TexReferenceProjectionTotals(0, 0, 0, 0, 0, 0, 0, 0) if projection else None
        ),
        reference_projection_outcome=(
            "full_tex_projection" if projection else "no_tex"
        ),
    )


def _tex_result() -> TexExtractionResult:
    return TexExtractionResult(
        schema_version=1,
        status="available",
        selected_root="paper.tex",
        reachable_files=("paper.tex",),
        alternative_roots=(),
        source_tree_hash="source-tree-hash",
        statements=(),
        proof_candidates=(),
        reference_mentions=(),
        reference_targets=(),
        compilation=TexCompilationArtifacts(
            label_to_display_number={"fixture": "1"},
            traced_root="paper.tex",
            traced_inputs=("paper.tex",),
        ),
    )


async def _seed_arxiv_source(
    session_factory,
    document_id,
    *,
    payload: bytes = b"source",
    source: ArxivSourceFetch | None = None,
    stage_checkpoint: bool = True,
) -> None:
    requested = ArxivIdentifier("2012.40012", None)
    metadata = ResolvedArxivMetadata(
        identifier=ArxivIdentifier("2012.40012", 1),
        title="Fixture",
        license_uri=None,
    )
    canonical_source = source or ArxivSourceFetch.downloaded(
        payload,
        magic_type=ArxivSourceMagicType.tex,
    )
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        await ArxivDocumentSourceRepository(session).create(
            document_id=document_id,
            requested_identifier=requested,
            metadata=metadata,
        )
        if stage_checkpoint:
            await stage_document_tex_source_checkpoint(
                session,
                document_id=document_id,
                expected_generation_id=document.pipeline_generation_id,
                source=canonical_source,
            )
        await session.commit()


__all__ = (
    "_reconciliation_summary",
    "_seed_arxiv_source",
    "_tex_result",
)
