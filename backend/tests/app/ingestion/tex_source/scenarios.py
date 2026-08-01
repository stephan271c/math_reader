from __future__ import annotations

from app.arxiv.repository import ArxivDocumentSourceRepository
from doc_processing.arxiv import (
    ArxivReference,
    ArxivSourceFetch,
    ArxivSourceMagicType,
    ResolvedArxivMetadata,
)
from doc_processing.reconciliation.contracts import RECONCILIATION_POLICY_VERSION
from doc_processing.reconciliation.observability import (
    ProofDecisionCounts,
    ReconciliationObservabilitySummary,
    StatementLinkCounts,
)
from doc_processing.references.tex_overlay import TexReferenceProjectionTotals
from doc_processing.tex_source import (
    HISTORICAL_AUX_COMPILATION_PROFILE,
    TRUSTED_ARXIV_LOCAL_PROFILE,
    AuxCompilationResult,
    TexExtractionResult,
)


def _reconciliation_summary(
    *, projection: bool = True
) -> ReconciliationObservabilitySummary:
    return ReconciliationObservabilitySummary(
        policy_version=RECONCILIATION_POLICY_VERSION,
        link_counts=StatementLinkCounts(),
        proof_counts=ProofDecisionCounts(0, 0, 0, 0, 0, 0, 0, 0),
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
        aux=AuxCompilationResult(
            status="available",
            attempt_count=1,
            engine="pdflatex",
            label_to_display_number={"fixture": "1"},
            metadata={
                "compilation_profile": HISTORICAL_AUX_COMPILATION_PROFILE,
                "runner_profile": TRUSTED_ARXIV_LOCAL_PROFILE,
                "runner_policy_version": "trusted-arxiv-local-v4",
                "aux_parser_version": "aux-parser-v4",
            },
        ),
    )


async def _seed_arxiv_source(
    session_factory,
    document_id,
    *,
    payload: bytes = b"source",
    source: ArxivSourceFetch | None = None,
) -> None:
    requested = ArxivReference("2012.40012", None)
    metadata = ResolvedArxivMetadata(
        reference=ArxivReference("2012.40012", 1),
        title="Fixture",
        license_uri=None,
    )
    canonical_source = source or ArxivSourceFetch.downloaded(
        payload,
        magic_type=ArxivSourceMagicType.tex,
    )
    async with session_factory() as session:
        await ArxivDocumentSourceRepository(session).create(
            document_id=document_id,
            requested=requested,
            metadata=metadata,
            source=canonical_source,
        )
        await session.commit()


__all__ = (
    "_reconciliation_summary",
    "_seed_arxiv_source",
    "_tex_result",
)
