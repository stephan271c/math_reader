"""Production-neutral TeX source materialization and statement extraction.

The package deliberately has no knowledge of arXiv identifiers, application
models, or the research corpus layout.  Callers provide an archive or source
directory and receive immutable, typed source facts.
"""

from .archive import materialize_source_archive
from .contracts import (
    ArchiveLimits,
    ArchiveMaterializationResult,
    AuxCompiler,
    MAX_COMPILED_PAGE_HINTS,
    MAX_COMPILED_PAGE_INDEX,
    ProofOwnershipClaimKind,
    ProofOwnershipFailure,
    ProofOwnershipMethod,
    ProofOwnershipResolution,
    ProofOwnershipStatus,
    RenderedTexMatchingProjection,
    SourceGraph,
    SourceSegment,
    TEX_EXTRACTION_SCHEMA_VERSION,
    TexDisplayDiagnostic,
    TexCompilationArtifacts,
    TexDocumentPosition,
    TexExtractionResult,
    TexProofCandidate,
    TexReferenceMention,
    TexReferenceTarget,
    TexSourceDiagnostic,
    TexSourceSpan,
    TexStatement,
    TexStatementDisplayProjection,
)
from .aux_compiler import (
    AuxCompilationLimits,
    AuxOutputError,
    AuxProcessOutcome,
    HISTORICAL_AUX_COMPILATION_PROFILE,
    TRUSTED_ARXIV_LOCAL_PROFILE,
    compile_aux,
)
from .display_projection import (
    TEX_DISPLAY_PROJECTOR_VERSION,
    TexDisplayProjectionContextError,
    build_tex_display_projections,
    build_tex_proof_display_projections,
    build_tex_statement_display_projections,
)
from .extraction import (
    PreparedTexAnalysis,
    extract_tex_directory,
    extract_tex_source,
    finalize_tex_analysis,
    prepare_tex_directory,
)
from .source_graph import select_source_graph

__all__ = [
    "ArchiveLimits",
    "ArchiveMaterializationResult",
    "AuxCompilationLimits",
    "AuxCompiler",
    "AuxOutputError",
    "AuxProcessOutcome",
    "HISTORICAL_AUX_COMPILATION_PROFILE",
    "MAX_COMPILED_PAGE_HINTS",
    "MAX_COMPILED_PAGE_INDEX",
    "PreparedTexAnalysis",
    "ProofOwnershipClaimKind",
    "ProofOwnershipFailure",
    "ProofOwnershipMethod",
    "ProofOwnershipResolution",
    "ProofOwnershipStatus",
    "RenderedTexMatchingProjection",
    "SourceGraph",
    "SourceSegment",
    "TEX_EXTRACTION_SCHEMA_VERSION",
    "TEX_DISPLAY_PROJECTOR_VERSION",
    "TexDisplayProjectionContextError",
    "TexDisplayDiagnostic",
    "TexCompilationArtifacts",
    "TexExtractionResult",
    "TexDocumentPosition",
    "TexProofCandidate",
    "TexReferenceMention",
    "TexReferenceTarget",
    "TexSourceDiagnostic",
    "TexSourceSpan",
    "TexStatement",
    "TexStatementDisplayProjection",
    "TRUSTED_ARXIV_LOCAL_PROFILE",
    "compile_aux",
    "build_tex_display_projections",
    "build_tex_proof_display_projections",
    "build_tex_statement_display_projections",
    "extract_tex_directory",
    "extract_tex_source",
    "finalize_tex_analysis",
    "materialize_source_archive",
    "prepare_tex_directory",
    "select_source_graph",
]
