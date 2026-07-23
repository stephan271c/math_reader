"""Production-neutral TeX source materialization and statement extraction.

The package deliberately has no knowledge of arXiv identifiers, application
models, or the research corpus layout.  Callers provide an archive or source
directory and receive immutable, typed source facts.
"""

from .archive import materialize_source_archive
from .contracts import (
    ArchiveLimits,
    ArchiveMaterializationResult,
    AuxCompilationResult,
    AuxCompilationSummary,
    AuxCompiler,
    ProofOwnershipClaimKind,
    ProofOwnershipFailure,
    ProofOwnershipMethod,
    ProofOwnershipResolution,
    ProofOwnershipStatus,
    SourceGraph,
    SourceSegment,
    TexDocumentPosition,
    TexExtractionResult,
    TexProofCandidate,
    TexReferenceMention,
    TexReferenceTarget,
    TexSourceDiagnostic,
    TexSourceSpan,
    TexStatement,
)
from .aux_compiler import (
    AuxCompilationLimits,
    AuxOutputError,
    AuxProcessOutcome,
    HISTORICAL_AUX_COMPILATION_PROFILE,
    TRUSTED_ARXIV_LOCAL_PROFILE,
    compile_aux,
)
from .extraction import (
    TEX_EXTRACTION_SCHEMA_VERSION,
    extract_tex_directory,
    extract_tex_source,
)
from .source_graph import select_source_graph

__all__ = [
    "ArchiveLimits",
    "ArchiveMaterializationResult",
    "AuxCompilationLimits",
    "AuxCompilationResult",
    "AuxCompilationSummary",
    "AuxCompiler",
    "AuxOutputError",
    "AuxProcessOutcome",
    "HISTORICAL_AUX_COMPILATION_PROFILE",
    "ProofOwnershipClaimKind",
    "ProofOwnershipFailure",
    "ProofOwnershipMethod",
    "ProofOwnershipResolution",
    "ProofOwnershipStatus",
    "SourceGraph",
    "SourceSegment",
    "TEX_EXTRACTION_SCHEMA_VERSION",
    "TexExtractionResult",
    "TexDocumentPosition",
    "TexProofCandidate",
    "TexReferenceMention",
    "TexReferenceTarget",
    "TexSourceDiagnostic",
    "TexSourceSpan",
    "TexStatement",
    "TRUSTED_ARXIV_LOCAL_PROFILE",
    "compile_aux",
    "extract_tex_directory",
    "extract_tex_source",
    "materialize_source_archive",
    "select_source_graph",
]
