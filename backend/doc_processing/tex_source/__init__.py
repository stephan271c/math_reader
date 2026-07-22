"""Production-neutral TeX source materialization and statement extraction.

The package deliberately has no knowledge of arXiv identifiers, application
models, or the research corpus layout.  Callers provide an archive or source
directory and receive immutable, typed source facts.
"""

from .archive import materialize_source_archive
from .aux_compiler import (
    AuxAttemptRecord,
    AuxOutputLimitError,
    AuxProcessOutcome,
    AuxResourceLimits,
    RestrictedAuxCompiler,
    RestrictedAuxCompilerPolicy,
    TRUSTED_ARXIV_LOCAL_PROFILE,
    aux_cache_key,
    default_aux_process_runner,
    parse_aux_outputs,
)
from .contracts import (
    ArchiveLimits,
    ArchiveMaterializationResult,
    AuxCompilationInput,
    AuxCompilationResult,
    AuxCompiler,
    AuxRootCandidate,
    ProofAssociationStatus,
    ProofOwnershipEvidence,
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
from .extraction import (
    TEX_EXTRACTION_SCHEMA_VERSION,
    extract_tex_directory,
    extract_tex_source,
    legacy_payload_from_result,
)
from .source_graph import select_source_graph

__all__ = [
    "ArchiveLimits",
    "ArchiveMaterializationResult",
    "AuxAttemptRecord",
    "AuxCompilationInput",
    "AuxCompilationResult",
    "AuxCompiler",
    "AuxOutputLimitError",
    "AuxProcessOutcome",
    "AuxResourceLimits",
    "AuxRootCandidate",
    "ProofAssociationStatus",
    "ProofOwnershipEvidence",
    "SourceGraph",
    "SourceSegment",
    "RestrictedAuxCompiler",
    "RestrictedAuxCompilerPolicy",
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
    "aux_cache_key",
    "default_aux_process_runner",
    "extract_tex_directory",
    "extract_tex_source",
    "legacy_payload_from_result",
    "materialize_source_archive",
    "parse_aux_outputs",
    "select_source_graph",
]
