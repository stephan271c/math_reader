"""Production-neutral TeX source materialization and statement extraction.

The package deliberately has no knowledge of arXiv identifiers, application
models, or the research corpus layout.  Callers provide an archive or source
directory and receive immutable, typed source facts.
"""

from .archive import materialize_source_archive
from .contracts import (
    ArchiveLimits,
    ArchiveMaterializationResult,
    AuxCompilationInput,
    AuxCompilationResult,
    AuxCompiler,
    ProofAssociationStatus,
    ProofOwnershipEvidence,
    SourceGraph,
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
    "AuxCompilationInput",
    "AuxCompilationResult",
    "AuxCompiler",
    "ProofAssociationStatus",
    "ProofOwnershipEvidence",
    "SourceGraph",
    "TEX_EXTRACTION_SCHEMA_VERSION",
    "TexExtractionResult",
    "TexProofCandidate",
    "TexReferenceMention",
    "TexReferenceTarget",
    "TexSourceDiagnostic",
    "TexSourceSpan",
    "TexStatement",
    "extract_tex_directory",
    "extract_tex_source",
    "legacy_payload_from_result",
    "materialize_source_archive",
    "select_source_graph",
]
