"""Typed contracts for reusable TeX source extraction.

All paths in public extraction values are POSIX paths relative to the supplied
source root.  Temporary or host-absolute paths never cross this boundary.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol


ArchiveStatus = Literal["available", "unavailable", "invalid"]
AuxStatus = Literal["available", "unavailable", "failed", "timed_out"]
DiagnosticSeverity = Literal["warning", "error"]
ProofAssociationStatus = Literal[
    "associated", "unassociated", "ambiguous", "ineligible"
]
ReferenceResolutionStatus = Literal["linked", "unlinked", "ambiguous"]
ReferenceOwnerKind = Literal["statement", "proof"]
ReferenceTargetKind = Literal[
    "statement", "equation", "bibliography", "label", "non_math"
]


@dataclass(frozen=True, slots=True)
class ArchiveLimits:
    """Resource and path limits enforced while materializing an archive."""

    max_compressed_bytes: int = 64 * 1024 * 1024
    max_expanded_bytes: int = 512 * 1024 * 1024
    max_file_count: int = 10_000
    max_file_bytes: int = 64 * 1024 * 1024
    max_path_depth: int = 24
    max_compression_ratio: float = 200.0
    max_path_length: int = 512

    def __post_init__(self) -> None:
        integer_limits = (
            self.max_compressed_bytes,
            self.max_expanded_bytes,
            self.max_file_count,
            self.max_file_bytes,
            self.max_path_depth,
            self.max_path_length,
        )
        if any(value <= 0 for value in integer_limits):
            raise ValueError("archive integer limits must be positive")
        if self.max_compression_ratio <= 0:
            raise ValueError("archive compression ratio must be positive")


@dataclass(frozen=True, slots=True)
class TexSourceDiagnostic:
    code: str
    message: str
    severity: DiagnosticSeverity = "warning"
    source_file: str | None = None


@dataclass(frozen=True, slots=True)
class ArchiveMaterializationResult:
    status: ArchiveStatus
    source_root: Path | None
    format: str
    compressed_bytes: int
    expanded_bytes: int = 0
    file_count: int = 0
    diagnostics: tuple[TexSourceDiagnostic, ...] = ()

    @property
    def available(self) -> bool:
        return self.status == "available" and self.source_root is not None


@dataclass(frozen=True, slots=True)
class TexSourceSpan:
    source_file: str
    char_start: int
    char_end: int
    line_start: int
    line_end: int

    def __post_init__(self) -> None:
        if self.char_start < 0 or self.char_end < self.char_start:
            raise ValueError("invalid character span")
        if self.line_start < 1 or self.line_end < self.line_start:
            raise ValueError("invalid line span")


@dataclass(frozen=True, slots=True)
class SourceGraph:
    selected_root: str
    reachable_files: tuple[str, ...]
    alternative_roots: tuple[str, ...]
    source_tree_hash: str
    diagnostics: tuple[TexSourceDiagnostic, ...] = ()


@dataclass(frozen=True, slots=True)
class AuxCompilationInput:
    """Only the selected source facts an AUX runner is allowed to consume."""

    source_root: Path
    selected_root: str
    reachable_files: tuple[str, ...]
    source_tree_hash: str


@dataclass(frozen=True, slots=True)
class AuxCompilationResult:
    """Parser-facing AUX facts; execution details can be extended by todo 1170."""

    status: AuxStatus = "unavailable"
    label_to_display_number: Mapping[str, str] = field(default_factory=dict)
    bibliography_key_to_marker: Mapping[str, str] = field(default_factory=dict)
    had_errors: bool = False
    diagnostics: tuple[TexSourceDiagnostic, ...] = ()
    metadata: Mapping[str, object] = field(default_factory=dict)

    @property
    def mappings_available(self) -> bool:
        return bool(self.label_to_display_number or self.bibliography_key_to_marker)


class AuxCompiler(Protocol):
    """Injected AUX enrichment boundary; the TeX parser never runs subprocesses."""

    def compile(
        self, compilation_input: AuxCompilationInput
    ) -> AuxCompilationResult: ...


@dataclass(frozen=True, slots=True)
class ProofOwnershipEvidence:
    association_status: ProofAssociationStatus
    association_method: str | None = None
    owner_statement_id: str | None = None
    structural_adjacency: bool = False
    raw_owner_reference: str | None = None
    resolved_owner_label: str | None = None
    resolved_visible_number: str | None = None
    eligible_by_source_order: bool = True
    candidate_owner_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class TexProofCandidate:
    proof_id: str
    raw_tex: str
    span: TexSourceSpan
    source_order: int
    title: str | None
    ownership: ProofOwnershipEvidence


@dataclass(frozen=True, slots=True)
class TexStatement:
    tex_id: str
    canonical_type: str
    environment_name: str
    latex_label: str | None
    display_number: str | None
    raw_tex: str
    span: TexSourceSpan
    source_order: int
    proof_candidate_ids: tuple[str, ...] = ()
    reference_mention_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class TexReferenceTarget:
    target_id: str
    target_kind: ReferenceTargetKind
    latex_label: str | None = None
    display_number: str | None = None
    statement_id: str | None = None
    bibliography_key: str | None = None
    citation_marker: str | None = None
    span: TexSourceSpan | None = None
    raw_tex: str | None = None


@dataclass(frozen=True, slots=True)
class TexReferenceMention:
    mention_id: str
    owner_kind: ReferenceOwnerKind
    owner_id: str
    raw_tex: str
    command: str
    labels: tuple[str, ...]
    span: TexSourceSpan
    resolution_status: ReferenceResolutionStatus
    target_ids: tuple[str, ...] = ()
    legacy_payload: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class TexExtractionResult:
    schema_version: int
    status: Literal["available", "partial", "unavailable", "invalid"]
    selected_root: str | None
    reachable_files: tuple[str, ...]
    alternative_roots: tuple[str, ...]
    source_tree_hash: str | None
    statements: tuple[TexStatement, ...]
    proof_candidates: tuple[TexProofCandidate, ...]
    reference_mentions: tuple[TexReferenceMention, ...]
    reference_targets: tuple[TexReferenceTarget, ...]
    aux: AuxCompilationResult
    diagnostics: tuple[TexSourceDiagnostic, ...] = ()

    @property
    def partial_failure(self) -> bool:
        return self.status == "partial" or bool(
            [item for item in self.diagnostics if item.severity == "error"]
        )


__all__ = [
    "ArchiveLimits",
    "ArchiveMaterializationResult",
    "AuxCompilationInput",
    "AuxCompilationResult",
    "AuxCompiler",
    "ProofAssociationStatus",
    "ProofOwnershipEvidence",
    "SourceGraph",
    "TexExtractionResult",
    "TexProofCandidate",
    "TexReferenceMention",
    "TexReferenceTarget",
    "TexSourceDiagnostic",
    "TexSourceSpan",
    "TexStatement",
]
