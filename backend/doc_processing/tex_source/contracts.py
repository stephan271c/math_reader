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
ReferenceResolutionStatus = Literal["linked", "unlinked", "ambiguous", "out_of_scope"]
ReferenceOwnerKind = Literal["statement", "proof"]
ReferenceTargetKind = Literal[
    "statement",
    "equation",
    "bibliography",
    "label",
    "non_math",
    "figure",
    "table",
    "section",
    "item",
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


@dataclass(frozen=True, order=True, slots=True)
class TexDocumentPosition:
    """A position in the include-expanded document.

    Raw source coordinates are intentionally kept in :class:`TexSourceSpan`;
    this value only supplies a comparable expansion occurrence/order.
    """

    segment_order: int
    char_offset: int
    source_occurrence: int = 0

    def __post_init__(self) -> None:
        if self.segment_order < 0 or self.char_offset < 0:
            raise ValueError("invalid document position")
        if self.source_occurrence < 0:
            raise ValueError("invalid source occurrence")


@dataclass(frozen=True, slots=True)
class SourceSegment:
    """One raw-file slice in TeX include-expansion order."""

    source_file: str
    char_start: int
    char_end: int
    document_order: int
    source_occurrence: int

    def __post_init__(self) -> None:
        if self.char_start < 0 or self.char_end < self.char_start:
            raise ValueError("invalid source segment")
        if self.document_order < 0 or self.source_occurrence < 0:
            raise ValueError("invalid source segment order")


@dataclass(frozen=True, slots=True)
class SourceGraph:
    selected_root: str
    reachable_files: tuple[str, ...]
    alternative_roots: tuple[str, ...]
    source_tree_hash: str
    source_segments: tuple[SourceSegment, ...] = ()
    diagnostics: tuple[TexSourceDiagnostic, ...] = ()


@dataclass(frozen=True, slots=True)
class AuxCompilationResult:
    """Typed best-effort AUX facts for the current extraction only."""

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
    """Compile the one document root already selected by source extraction."""

    def __call__(
        self, source_root: Path, selected_root: str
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
    document_position: TexDocumentPosition | None = None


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
    document_position: TexDocumentPosition | None = None
    environment_span: TexSourceSpan | None = None


@dataclass(frozen=True, slots=True)
class TexReferenceTarget:
    target_id: str
    target_kind: ReferenceTargetKind
    semantic_id: str | None = None
    latex_label: str | None = None
    display_number: str | None = None
    statement_id: str | None = None
    bibliography_key: str | None = None
    citation_marker: str | None = None
    span: TexSourceSpan | None = None
    raw_tex: str | None = None
    document_position: TexDocumentPosition | None = None
    provenance: str | None = None
    source_file_rel: str | None = None
    line_number: int | None = None
    line_context: Mapping[str, object] | None = None
    content_excerpt: str | None = None

    def __post_init__(self) -> None:
        if self.target_kind not in {
            "statement",
            "equation",
            "bibliography",
            "label",
            "non_math",
            "figure",
            "table",
            "section",
            "item",
        }:
            raise ValueError(f"unknown reference target kind: {self.target_kind!r}")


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
    document_position: TexDocumentPosition | None = None
    kind: str = "unknown"
    ref_type: str | None = None
    locator: str | None = None
    citation: str | None = None
    citation_items: tuple[str, ...] = ()
    equation_labels: tuple[str, ...] = ()
    confidence_tier: str | None = None
    candidate_count: int = 0
    resolution_reason: str | None = None
    scope_reason: str | None = None
    citation_statement_name: str | None = None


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

    def __post_init__(self) -> None:
        """Validate the canonical semantic graph at its construction boundary."""

        statement_ids = [statement.tex_id for statement in self.statements]
        proof_ids = [proof.proof_id for proof in self.proof_candidates]
        mention_ids = [mention.mention_id for mention in self.reference_mentions]
        target_ids = [target.target_id for target in self.reference_targets]
        for name, identities in (
            ("statement", statement_ids),
            ("proof", proof_ids),
            ("reference mention", mention_ids),
            ("reference target", target_ids),
        ):
            if len(identities) != len(set(identities)):
                raise ValueError(f"TeX {name} identities must be unique")

        known_statements = set(statement_ids)
        known_proofs = set(proof_ids)
        known_targets = set(target_ids)
        for proof in self.proof_candidates:
            ownership = proof.ownership
            if (
                ownership.owner_statement_id is not None
                and ownership.owner_statement_id not in known_statements
            ):
                raise ValueError(f"TeX proof {proof.proof_id!r} names an unknown owner")
            if set(ownership.candidate_owner_ids) - known_statements:
                raise ValueError(
                    f"TeX proof {proof.proof_id!r} has unknown owner candidates"
                )
            if (
                ownership.association_status == "associated"
                and ownership.owner_statement_id is None
            ):
                raise ValueError(
                    f"associated TeX proof {proof.proof_id!r} requires an owner"
                )

        for target in self.reference_targets:
            if (
                target.statement_id is not None
                and target.statement_id not in known_statements
            ):
                raise ValueError(
                    f"TeX target {target.target_id!r} names an unknown statement"
                )
            if target.target_kind == "statement" and target.statement_id is None:
                raise ValueError(
                    f"TeX statement target {target.target_id!r} has no statement"
                )

        for mention in self.reference_mentions:
            if mention.owner_kind not in {"statement", "proof"}:
                raise ValueError(
                    f"TeX mention {mention.mention_id!r} has an unknown owner kind"
                )
            if mention.resolution_status not in {
                "linked",
                "unlinked",
                "ambiguous",
                "out_of_scope",
            }:
                raise ValueError(
                    f"TeX mention {mention.mention_id!r} has an unknown resolution status"
                )
            known_owner = (
                mention.owner_id in known_statements
                if mention.owner_kind == "statement"
                else mention.owner_id in known_proofs
            )
            if not known_owner:
                raise ValueError(
                    f"TeX mention {mention.mention_id!r} has an unknown owner"
                )
            if set(mention.target_ids) - known_targets:
                raise ValueError(
                    f"TeX mention {mention.mention_id!r} has unknown targets"
                )
            if mention.resolution_status == "linked" and len(mention.target_ids) != 1:
                raise ValueError(
                    f"linked TeX mention {mention.mention_id!r} requires one target"
                )

    @property
    def partial_failure(self) -> bool:
        return self.status == "partial" or bool(
            [item for item in self.diagnostics if item.severity == "error"]
        )


__all__ = [
    "ArchiveLimits",
    "ArchiveMaterializationResult",
    "AuxCompilationResult",
    "AuxCompiler",
    "ProofAssociationStatus",
    "ProofOwnershipEvidence",
    "SourceGraph",
    "SourceSegment",
    "TexExtractionResult",
    "TexDocumentPosition",
    "TexProofCandidate",
    "TexReferenceMention",
    "TexReferenceTarget",
    "TexSourceDiagnostic",
    "TexSourceSpan",
    "TexStatement",
]
