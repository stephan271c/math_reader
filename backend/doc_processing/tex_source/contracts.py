"""Typed contracts for reusable TeX source extraction.

All paths in public extraction values are POSIX paths relative to the supplied
source root.  Temporary or host-absolute paths never cross this boundary.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
import re
from types import MappingProxyType
from typing import Literal, Protocol

from doc_processing.latex_utils.references.normalization import (
    SourceLabelKey,
    normalize_label_canonical,
    normalize_source_label_key,
    normalize_type,
)
from doc_processing.latex_utils.statements.types import CANONICAL_STATEMENT_TYPES
from .latex_utils.statements.discovery import resolve_source_statement_type


ArchiveStatus = Literal["available", "unavailable", "invalid"]
TEX_EXTRACTION_SCHEMA_VERSION = 1
_ARCHIVE_FORMAT_RE = re.compile(r"[a-z0-9][a-z0-9._-]*")
_MAX_ARCHIVE_DIAGNOSTICS = 1
AuxStatus = Literal[
    "available",
    "unavailable",
    "failed",
    "timed_out",
    "cancelled",
    "resource_limited",
]
AuxMappingOrigin = Literal["fresh_success", "degraded_attempt", "retained_source"]
StatementLabelRole = Literal["none", "primary", "ambiguous_leading", "non_primary"]
StatementNumberAuthorityReason = Literal[
    "authoritative",
    "unnumbered",
    "unlabeled",
    "non_primary_label",
    "ambiguous_primary_labels",
    "duplicate_or_colliding_label",
    "retained_source",
    "degraded_compile",
    "missing_mapping",
    "noncanonical_number",
    "inconsistent_mapping",
]
_CANONICAL_STATEMENT_NUMBER_RE = re.compile(r"^(?:[A-Za-z]?\d+(?:\.\d+)*|[A-Za-z]+)$")
DiagnosticSeverity = Literal["warning", "error"]
ProofOwnershipStatus = Literal["none", "resolved", "failed"]
ProofOwnershipClaimKind = Literal["none", "source_label", "structural"]
ProofOwnershipMethod = Literal["exact_source_label", "structural"]
ProofOwnershipFailure = Literal[
    "unresolved",
    "ambiguous",
    "conflicting",
    "wrong_type",
    "duplicate",
    "forward_owner",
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


def canonical_display_number(raw: object) -> str | None:
    """Return the safe canonical author-visible form of a display number."""

    canonical = normalize_label_canonical(raw)
    if canonical is None or _CANONICAL_STATEMENT_NUMBER_RE.fullmatch(canonical) is None:
        return None
    return canonical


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

    def __post_init__(self) -> None:
        if self.status not in {"available", "unavailable", "invalid"}:
            raise ValueError(f"unknown archive materialization status: {self.status!r}")
        for field_name, value in (
            ("compressed_bytes", self.compressed_bytes),
            ("expanded_bytes", self.expanded_bytes),
            ("file_count", self.file_count),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"archive {field_name} must be a non-negative integer")
        if not isinstance(self.format, str) or not _ARCHIVE_FORMAT_RE.fullmatch(
            self.format
        ):
            raise ValueError("archive format must be a non-empty token")
        if (self.status == "available") != (self.source_root is not None):
            raise ValueError(
                "available archive status requires exactly one source root"
            )
        if len(self.diagnostics) > _MAX_ARCHIVE_DIAGNOSTICS:
            raise ValueError("archive diagnostics exceed the bounded producer policy")

    @property
    def available(self) -> bool:
        return self.status == "available"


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
class AuxCompilationSummary:
    """Historical AUX attempt posture without reconstructed live mappings."""

    available: bool = False
    engine: str | None = None
    attempts: int = 0
    had_errors: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.available, bool) or not isinstance(
            self.had_errors, bool
        ):
            raise TypeError("AUX summary flags must be booleans")
        if isinstance(self.attempts, bool) or not isinstance(self.attempts, int):
            raise TypeError("AUX summary attempt count must be a strict integer")
        if self.attempts < 0:
            raise ValueError("AUX summary attempt count must be non-negative")
        if self.available and self.attempts == 0:
            raise ValueError("historical AUX availability requires attempted work")
        if self.engine is not None and not self.engine.strip():
            raise ValueError("AUX summary engine must be a non-empty name")
        if self.engine is not None and (not self.available or self.attempts == 0):
            raise ValueError(
                "a historical successful AUX engine requires available attempted work"
            )

    @property
    def historical_status(self) -> Literal["available", "failed", "unavailable"]:
        """Project the legacy four-field posture to its reporting cohort."""

        if self.available:
            return "available"
        if self.attempts > 0:
            return "failed"
        return "unavailable"

    @classmethod
    def from_result(cls, result: AuxCompilationResult) -> AuxCompilationSummary:
        """Project a mapping-bearing live result to its compact posture."""

        return cls(
            available=result.mappings_available,
            engine=result.engine,
            attempts=result.attempt_count,
            had_errors=result.had_errors,
        )


@dataclass(frozen=True, slots=True)
class AuxLabelMappingEvidence:
    """Bounded lineage for one first-win AUX label mapping."""

    source_label: SourceLabelKey
    display_number: str
    origin: AuxMappingOrigin
    aux_file: str
    compile_target: str | None = None
    engine: str | None = None
    attempt_ordinal: int | None = None
    definition_count: int = 1
    internally_consistent: bool = True

    def __post_init__(self) -> None:
        if normalize_source_label_key(self.source_label) != self.source_label:
            raise ValueError("AUX evidence requires an exact source-label key")
        if not self.display_number.strip():
            raise ValueError("AUX evidence requires a non-empty display number")
        if self.origin not in {
            "fresh_success",
            "degraded_attempt",
            "retained_source",
        }:
            raise ValueError("unknown AUX mapping origin")
        if not _is_canonical_relative_posix_path(self.aux_file):
            raise ValueError("AUX evidence file must be canonical and relative")
        if self.compile_target is not None and not _is_canonical_relative_posix_path(
            self.compile_target
        ):
            raise ValueError("AUX compile target must be canonical and relative")
        if isinstance(self.attempt_ordinal, bool) or (
            self.attempt_ordinal is not None
            and (not isinstance(self.attempt_ordinal, int) or self.attempt_ordinal <= 0)
        ):
            raise ValueError("AUX evidence attempt ordinal must be positive")
        if (
            isinstance(self.definition_count, bool)
            or not isinstance(self.definition_count, int)
            or self.definition_count <= 0
        ):
            raise ValueError("AUX evidence definition count must be positive")
        if not isinstance(self.internally_consistent, bool):
            raise TypeError("AUX evidence consistency must be a boolean")
        if self.engine is not None and not self.engine.strip():
            raise ValueError("AUX evidence engine must be non-empty")
        if self.origin == "retained_source":
            if any(
                value is not None
                for value in (self.compile_target, self.engine, self.attempt_ordinal)
            ):
                raise ValueError("retained AUX evidence cannot name an attempt")
        elif (
            self.compile_target is None
            or self.engine is None
            or self.attempt_ordinal is None
        ):
            raise ValueError("current-attempt AUX evidence requires attempt details")


@dataclass(frozen=True, slots=True)
class AuxCompilationResult:
    """Typed mapping evidence recovered by the current AUX compilation only."""

    status: AuxStatus = "unavailable"
    attempt_count: int = 0
    engine: str | None = None
    label_to_display_number: Mapping[SourceLabelKey, str] = field(default_factory=dict)
    label_mapping_evidence: Mapping[SourceLabelKey, AuxLabelMappingEvidence] = field(
        default_factory=dict
    )
    bibliography_key_to_marker: Mapping[str, str] = field(default_factory=dict)
    had_errors: bool = False
    diagnostics: tuple[TexSourceDiagnostic, ...] = ()
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "label_to_display_number",
            MappingProxyType(dict(self.label_to_display_number)),
        )
        object.__setattr__(
            self,
            "bibliography_key_to_marker",
            MappingProxyType(dict(self.bibliography_key_to_marker)),
        )
        object.__setattr__(
            self,
            "label_mapping_evidence",
            MappingProxyType(dict(self.label_mapping_evidence)),
        )
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))
        if isinstance(self.attempt_count, bool) or not isinstance(
            self.attempt_count, int
        ):
            raise TypeError("AUX attempt count must be a strict integer")
        if self.attempt_count < 0:
            raise ValueError("AUX attempt count must be non-negative")
        mappings_present = bool(
            self.label_to_display_number or self.bibliography_key_to_marker
        )
        if (self.status == "available") != mappings_present:
            raise ValueError(
                "available AUX status requires usable mappings and vice versa"
            )
        if self.engine is not None and not self.engine.strip():
            raise ValueError("AUX engine must be a non-empty name")
        if self.engine is not None and (
            self.attempt_count == 0
            or self.status != "available"
            or not mappings_present
        ):
            raise ValueError(
                "a successful AUX engine requires attempts and available mappings"
            )
        if self.status == "available" and self.attempt_count == 0:
            raise ValueError("available AUX mappings require attempted work")
        if any(
            not isinstance(label, str) or normalize_source_label_key(label) != label
            for label in self.label_to_display_number
        ):
            raise ValueError("AUX labels must use exact source-label keys")
        if any(
            not isinstance(value, str) or not value.strip()
            for value in self.label_to_display_number.values()
        ):
            raise ValueError("AUX label mappings require non-empty display values")
        if any(
            not isinstance(key, str)
            or not key.strip()
            or not isinstance(value, str)
            or not value.strip()
            for key, value in self.bibliography_key_to_marker.items()
        ):
            raise ValueError(
                "AUX bibliography mappings require non-empty keys and markers"
            )
        if set(self.label_mapping_evidence) - set(self.label_to_display_number):
            raise ValueError("AUX evidence must correspond to a usable label mapping")
        for label, evidence in self.label_mapping_evidence.items():
            if (
                not isinstance(evidence, AuxLabelMappingEvidence)
                or evidence.source_label != label
                or evidence.display_number != self.label_to_display_number[label]
            ):
                raise ValueError("AUX label evidence disagrees with its mapping")

    @property
    def mappings_available(self) -> bool:
        return bool(self.label_to_display_number or self.bibliography_key_to_marker)


class AuxCompiler(Protocol):
    """Run the shared bounded AUX workflow over one full source tree."""

    def __call__(self, source_root: Path) -> AuxCompilationResult: ...


def proof_owner_type_is_compatible(*, claim_type: str, owner_type: str) -> bool:
    """Whether one canonical statement type can satisfy a proof-owner claim."""

    return owner_type == claim_type or (
        claim_type == "theorem" and owner_type == "claim"
    )


@dataclass(frozen=True, slots=True)
class ProofOwnershipResolution:
    """A coherent proof-owner result with bounded claim and failure state."""

    status: ProofOwnershipStatus
    claim_kind: ProofOwnershipClaimKind
    owner_statement_id: str | None = None
    method: ProofOwnershipMethod | None = None
    failure: ProofOwnershipFailure | None = None
    raw_claim: str | None = None
    claim_labels: tuple[SourceLabelKey, ...] = ()
    claim_type: str | None = None

    def __post_init__(self) -> None:
        if self.status not in {"none", "resolved", "failed"}:
            raise ValueError(f"unknown proof ownership status: {self.status!r}")
        if self.claim_kind not in {
            "none",
            "source_label",
            "structural",
        }:
            raise ValueError(f"unknown proof ownership claim: {self.claim_kind!r}")
        if self.method not in {
            None,
            "exact_source_label",
            "structural",
        }:
            raise ValueError(f"unknown proof ownership method: {self.method!r}")
        if self.failure not in {
            None,
            "unresolved",
            "ambiguous",
            "conflicting",
            "wrong_type",
            "duplicate",
            "forward_owner",
        }:
            raise ValueError(f"unknown proof ownership failure: {self.failure!r}")
        if self.status == "none":
            if (
                self.claim_kind != "none"
                or any(
                    value is not None
                    for value in (
                        self.owner_statement_id,
                        self.method,
                        self.failure,
                        self.raw_claim,
                        self.claim_type,
                    )
                )
                or self.claim_labels
            ):
                raise ValueError("empty proof ownership cannot carry claim state")
            return

        if self.status == "resolved":
            if (
                self.owner_statement_id is None
                or self.method is None
                or self.failure is not None
            ):
                raise ValueError(
                    "resolved proof ownership requires one owner and method"
                )
        elif (
            self.owner_statement_id is not None
            or self.method is not None
            or self.failure is None
        ):
            raise ValueError("failed proof ownership requires only a failure reason")

        if self.claim_kind == "source_label":
            if not self.claim_labels or self.raw_claim is None:
                raise ValueError("source-label ownership requires exact label evidence")
            if any(
                normalize_source_label_key(label) != label
                for label in self.claim_labels
            ):
                raise ValueError("source-label ownership requires normalized labels")
            if self.status == "resolved" and self.method != "exact_source_label":
                raise ValueError("source-label ownership requires its exact method")
            return

        if self.claim_kind == "structural":
            if self.status != "resolved" or self.method != "structural":
                raise ValueError("structural ownership must be resolved structurally")
            if (
                self.raw_claim is not None
                or self.claim_labels
                or self.claim_type is not None
            ):
                raise ValueError("structural ownership cannot carry explicit evidence")
            return

        raise ValueError("non-empty proof ownership requires a claim kind")


@dataclass(frozen=True, slots=True)
class TexProofCandidate:
    proof_id: str
    raw_tex: str
    span: TexSourceSpan
    source_order: int
    title: str | None
    ownership: ProofOwnershipResolution
    document_position: TexDocumentPosition | None = None


@dataclass(frozen=True, slots=True)
class TexStatementNumberAuthority:
    """Qualified author-facing number evidence for one TeX statement."""

    authoritative: bool
    reason: StatementNumberAuthorityReason
    label_role: StatementLabelRole
    source_label: SourceLabelKey | None = None
    source_span: TexSourceSpan | None = None
    display_number: str | None = None
    canonical_display_number: str | None = None
    active_definition_count: int = 0
    mapping_origin: AuxMappingOrigin | None = None
    aux_file: str | None = None
    compile_target: str | None = None
    engine: str | None = None
    attempt_ordinal: int | None = None
    selected_root: str | None = None

    def __post_init__(self) -> None:
        if self.reason not in {
            "authoritative",
            "unnumbered",
            "unlabeled",
            "non_primary_label",
            "ambiguous_primary_labels",
            "duplicate_or_colliding_label",
            "retained_source",
            "degraded_compile",
            "missing_mapping",
            "noncanonical_number",
            "inconsistent_mapping",
        }:
            raise ValueError("unknown statement-number authority reason")
        if self.label_role not in {
            "none",
            "primary",
            "ambiguous_leading",
            "non_primary",
        }:
            raise ValueError("unknown statement label role")
        has_label = self.source_label is not None
        if has_label != (self.source_span is not None):
            raise ValueError("statement number label and span must occur together")
        if (
            has_label
            and normalize_source_label_key(self.source_label) != self.source_label
        ):
            raise ValueError("statement number source labels must remain exact")
        if (self.label_role == "none") == has_label:
            raise ValueError("statement label role disagrees with label evidence")
        if isinstance(self.active_definition_count, bool) or (
            not isinstance(self.active_definition_count, int)
            or self.active_definition_count < 0
        ):
            raise ValueError("statement label multiplicity must be non-negative")
        if self.authoritative != (self.reason == "authoritative"):
            raise ValueError("statement authority flag and reason disagree")
        if not has_label and self.active_definition_count != 0:
            raise ValueError("unlabeled statements cannot have label definitions")
        if self.display_number is not None and not self.display_number.strip():
            raise ValueError("statement display numbers must be non-empty")
        canonical = canonical_display_number(self.display_number)
        if self.canonical_display_number != canonical:
            raise ValueError("statement canonical display number is inconsistent")

        attempt_fields = (self.compile_target, self.engine, self.attempt_ordinal)
        if self.mapping_origin is None:
            if self.aux_file is not None or any(
                value is not None for value in attempt_fields
            ):
                raise ValueError("statement AUX details require a mapping origin")
        else:
            if self.aux_file is None or not _is_canonical_relative_posix_path(
                self.aux_file
            ):
                raise ValueError("statement mapping origin requires an AUX file")
            if self.mapping_origin == "retained_source":
                if any(value is not None for value in attempt_fields):
                    raise ValueError(
                        "retained statement mappings cannot name an attempt"
                    )
            elif (
                self.compile_target is None
                or self.engine is None
                or self.attempt_ordinal is None
                or not _is_canonical_relative_posix_path(self.compile_target)
                or not self.engine.strip()
                or isinstance(self.attempt_ordinal, bool)
                or self.attempt_ordinal <= 0
            ):
                raise ValueError(
                    "current statement mappings require exact attempt evidence"
                )

        expected_role = {
            "unnumbered": "none",
            "unlabeled": "none",
            "non_primary_label": "non_primary",
            "ambiguous_primary_labels": "ambiguous_leading",
        }.get(self.reason)
        if expected_role is not None and self.label_role != expected_role:
            raise ValueError("statement authority reason disagrees with label role")
        if self.reason == "duplicate_or_colliding_label" and (
            self.label_role != "primary" or self.active_definition_count == 1
        ):
            raise ValueError(
                "duplicate statement authority requires a primary collision"
            )
        if (
            self.reason == "retained_source"
            and self.mapping_origin != "retained_source"
        ):
            raise ValueError("retained statement authority requires retained evidence")
        if (
            self.reason == "degraded_compile"
            and self.mapping_origin != "degraded_attempt"
        ):
            raise ValueError("degraded statement authority requires degraded evidence")
        if self.reason == "noncanonical_number" and (
            self.display_number is None or self.mapping_origin is None
        ):
            raise ValueError("noncanonical authority requires mapped display evidence")
        if self.reason == "inconsistent_mapping" and self.mapping_origin is None:
            raise ValueError("inconsistent authority requires mapping evidence")
        if self.authoritative and (
            self.label_role != "primary"
            or self.source_label is None
            or self.display_number is None
            or self.canonical_display_number is None
            or self.mapping_origin != "fresh_success"
            or self.active_definition_count != 1
            or self.aux_file is None
            or self.compile_target is None
            or self.engine is None
            or self.attempt_ordinal is None
            or self.selected_root is None
        ):
            raise ValueError("authoritative statement number lacks trusted evidence")
        if self.selected_root is not None and not _is_canonical_relative_posix_path(
            self.selected_root
        ):
            raise ValueError("statement authority root must be canonical and relative")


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
    source_labels: tuple[SourceLabelKey, ...] = ()
    source_environment: str | None = None
    source_title: str | None = None
    occurrence_title: str | None = None
    type_declaration_span: TexSourceSpan | None = None
    type_declaration_position: TexDocumentPosition | None = None
    type_declaration_origin: Literal["explicit", "registry"] = "registry"
    display_type: str | None = None
    type_mapping: Literal["exact", "alias", "neutral", "legacy_unknown"] = (
        "legacy_unknown"
    )
    source_numbering: Literal["numbered", "unnumbered", "unknown"] = "unknown"
    number_authority: TexStatementNumberAuthority = field(
        default_factory=lambda: TexStatementNumberAuthority(
            authoritative=False,
            reason="unlabeled",
            label_role="none",
        )
    )

    def __post_init__(self) -> None:
        if self.canonical_type not in CANONICAL_STATEMENT_TYPES:
            raise ValueError("TeX statement canonical type is outside the vocabulary")
        source_environment = self.source_environment or self.environment_name
        display_type = self.display_type or self.source_title or source_environment
        if not source_environment.strip() or not display_type.strip():
            raise ValueError("TeX statement source-facing type fields cannot be empty")
        if self.type_mapping not in {
            "exact",
            "alias",
            "neutral",
            "legacy_unknown",
        }:
            raise ValueError("unknown TeX statement source-type mapping")
        if self.source_numbering not in {"numbered", "unnumbered", "unknown"}:
            raise ValueError("unknown TeX statement numbering declaration")
        if self.type_mapping == "neutral" and self.canonical_type != "other":
            raise ValueError("neutral TeX statement types must map to other")
        if self.type_mapping != "legacy_unknown":
            resolved = resolve_source_statement_type(
                source_environment,
                self.source_title,
            )
            if (
                resolved.canonical_type != self.canonical_type
                or resolved.mapping != self.type_mapping
                or resolved.display_type != display_type
            ):
                raise ValueError(
                    "TeX statement source-type provenance is internally inconsistent"
                )
        object.__setattr__(self, "source_environment", source_environment)
        object.__setattr__(self, "display_type", display_type)
        if self.occurrence_title is not None and not self.occurrence_title.strip():
            raise ValueError("TeX statement occurrence title must be nonblank")
        if self.type_declaration_origin not in {"explicit", "registry"}:
            raise ValueError("unknown TeX statement declaration origin")
        if self.type_declaration_origin == "registry" and (
            self.type_declaration_span is not None
            or self.type_declaration_position is not None
        ):
            raise ValueError(
                "registry statement type cannot carry declaration evidence"
            )
        if len(self.source_labels) != len(set(self.source_labels)):
            raise ValueError("TeX statement source labels must be unique")
        if any(
            normalize_source_label_key(label) != label for label in self.source_labels
        ):
            raise ValueError(
                "TeX statement source labels must use exact normalized keys"
            )
        primary_label = normalize_source_label_key(self.latex_label)
        if (
            primary_label is not None
            and self.source_labels
            and primary_label not in self.source_labels
        ):
            raise ValueError(
                "TeX statement primary label is missing from source labels"
            )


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
    bibliography_resolution_id: str | None = None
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
        if self.span is not None:
            if self.line_number != self.span.line_start:
                raise ValueError(
                    "spanned reference targets derive line number from their span"
                )
            if (
                self.source_file_rel is not None
                and self.source_file_rel != self.span.source_file
            ):
                raise ValueError(
                    "reference target source file disagrees with its source span"
                )
        if (
            self.bibliography_resolution_id is not None
            and self.target_kind != "bibliography"
        ):
            raise ValueError(
                "only bibliography targets can carry bibliography resolution identity"
            )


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
class TexDisplayDiagnostic:
    """One machine-readable reason a statement was unsafe to display-project."""

    code: str
    detail: str


@dataclass(frozen=True, slots=True)
class TexStatementDisplayProjection:
    """Markdown-ready TeX content with explicit projection confidence.

    ``rendered`` proves the bounded projector's supported path. ``best_effort``
    instead retains a deterministic, non-empty, extraction-bounded body derived
    from the selected statement's source-visible TeX after that path fails. The
    diagnostic distinguishes the evidence levels; it does not make the latter
    body unrelated to its selected statement.
    """

    status: Literal["rendered", "best_effort", "abstained"]
    markdown: str | None
    diagnostics: tuple[TexDisplayDiagnostic, ...] = ()
    expanded_macros: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.status not in {"rendered", "best_effort", "abstained"}:
            raise ValueError("unknown TeX display-projection status")
        if (self.status != "abstained") != (self.markdown is not None):
            raise ValueError("displayable status and Markdown presence must agree")
        if self.status == "abstained" and not self.diagnostics:
            raise ValueError("display-projection abstention requires a diagnostic")
        if self.status == "best_effort" and not self.diagnostics:
            raise ValueError("best-effort display projection requires a diagnostic")
        if self.markdown is not None and not self.markdown.strip():
            raise ValueError("TeX display projection cannot be empty")
        if any(
            not isinstance(item, TexDisplayDiagnostic)
            or not item.code.strip()
            or not item.detail.strip()
            for item in self.diagnostics
        ):
            raise ValueError("TeX display diagnostics must be typed and non-empty")
        if any(not isinstance(name, str) or not name for name in self.expanded_macros):
            raise ValueError("expanded TeX macro names must be non-empty strings")


@dataclass(frozen=True, slots=True)
class RenderedTexMatchingProjection:
    """Prepared AUX-aware matching text for canonical statements and proofs."""

    statement_text_by_id: Mapping[str, str]
    proof_text_by_id: Mapping[str, str]

    def __post_init__(self) -> None:
        statement_texts = dict(self.statement_text_by_id)
        proof_texts = dict(self.proof_text_by_id)
        if any(
            not isinstance(identity, str) or not identity or not isinstance(text, str)
            for rows in (statement_texts, proof_texts)
            for identity, text in rows.items()
        ):
            raise ValueError("rendered TeX matching projection entries must be typed")
        object.__setattr__(
            self, "statement_text_by_id", MappingProxyType(statement_texts)
        )
        object.__setattr__(self, "proof_text_by_id", MappingProxyType(proof_texts))

    def statement_text(self, statement: TexStatement) -> str:
        return self.statement_text_by_id[statement.tex_id]

    def proof_text(self, proof: TexProofCandidate) -> str:
        return self.proof_text_by_id[proof.proof_id]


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
    statement_display_projections: Mapping[str, TexStatementDisplayProjection] = field(
        default_factory=dict
    )
    proof_display_projections: Mapping[str, TexStatementDisplayProjection] = field(
        default_factory=dict
    )
    unsupported_statement_declaration_count: int = 0
    diagnostics: tuple[TexSourceDiagnostic, ...] = ()
    rendered_matching_projection: RenderedTexMatchingProjection | None = None

    def __post_init__(self) -> None:
        """Validate the canonical semantic graph at its construction boundary."""

        if (
            not isinstance(self.schema_version, int)
            or isinstance(self.schema_version, bool)
            or self.schema_version != TEX_EXTRACTION_SCHEMA_VERSION
        ):
            raise ValueError("unsupported TeX extraction schema version")
        if self.status not in {"available", "partial", "unavailable", "invalid"}:
            raise ValueError(f"unknown TeX extraction status: {self.status!r}")
        if (
            not isinstance(self.unsupported_statement_declaration_count, int)
            or isinstance(self.unsupported_statement_declaration_count, bool)
            or self.unsupported_statement_declaration_count < 0
        ):
            raise ValueError(
                "unsupported statement declaration count must be a non-negative integer"
            )
        for field_name, paths in (
            ("reachable file", self.reachable_files),
            ("alternative root", self.alternative_roots),
        ):
            for path in paths:
                if not _is_canonical_relative_posix_path(path):
                    raise ValueError(
                        f"TeX {field_name} path must be canonical and relative"
                    )

        if self.status in {"available", "partial"}:
            if not _is_canonical_relative_posix_path(self.selected_root):
                raise ValueError(
                    "available TeX extraction requires a canonical selected root"
                )
            if self.selected_root not in self.reachable_files:
                raise ValueError(
                    "TeX extraction selected root must belong to reachable files"
                )
            if (
                not isinstance(self.source_tree_hash, str)
                or not self.source_tree_hash.strip()
            ):
                raise ValueError("available TeX extraction requires a source tree hash")
        else:
            if self.selected_root is not None or self.source_tree_hash is not None:
                raise ValueError(
                    "unavailable TeX extraction cannot carry source identity"
                )
            if self.reachable_files or self.alternative_roots:
                raise ValueError(
                    "unavailable TeX extraction cannot carry source graph paths"
                )
            if (
                self.statements
                or self.proof_candidates
                or self.reference_mentions
                or self.reference_targets
            ):
                raise ValueError(
                    "unavailable TeX extraction cannot carry a semantic graph"
                )
            if self.aux.mappings_available:
                raise ValueError("unavailable TeX extraction cannot carry AUX mappings")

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

        matching_projection = self.rendered_matching_projection
        if matching_projection is not None:
            if not isinstance(matching_projection, RenderedTexMatchingProjection):
                raise ValueError("TeX matching projection must use the typed contract")
            if set(matching_projection.statement_text_by_id) != set(statement_ids):
                raise ValueError(
                    "TeX matching projection must cover every statement exactly once"
                )
            if set(matching_projection.proof_text_by_id) != set(proof_ids):
                raise ValueError(
                    "TeX matching projection must cover every proof exactly once"
                )

        projections = dict(self.statement_display_projections)
        if projections and set(projections) != set(statement_ids):
            raise ValueError(
                "TeX display projections must cover every statement exactly once"
            )
        if any(
            not isinstance(projection, TexStatementDisplayProjection)
            for projection in projections.values()
        ):
            raise ValueError("TeX display projections must use the typed contract")
        object.__setattr__(
            self, "statement_display_projections", MappingProxyType(projections)
        )
        proof_projections = dict(self.proof_display_projections)
        if proof_projections and set(proof_projections) != set(proof_ids):
            raise ValueError(
                "TeX proof display projections must cover every proof exactly once"
            )
        if any(
            not isinstance(projection, TexStatementDisplayProjection)
            for projection in proof_projections.values()
        ):
            raise ValueError(
                "TeX proof display projections must use the typed contract"
            )
        object.__setattr__(
            self, "proof_display_projections", MappingProxyType(proof_projections)
        )

        known_statements = set(statement_ids)
        statements_by_id = {
            statement.tex_id: statement for statement in self.statements
        }
        known_proofs = set(proof_ids)
        known_targets = set(target_ids)
        for proof in self.proof_candidates:
            ownership = proof.ownership
            if (
                ownership.owner_statement_id is not None
                and ownership.owner_statement_id not in known_statements
            ):
                raise ValueError(f"TeX proof {proof.proof_id!r} names an unknown owner")
            if ownership.status == "resolved" and ownership.owner_statement_id is None:
                raise ValueError(
                    f"associated TeX proof {proof.proof_id!r} requires an owner"
                )
            owner = statements_by_id.get(ownership.owner_statement_id or "")
            if owner is not None and ownership.claim_kind == "source_label":
                owner_labels = owner.source_labels
                if not owner_labels:
                    primary_label = normalize_source_label_key(owner.latex_label)
                    owner_labels = (primary_label,) if primary_label is not None else ()
                if (
                    len(ownership.claim_labels) != 1
                    or ownership.claim_labels[0] not in owner_labels
                ):
                    raise ValueError(
                        f"TeX proof {proof.proof_id!r} label claim disagrees with owner"
                    )
                if ownership.claim_type is not None:
                    claim_type = normalize_type(ownership.claim_type)
                    owner_type = normalize_type(owner.canonical_type)
                    if (
                        claim_type is None
                        or owner_type is None
                        or not (
                            proof_owner_type_is_compatible(
                                claim_type=claim_type,
                                owner_type=owner_type,
                            )
                        )
                    ):
                        raise ValueError(
                            f"TeX proof {proof.proof_id!r} type claim disagrees with owner"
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


def _is_canonical_relative_posix_path(value: object) -> bool:
    if not isinstance(value, str) or not value or "\\" in value:
        return False
    path = PurePosixPath(value)
    return (
        not path.is_absolute()
        and value == path.as_posix()
        and path != PurePosixPath(".")
        and all(part not in {"", ".", ".."} for part in path.parts)
    )


__all__ = [
    "ArchiveLimits",
    "ArchiveMaterializationResult",
    "AuxCompilationResult",
    "AuxCompilationSummary",
    "AuxLabelMappingEvidence",
    "AuxCompiler",
    "canonical_display_number",
    "ProofOwnershipClaimKind",
    "ProofOwnershipFailure",
    "ProofOwnershipMethod",
    "ProofOwnershipResolution",
    "ProofOwnershipStatus",
    "RenderedTexMatchingProjection",
    "proof_owner_type_is_compatible",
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
    "TexStatementNumberAuthority",
]
