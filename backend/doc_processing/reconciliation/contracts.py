"""Typed output of the deterministic TeX/LLM/OCR reconciliation pass."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import math
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, TypedDict

from doc_processing.matching.content import ContentGateThresholds, ContentMatchScores
from doc_processing.tex_source.contracts import ProofOwnershipResolution

if TYPE_CHECKING:
    from doc_processing.extraction.contracts import ExtractedReferencePayload
    from doc_processing.extraction.statement_location import CanonicalStatementLocation


RECONCILIATION_SCHEMA_VERSION = 3
# This is the first rollout candidate. The earlier implementation carrying this
# token was never deployed, so changing the still-unreleased policy defines v1
# rather than creating a fictitious v2 production lineage.
RECONCILIATION_POLICY_VERSION = "deterministic-union-v1"

StatementDecisionKind = Literal[
    "matched", "recovered", "ambiguous", "unmatched", "invalid"
]
ProofDecisionKind = Literal[
    "attached",
    "already_complete",
    "ambiguous",
    "unmatched",
    "before_owner",
    "statement_overlap",
    "attachment_conflict",
    "owner_not_represented",
]
FidelityOutcome = Literal[
    "equivalent",
    "llm_incomplete_ocr_complete",
    "ocr_incomplete_tex_complete",
    "local_content_conflict",
    "ambiguous",
    "not_evaluable",
]
FidelityAction = Literal[
    "keep_llm",
    "replace_from_ocr",
    "replace_from_tex",
    "abstain",
]
StatementTextOrigin = Literal["llm", "ocr", "tex"]


class ReconciledStatementPayload(TypedDict):
    """Published statement after reconciliation assigns canonical numbering."""

    type: str
    author_label: str | None
    system_number: str
    inferred: bool
    statement: str
    proof: str | None
    equations: list[str]
    references: list[ExtractedReferencePayload]
    index: int
    part_file: str
    part_statement_index: int


FIDELITY_ACTIONS_BY_OUTCOME: Mapping[FidelityOutcome, frozenset[FidelityAction]] = (
    MappingProxyType(
        {
            "equivalent": frozenset({"keep_llm"}),
            "llm_incomplete_ocr_complete": frozenset({"replace_from_ocr", "abstain"}),
            "ocr_incomplete_tex_complete": frozenset({"replace_from_tex", "abstain"}),
            "local_content_conflict": frozenset({"abstain"}),
            "ambiguous": frozenset({"abstain"}),
            "not_evaluable": frozenset({"abstain"}),
        }
    )
)


@dataclass(frozen=True, slots=True)
class ReconciliationPolicy:
    """Explicit reconciliation policies; no field is a weighted confidence score."""

    automatic_recovery_enabled: bool = True
    automatic_fidelity_repair_enabled: bool = True
    duplicate_gate: ContentGateThresholds = ContentGateThresholds(8, 0.80, 0.70, 0.70)
    statement_location_gate: ContentGateThresholds = ContentGateThresholds(
        1, 0.94, 0.90, 0.84
    )
    location_min_length_ratio: float = 0.82
    location_max_length_ratio: float = 1.22
    proof_gate: ContentGateThresholds = ContentGateThresholds(1, 0.92, 0.88, 0.80)
    proof_min_length_ratio: float = 0.78
    proof_max_length_ratio: float = 1.28
    edge_ngram_sizes: tuple[int, ...] = (12, 8, 6, 4)

    def __post_init__(self) -> None:
        ratio_bounds = (
            (
                self.location_min_length_ratio,
                self.location_max_length_ratio,
            ),
            (
                self.proof_min_length_ratio,
                self.proof_max_length_ratio,
            ),
        )
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
            for bounds in ratio_bounds
            for value in bounds
        ):
            raise ValueError("matching length ratios must be finite and positive")
        if any(minimum > maximum for minimum, maximum in ratio_bounds):
            raise ValueError("minimum length ratios cannot exceed maximum ratios")

        if not self.edge_ngram_sizes or any(
            isinstance(size, bool) or not isinstance(size, int) or size < 3
            for size in self.edge_ngram_sizes
        ):
            raise ValueError("edge n-gram sizes must contain values of at least three")


@dataclass(frozen=True, slots=True)
class StatementDecision:
    tex_index: int
    tex_id: str
    decision: StatementDecisionKind
    final_index: int | None
    llm_index: int | None
    method: str | None
    canonical_type: str
    scores: ContentMatchScores | None = None
    score: float | None = None
    runner_up_score: float | None = None
    markdown_start_offset: int | None = None
    markdown_end_offset: int | None = None
    reason: str | None = None

    def __post_init__(self) -> None:
        if (
            isinstance(self.tex_index, bool)
            or not isinstance(self.tex_index, int)
            or self.tex_index < 0
        ):
            raise ValueError("TeX statement index must be non-negative")
        for field_name, value in (
            ("final", self.final_index),
            ("LLM", self.llm_index),
        ):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise ValueError(f"statement {field_name} index must be non-negative")
        if (self.markdown_start_offset is None) != (self.markdown_end_offset is None):
            raise ValueError("statement span offsets must be present together")
        start = self.markdown_start_offset
        end = self.markdown_end_offset
        if start is not None and end is not None:
            if any(
                isinstance(value, bool) or not isinstance(value, int)
                for value in (start, end)
            ):
                raise ValueError("statement span offsets must be integers")
            if start < 0 or start >= end:
                raise ValueError("statement span must be ordered")


@dataclass(frozen=True, slots=True)
class StatementFidelityDecision:
    """Independent fidelity decision for one identity-matched statement."""

    tex_index: int
    tex_id: str
    llm_index: int
    final_index: int | None
    outcome: FidelityOutcome
    action: FidelityAction
    final_text_origin: StatementTextOrigin
    reason_codes: tuple[str, ...]
    tex_llm_scores: ContentMatchScores
    tex_source_tree_hash: str
    renderer_version: str | None = None
    tex_ocr_scores: ContentMatchScores | None = None
    visible_ocr_start_offset: int | None = None
    visible_ocr_end_offset: int | None = None
    original_statement_text: str | None = field(
        default=None,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        if self.outcome not in FIDELITY_ACTIONS_BY_OUTCOME:
            raise ValueError("unknown fidelity outcome")
        if self.action not in FIDELITY_ACTIONS_BY_OUTCOME[self.outcome]:
            raise ValueError("fidelity action is incompatible with its outcome")
        for field_name, value in (
            ("TeX", self.tex_index),
            ("LLM", self.llm_index),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"fidelity {field_name} index must be non-negative")
        if self.final_index is not None and (
            isinstance(self.final_index, bool)
            or not isinstance(self.final_index, int)
            or self.final_index < 0
        ):
            raise ValueError("fidelity final index must be non-negative")
        if not self.tex_id or not self.tex_source_tree_hash:
            raise ValueError("fidelity decision requires TeX source identity")
        if not self.reason_codes or any(
            not isinstance(reason, str) or not reason.strip()
            for reason in self.reason_codes
        ):
            raise ValueError("fidelity decision requires non-empty reason codes")
        if (self.visible_ocr_start_offset is None) != (
            self.visible_ocr_end_offset is None
        ):
            raise ValueError("fidelity OCR evidence offsets must be present together")
        start = self.visible_ocr_start_offset
        end = self.visible_ocr_end_offset
        if start is not None and end is not None:
            if (
                any(
                    isinstance(value, bool) or not isinstance(value, int)
                    for value in (start, end)
                )
                or start < 0
                or start >= end
            ):
                raise ValueError("fidelity OCR evidence span must be ordered")
        if self.action == "replace_from_ocr":
            if self.final_text_origin != "ocr" or start is None:
                raise ValueError("OCR replacement requires OCR origin and evidence")
        elif self.action == "replace_from_tex":
            if self.final_text_origin != "tex":
                raise ValueError("TeX replacement requires TeX origin")
        elif self.final_text_origin != "llm":
            raise ValueError("non-replacement fidelity decisions retain LLM origin")
        replacement = self.action in {"replace_from_ocr", "replace_from_tex"}
        if replacement != (self.original_statement_text is not None):
            raise ValueError(
                "fidelity replacement must preserve exactly one original LLM body"
            )

    def to_provenance_payload(self) -> dict[str, object]:
        """Return the bounded durable audit payload for one final statement."""

        payload: dict[str, object] = {
            "schema_version": 1,
            "outcome": self.outcome,
            "action": self.action,
            "reason_codes": list(self.reason_codes),
            "tex_statement_id": self.tex_id,
            "tex_source_tree_hash": self.tex_source_tree_hash,
        }
        if self.original_statement_text is not None:
            payload["original_statement_text"] = self.original_statement_text
        if self.renderer_version is not None:
            payload["renderer_version"] = self.renderer_version
        if self.visible_ocr_start_offset is not None:
            payload["visible_ocr_spans"] = [
                {
                    "start_offset": self.visible_ocr_start_offset,
                    "end_offset": self.visible_ocr_end_offset,
                }
            ]
        return payload


@dataclass(frozen=True, slots=True)
class ProofDecision:
    proof_id: str
    ownership: ProofOwnershipResolution
    owner_tex_index: int | None
    decision: ProofDecisionKind
    owner_final_index: int | None
    location_method: str | None
    markdown_start_offset: int | None = None
    markdown_end_offset: int | None = None
    score: float | None = None
    runner_up_score: float | None = None
    reason: str | None = None

    @property
    def accepted(self) -> bool:
        return self.decision in {"attached", "already_complete"}

    @property
    def owner_tex_id(self) -> str | None:
        return self.ownership.owner_statement_id

    @property
    def ownership_method(self) -> str | None:
        return self.ownership.method

    def __post_init__(self) -> None:
        for field_name, value in (
            ("owner TeX", self.owner_tex_index),
            ("owner final", self.owner_final_index),
        ):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise ValueError(f"proof {field_name} index must be non-negative")
        if (self.markdown_start_offset is None) != (self.markdown_end_offset is None):
            raise ValueError("proof span offsets must be present together")
        start = self.markdown_start_offset
        end = self.markdown_end_offset
        if start is not None and end is not None:
            if any(
                isinstance(value, bool) or not isinstance(value, int)
                for value in (start, end)
            ):
                raise ValueError("proof span offsets must be integers")
            if start < 0 or start >= end:
                raise ValueError("proof span must be ordered")
        if self.decision == "attached" and (
            self.owner_tex_id is None
            or self.owner_tex_index is None
            or self.owner_final_index is None
            or self.markdown_start_offset is None
        ):
            raise ValueError("attached proof requires an admitted owner and OCR span")
        if (self.ownership.status == "resolved") != (self.owner_tex_index is not None):
            raise ValueError("resolved proof ownership requires its TeX owner index")


@dataclass(frozen=True, slots=True)
class ReconciliationResult:
    """The final union and the decisions that produced it."""

    statements: tuple[ReconciledStatementPayload, ...]
    statement_text_origins: tuple[StatementTextOrigin, ...]
    tex_to_final_index: tuple[tuple[int, int], ...]
    statement_decisions: tuple[StatementDecision, ...]
    fidelity_decisions: tuple[StatementFidelityDecision, ...]
    proof_decisions: tuple[ProofDecision, ...]
    diagnostics: tuple[str, ...] = field(default_factory=tuple)
    statement_locations: tuple[tuple[int, CanonicalStatementLocation], ...] = field(
        default_factory=tuple,
        repr=False,
        compare=False,
    )
    schema_version: int = RECONCILIATION_SCHEMA_VERSION
    policy_version: str = RECONCILIATION_POLICY_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != RECONCILIATION_SCHEMA_VERSION:
            raise ValueError("unsupported reconciliation schema version")
        for index, statement in enumerate(self.statements):
            if statement.get("index") != index:
                raise ValueError("final statement union has non-contiguous indices")
            text = statement.get("statement")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("final statement union contains invalid text")
            if statement.get("system_number") != str(index + 1):
                raise ValueError(
                    "final statement union has inconsistent system numbers"
                )
        if len(self.statement_text_origins) != len(self.statements) or any(
            origin not in {"llm", "ocr", "tex"}
            for origin in self.statement_text_origins
        ):
            raise ValueError(
                "final statement text origins must cover the union exactly once"
            )
        if tuple(row.tex_index for row in self.statement_decisions) != tuple(
            range(len(self.statement_decisions))
        ):
            raise ValueError("statement decisions must use contiguous TeX indices")
        if len({row.tex_id for row in self.statement_decisions}) != len(
            self.statement_decisions
        ):
            raise ValueError("statement decision TeX identities must be unique")
        matched_llm_indices: list[int] = []
        for row in self.statement_decisions:
            if row.decision == "matched":
                if row.final_index is None or row.llm_index is None:
                    raise ValueError("matched statement requires LLM and final indices")
                matched_llm_indices.append(row.llm_index)
            elif row.decision == "recovered":
                if row.llm_index is not None or row.markdown_start_offset is None:
                    raise ValueError(
                        "recovered statement requires only a canonical OCR span"
                    )
                if row.final_index is not None and (
                    row.final_index >= len(self.statement_text_origins)
                    or self.statement_text_origins[row.final_index] != "ocr"
                ):
                    raise ValueError("recovered statement text must have OCR origin")
            elif row.final_index is not None or row.llm_index is not None:
                raise ValueError("abstained statement cannot have LLM or final indices")
        if len(matched_llm_indices) != len(set(matched_llm_indices)):
            raise ValueError("matched statement decisions must be one-to-one")
        matched_by_tex = {
            row.tex_index: row
            for row in self.statement_decisions
            if row.decision == "matched"
        }
        fidelity_by_tex = {row.tex_index: row for row in self.fidelity_decisions}
        if len(fidelity_by_tex) != len(self.fidelity_decisions):
            raise ValueError("fidelity decisions must have unique TeX identities")
        if set(fidelity_by_tex) != set(matched_by_tex):
            raise ValueError("fidelity decisions must cover every matched identity")
        for tex_index, fidelity in fidelity_by_tex.items():
            identity = matched_by_tex[tex_index]
            if (
                fidelity.tex_id != identity.tex_id
                or fidelity.llm_index != identity.llm_index
                or fidelity.final_index != identity.final_index
            ):
                raise ValueError("fidelity decision disagrees with matched identity")
            assert fidelity.final_index is not None
            if fidelity.final_index >= len(self.statement_text_origins) or (
                self.statement_text_origins[fidelity.final_index]
                != fidelity.final_text_origin
            ):
                raise ValueError(
                    "fidelity decision disagrees with final statement origin"
                )
        if any(
            isinstance(index, bool) or not isinstance(index, int) or index < 0
            for pair in self.tex_to_final_index
            for index in pair
        ):
            raise ValueError("TeX mapping indices must be non-negative integers")
        mapping = dict(self.tex_to_final_index)
        if len(mapping) != len(self.tex_to_final_index):
            raise ValueError("TeX mapping keys must be unique")
        if tuple(mapping) != tuple(sorted(mapping)):
            raise ValueError("TeX mapping keys must be sorted")
        if len(set(mapping.values())) != len(mapping):
            raise ValueError("TeX mapping must be one-to-one")
        expected = {
            row.tex_index: row.final_index
            for row in self.statement_decisions
            if row.final_index is not None
        }
        if mapping != expected:
            raise ValueError("TeX mapping disagrees with statement decisions")
        if any(
            index < 0 or index >= len(self.statements) for index in mapping.values()
        ):
            raise ValueError("TeX mapping contains an invalid final index")
        if len({row.proof_id for row in self.proof_decisions}) != len(
            self.proof_decisions
        ):
            raise ValueError("proof decision identities must be unique")
        location_indices = tuple(index for index, _ in self.statement_locations)
        if location_indices != tuple(sorted(set(location_indices))):
            raise ValueError("canonical statement locations must have unique indices")
        if any(
            index < 0 or index >= len(self.statements) for index in location_indices
        ):
            raise ValueError("canonical statement location index is outside the union")
        for proof in self.proof_decisions:
            if (proof.owner_tex_id is None) != (proof.owner_tex_index is None):
                raise ValueError(
                    "proof owner identity and index must be present together"
                )
            if proof.owner_tex_index is not None and not (
                0 <= proof.owner_tex_index < len(self.statement_decisions)
            ):
                raise ValueError("proof decision contains an invalid owner index")
            if proof.owner_tex_index is not None:
                owner = self.statement_decisions[proof.owner_tex_index]
                if owner.tex_id != proof.owner_tex_id:
                    raise ValueError(
                        "proof owner identity disagrees with statement decision"
                    )
                if proof.owner_final_index != mapping.get(proof.owner_tex_index):
                    raise ValueError(
                        "proof owner final index disagrees with TeX mapping"
                    )
            if proof.owner_final_index is not None and not (
                0 <= proof.owner_final_index < len(self.statements)
            ):
                raise ValueError("proof decision contains an invalid owner final index")
            if proof.accepted and proof.owner_final_index is None:
                raise ValueError("accepted proof requires a mapped owner")
            if proof.decision == "attached" and (
                proof.markdown_start_offset is None or proof.markdown_end_offset is None
            ):
                raise ValueError("attached proof requires a canonical OCR span")
        accepted_owner_indices = [
            proof.owner_final_index
            for proof in self.proof_decisions
            if proof.accepted and proof.owner_final_index is not None
        ]
        if len(accepted_owner_indices) != len(set(accepted_owner_indices)):
            raise ValueError("a final statement can accept at most one TeX proof")

    def final_index_for_tex(self, tex_index: int) -> int | None:
        return dict(self.tex_to_final_index).get(tex_index)


__all__ = [
    "FIDELITY_ACTIONS_BY_OUTCOME",
    "FidelityAction",
    "FidelityOutcome",
    "ProofDecision",
    "ProofDecisionKind",
    "RECONCILIATION_POLICY_VERSION",
    "RECONCILIATION_SCHEMA_VERSION",
    "ReconciledStatementPayload",
    "ReconciliationPolicy",
    "ReconciliationResult",
    "StatementDecision",
    "StatementDecisionKind",
    "StatementFidelityDecision",
    "StatementTextOrigin",
]
