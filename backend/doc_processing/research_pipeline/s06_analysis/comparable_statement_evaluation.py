"""Comparable offline evaluation for production and shared-core challengers.

This module is research infrastructure.  It prepares each paper once, audits
unavailable LLM identities without discarding the paper, collects pair evidence
once, and gives every live policy the same ordered inputs and evidence facts.
Historical checkpoints may be scored separately, but cannot enter assignment.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal

from core.digests import canonical_json_bytes, sha256_hex

from doc_processing.matching.content import (
    STATEMENT_PREPARATION_VERSION,
    PreparedStatementContent,
)
from doc_processing.matching.statement_alignment import (
    DEFINITIVE_STATEMENT_ALIGNMENT_POLICY,
    STATEMENT_ALIGNMENT_ALGORITHM_VERSION,
    InputOrderContract,
    OrderedStatementRow,
)
from doc_processing.matching.statement_identity import (
    STATEMENT_PAIR_EVIDENCE_VERSION,
    StatementPairEvidence,
    collect_statement_pair_evidence,
)
from doc_processing.reconciliation.statement_linker import (
    STATEMENT_LINKER_VERSION,
    StatementLinkLlmRow,
    StatementLinkTexRow,
)
from doc_processing.research_pipeline.s06_analysis.exact_target_scoring import (
    ExactTargetCounts,
    ExactTargetTruth,
    PairedCounts,
    paired_exact_target_counts,
    rate,
    score_exact_targets,
    sum_exact_target_counts,
    sum_paired_counts,
    wilson_interval,
)
from doc_processing.research_pipeline.s06_analysis.production_statement_repair_replay import (
    ReplayLabel,
    ReplayPaper,
    tex_result_from_replay,
)
from doc_processing.research_pipeline.s06_analysis.statement_alignment_replay import (
    ReplayedStatementRow,
    align_statements_with_replayed_evidence,
    replayed_evidence_integrity,
    replayed_statement_rows,
)
from doc_processing.tex_source.rendered_text import (
    build_rendered_tex_matching_projection,
)


SCHEMA_VERSION = "comparable-statement-evaluation-v2"
PREPARED_PAPER_VERSION = "prepared-statement-paper-v1"
EVIDENCE_MANIFEST_VERSION = "statement-evidence-manifest-v2"
TRUTH_VERSION = "statement-exact-target-truth-v2"
SELECTED_ASSIGNMENT_MANIFEST_VERSION = "selected-statement-assignment-manifest-v1"

ComparisonLane = Literal["matcher_only", "regenerated_gold"]
PolicyOrigin = Literal["production_replay", "shared_core_challenger", "historical"]


def _canonical_bytes(value: object) -> bytes:
    return canonical_json_bytes(value, ensure_ascii=False)


def _digest(value: object) -> str:
    return sha256_hex(_canonical_bytes(value))


def _content_payload(
    row: StatementLinkTexRow | StatementLinkLlmRow,
) -> dict[str, object]:
    content = row.content
    return {
        "preparation_version": STATEMENT_PREPARATION_VERSION,
        "text": content.text,
        "tokens": list(content.tokens),
        "lossy_commands": list(content.lossy_commands),
        "unknown_commands": list(content.unknown_commands),
    }


@dataclass(frozen=True, slots=True)
class UnavailableCandidateIdentity:
    """One malformed LLM slot retained as an audited unavailable identity."""

    stable_id: str
    sequence_index: int
    reason: str
    raw_payload_sha256: str

    def __post_init__(self) -> None:
        if not self.stable_id or self.stable_id.strip() != self.stable_id:
            raise ValueError("unavailable candidate requires a stable identity")
        if (
            isinstance(self.sequence_index, bool)
            or not isinstance(self.sequence_index, int)
            or self.sequence_index < 0
        ):
            raise ValueError(
                "unavailable candidate sequence index must be non-negative"
            )
        if not self.reason:
            raise ValueError("unavailable candidate requires an audit reason")
        if len(self.raw_payload_sha256) != 64:
            raise ValueError("unavailable candidate requires a SHA-256 payload hash")

    @classmethod
    def from_raw(
        cls,
        *,
        stable_id: str,
        sequence_index: int,
        reason: str,
        raw_payload: object,
    ) -> UnavailableCandidateIdentity:
        return cls(stable_id, sequence_index, reason, _digest(raw_payload))

    def to_payload(self) -> dict[str, object]:
        return {
            "stable_id": self.stable_id,
            "sequence_index": self.sequence_index,
            "reason": self.reason,
            "raw_payload_sha256": self.raw_payload_sha256,
        }


@dataclass(frozen=True, slots=True)
class PaperOrderDisposition:
    """Explicit order-confidence facts; absence of a flag is not inferred."""

    ambiguous_root: bool = False
    fragment_fallback: bool = False
    unresolved_include: bool = False
    unreliable_llm_part_order: bool = False

    def __post_init__(self) -> None:
        for name in (
            "ambiguous_root",
            "fragment_fallback",
            "unresolved_include",
            "unreliable_llm_part_order",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"order disposition {name} must be boolean")

    def to_payload(self, *, crossing_unique_exact_anchors: bool) -> dict[str, object]:
        reasons = [
            name
            for name, active in (
                ("ambiguous_root", self.ambiguous_root),
                ("fragment_fallback", self.fragment_fallback),
                ("unresolved_include", self.unresolved_include),
                ("crossing_unique_exact_anchors", crossing_unique_exact_anchors),
                ("unreliable_llm_part_order", self.unreliable_llm_part_order),
            )
            if active
        ]
        return {
            "confidence": "qualified" if reasons else "canonical",
            "reasons": reasons,
            "ambiguous_root": self.ambiguous_root,
            "fragment_fallback": self.fragment_fallback,
            "unresolved_include": self.unresolved_include,
            "crossing_unique_exact_anchors": crossing_unique_exact_anchors,
            "unreliable_llm_part_order": self.unreliable_llm_part_order,
        }

    @property
    def matcher_contract(self) -> InputOrderContract:
        """Translate preparation provenance into the canonical matcher contract."""

        if any(
            (
                self.ambiguous_root,
                self.fragment_fallback,
                self.unresolved_include,
                self.unreliable_llm_part_order,
            )
        ):
            return "untrusted"
        return "trusted"


@dataclass(frozen=True, slots=True)
class PreparedPaper:
    """One immutable production-prepared paper shared by every live policy."""

    paper_id: str
    tex_rows: tuple[StatementLinkTexRow, ...]
    candidate_rows: tuple[StatementLinkLlmRow, ...]
    source_input_hashes: tuple[tuple[str, str], ...]
    unavailable_candidates: tuple[UnavailableCandidateIdentity, ...] = ()
    candidate_file_count: int = 1
    order: PaperOrderDisposition = PaperOrderDisposition()
    version: str = PREPARED_PAPER_VERSION

    def __post_init__(self) -> None:
        if self.version != PREPARED_PAPER_VERSION:
            raise ValueError("unsupported prepared-paper version")
        if not self.paper_id or self.paper_id.strip() != self.paper_id:
            raise ValueError("prepared paper requires a stable paper identity")
        if self.candidate_file_count < 0:
            raise ValueError("candidate file count must be non-negative")
        tex_ids = [row.tex_id for row in self.tex_rows]
        candidate_ids = [row.llm_stable_id for row in self.candidate_rows]
        unavailable_ids = [row.stable_id for row in self.unavailable_candidates]
        if len(tex_ids) != len(set(tex_ids)):
            raise ValueError("prepared paper repeats a TeX identity")
        if len(candidate_ids + unavailable_ids) != len(
            set(candidate_ids + unavailable_ids)
        ):
            raise ValueError("prepared paper repeats an LLM identity")
        tex_positions = [
            self._tex_position(row, index) for index, row in enumerate(self.tex_rows)
        ]
        candidate_positions = [
            self._candidate_position(row, index)
            for index, row in enumerate(self.candidate_rows)
        ] + [row.sequence_index for row in self.unavailable_candidates]
        if len(tex_positions) != len(set(tex_positions)):
            raise ValueError("prepared paper repeats a TeX sequence index")
        if len(candidate_positions) != len(set(candidate_positions)):
            raise ValueError("prepared paper repeats an LLM sequence index")
        if list(self.source_input_hashes) != sorted(self.source_input_hashes):
            raise ValueError("source input hashes must be sorted by stable path")
        if len({path for path, _ in self.source_input_hashes}) != len(
            self.source_input_hashes
        ):
            raise ValueError("source input hashes repeat a path")
        if any(len(value) != 64 for _, value in self.source_input_hashes):
            raise ValueError("source inputs require SHA-256 hashes")

    @staticmethod
    def _tex_position(row: StatementLinkTexRow, fallback: int) -> int:
        return row.sequence_index if row.sequence_index is not None else fallback

    @staticmethod
    def _candidate_position(row: StatementLinkLlmRow, fallback: int) -> int:
        return row.sequence_index if row.sequence_index is not None else fallback

    def source_rows(self) -> tuple[OrderedStatementRow, ...]:
        return tuple(
            OrderedStatementRow(
                stable_id=row.tex_id,
                sequence_index=self._tex_position(row, index),
                content=row.content,
                command_content=row.command_content,
                raw_command_content=row.raw_command_content,
            )
            for index, row in enumerate(self.tex_rows)
        )

    def llm_rows(self) -> tuple[OrderedStatementRow, ...]:
        return tuple(
            OrderedStatementRow(
                stable_id=row.llm_stable_id,
                sequence_index=self._candidate_position(row, index),
                content=row.content,
            )
            for index, row in enumerate(self.candidate_rows)
        )

    def ordered_input_payload(self) -> dict[str, object]:
        return {
            "version": self.version,
            "paper_id": self.paper_id,
            "source_input_hashes": [list(row) for row in self.source_input_hashes],
            "tex_rows": [
                {
                    "tex_id": row.tex_id,
                    "sequence_index": self._tex_position(row, index),
                    "content": _content_payload(row),
                }
                for index, row in enumerate(self.tex_rows)
            ],
            "candidate_rows": [
                {
                    "llm_stable_id": row.llm_stable_id,
                    "sequence_index": self._candidate_position(row, index),
                    "content": _content_payload(row),
                }
                for index, row in enumerate(self.candidate_rows)
            ],
            "unavailable_candidates": [
                row.to_payload() for row in self.unavailable_candidates
            ],
            "candidate_file_count": self.candidate_file_count,
            "input_order": self.order.to_payload(crossing_unique_exact_anchors=False),
        }

    @property
    def ordered_input_sha256(self) -> str:
        return _digest(self.ordered_input_payload())


def prepare_candidate_payloads(
    payloads: Sequence[Mapping[str, object]],
) -> tuple[tuple[StatementLinkLlmRow, ...], tuple[UnavailableCandidateIdentity, ...]]:
    """Apply one best-effort malformed-row policy without dropping the paper."""

    available: list[StatementLinkLlmRow] = []
    unavailable: list[UnavailableCandidateIdentity] = []
    for fallback_index, payload in enumerate(payloads):
        raw_id = payload.get("stable_id")
        stable_id = (
            raw_id
            if isinstance(raw_id, str) and raw_id.strip() == raw_id and raw_id
            else f"unavailable:{fallback_index}"
        )
        raw_sequence = payload.get("sequence_index", fallback_index)
        sequence_index = (
            raw_sequence
            if isinstance(raw_sequence, int)
            and not isinstance(raw_sequence, bool)
            and raw_sequence >= 0
            else fallback_index
        )
        statement = payload.get("statement")
        reasons: list[str] = []
        if stable_id.startswith("unavailable:"):
            reasons.append("stable_id_unavailable")
        if sequence_index != raw_sequence:
            reasons.append("sequence_index_invalid")
        if not isinstance(statement, str) or not statement.strip():
            reasons.append("statement_is_not_a_nonblank_string")
        if reasons:
            unavailable.append(
                UnavailableCandidateIdentity.from_raw(
                    stable_id=stable_id,
                    sequence_index=sequence_index,
                    reason="+".join(reasons),
                    raw_payload=dict(payload),
                )
            )
            continue
        available.append(
            StatementLinkLlmRow(
                llm_stable_id=stable_id,
                content=PreparedStatementContent.from_text(statement),
                sequence_index=sequence_index,
            )
        )
    return tuple(available), tuple(unavailable)


def replay_paper_input_payload(paper: ReplayPaper) -> dict[str, object]:
    """Serialize the replay identity owned by its canonical preparation adapter."""

    return {
        "paper_id": paper.paper_id,
        "tex": [
            {
                "tex_id": row.tex_id,
                "type": row.statement.canonical_type,
                "raw_tex": row.statement.raw_tex,
                "source_order": row.statement.source_order,
                "document_position": (
                    {
                        "segment_order": row.statement.document_position.segment_order,
                        "char_offset": row.statement.document_position.char_offset,
                        "source_occurrence": row.statement.document_position.source_occurrence,
                    }
                    if row.statement.document_position is not None
                    else None
                ),
                "display_status": row.display_projection.status,
                "display_markdown": row.display_projection.markdown,
            }
            for row in paper.tex_rows
        ],
        "llm": [
            {
                "stable_id": row.llm_stable_id,
                "index": row.payload.index,
                "part_file": row.payload.part_file,
                "type": row.payload.type,
                "statement": row.payload.statement,
            }
            for row in paper.llm_rows
        ],
    }


def prepare_replay_paper(paper: ReplayPaper) -> PreparedPaper:
    """Apply canonical production statement preparation to replay evidence."""

    tex_result = tex_result_from_replay(paper)
    matching_projection = build_rendered_tex_matching_projection(tex_result)
    display_by_id = {row.tex_id: row.display_projection for row in paper.tex_rows}
    tex_rows: list[StatementLinkTexRow] = []
    for sequence_index, statement in enumerate(tex_result.statements):
        content = PreparedStatementContent.from_text(
            matching_projection.statement_text(statement)
        )
        display = display_by_id[statement.tex_id]
        command_content = (
            PreparedStatementContent.from_text(display.markdown)
            if display.status in {"rendered", "best_effort"}
            and display.markdown is not None
            else content
        )
        tex_rows.append(
            StatementLinkTexRow(
                tex_id=statement.tex_id,
                content=content,
                command_content=command_content,
                raw_command_content=PreparedStatementContent.from_text(
                    statement.raw_tex
                ),
                sequence_index=sequence_index,
            )
        )
    candidate_rows = tuple(
        StatementLinkLlmRow(
            llm_stable_id=row.llm_stable_id,
            content=PreparedStatementContent.from_text(row.payload.statement),
            sequence_index=row.payload.index,
        )
        for row in paper.llm_rows
    )
    return PreparedPaper(
        paper_id=paper.paper_id,
        tex_rows=tuple(tex_rows),
        candidate_rows=candidate_rows,
        source_input_hashes=(
            ("canonical-production-replay", _digest(replay_paper_input_payload(paper))),
        ),
        candidate_file_count=len({row.payload.part_file for row in paper.llm_rows}),
        order=PaperOrderDisposition(
            fragment_fallback=any(
                row.statement.document_position is None for row in paper.tex_rows
            )
        ),
    )


def truth_records_from_replay(
    papers: Sequence[ReplayPaper], labels: Sequence[ReplayLabel]
) -> tuple[StatementTruth, ...]:
    """Convert complete replay labels into canonical exact-target truth records."""

    split_by_paper = {paper.paper_id: paper.split for paper in papers}
    return tuple(
        sorted(
            (
                StatementTruth(
                    paper_id=label.paper_id,
                    tex_id=label.tex_id,
                    exact_candidate_id=label.expected_llm_stable_id,
                    candidate_search_exhaustive=True,
                    strata=(split_by_paper[label.paper_id],),
                )
                for label in labels
                if label.review_status == "complete"
            ),
            key=lambda row: row.key,
        )
    )


@dataclass(frozen=True, slots=True)
class EvidenceManifest:
    """Complete policy-free pair evidence for one prepared candidate universe."""

    paper_id: str
    ordered_input_sha256: str
    source_manifest: tuple[ReplayedStatementRow, ...]
    candidate_manifest: tuple[ReplayedStatementRow, ...]
    records: tuple[tuple[str, str, StatementPairEvidence], ...]
    evidence_integrity: tuple[tuple[str, str, str], ...]
    version: str = EVIDENCE_MANIFEST_VERSION
    _by_pair: Mapping[tuple[str, str], StatementPairEvidence] = field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if self.version != EVIDENCE_MANIFEST_VERSION:
            raise ValueError("unsupported evidence-manifest version")
        keys = [(source, candidate) for source, candidate, _ in self.records]
        if keys != sorted(keys) or len(keys) != len(set(keys)):
            raise ValueError("evidence records must have unique sorted pair identities")
        if any(
            not isinstance(evidence, StatementPairEvidence)
            for *_, evidence in self.records
        ):
            raise TypeError("evidence manifest requires typed pair evidence")
        integrity_keys = [
            (source, candidate)
            for source, candidate, _digest_value in self.evidence_integrity
        ]
        if integrity_keys != keys or any(
            len(digest) != 64 for *_, digest in self.evidence_integrity
        ):
            raise ValueError("evidence integrity must cover the sorted pair universe")
        object.__setattr__(
            self,
            "_by_pair",
            MappingProxyType(
                {
                    (source, candidate): evidence
                    for source, candidate, evidence in self.records
                }
            ),
        )

    @property
    def by_pair(self) -> Mapping[tuple[str, str], StatementPairEvidence]:
        return self._by_pair

    def to_payload(self) -> dict[str, object]:
        integrity_by_pair = {
            (source, candidate): digest
            for source, candidate, digest in self.evidence_integrity
        }
        return {
            "version": self.version,
            "paper_id": self.paper_id,
            "ordered_input_sha256": self.ordered_input_sha256,
            "preparation_version": STATEMENT_PREPARATION_VERSION,
            "evidence_version": STATEMENT_PAIR_EVIDENCE_VERSION,
            "source_manifest": [row.to_payload() for row in self.source_manifest],
            "candidate_manifest": [row.to_payload() for row in self.candidate_manifest],
            "records": [
                {
                    "source_id": source,
                    "candidate_id": candidate,
                    "evidence": evidence.to_payload(),
                    "integrity_sha256": integrity_by_pair[(source, candidate)],
                }
                for source, candidate, evidence in self.records
            ],
        }

    @property
    def sha256(self) -> str:
        return _digest(self.to_payload())


def build_evidence_manifest(paper: PreparedPaper) -> EvidenceManifest:
    source_rows = paper.source_rows()
    candidate_rows = paper.llm_rows()
    source_manifest = replayed_statement_rows(source_rows)
    candidate_manifest = replayed_statement_rows(candidate_rows)
    records = tuple(
        sorted(
            (
                (
                    source.stable_id,
                    candidate.stable_id,
                    collect_statement_pair_evidence(
                        source.content,
                        candidate.content,
                        command_source=source.command_content,
                        raw_command_source=source.raw_command_content,
                    ),
                )
                for source in source_rows
                for candidate in candidate_rows
            ),
            key=lambda row: (row[0], row[1]),
        )
    )
    by_pair = {(source, candidate): evidence for source, candidate, evidence in records}
    return EvidenceManifest(
        paper_id=paper.paper_id,
        ordered_input_sha256=paper.ordered_input_sha256,
        source_manifest=source_manifest,
        candidate_manifest=candidate_manifest,
        records=records,
        evidence_integrity=replayed_evidence_integrity(
            source_manifest,
            candidate_manifest,
            by_pair,
        ),
    )


@dataclass(frozen=True, slots=True)
class PolicyRun:
    """Identity-only policy output with complete comparable provenance."""

    paper_id: str
    policy_id: str
    policy_digest: str
    origin: PolicyOrigin
    ordered_input_sha256: str
    evidence_manifest_sha256: str | None
    assignments: tuple[tuple[str, str | None], ...]
    selected_assignment_manifest_sha256: str
    order_disposition: Mapping[str, object]
    alignment_sha256: str | None = None
    _assignment_by_tex: Mapping[str, str | None] = field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        tex_ids = [tex_id for tex_id, _ in self.assignments]
        if tex_ids != sorted(tex_ids) or len(tex_ids) != len(set(tex_ids)):
            raise ValueError("policy assignments must be unique and sorted by TeX ID")
        if self.selected_assignment_manifest_sha256 != _digest(
            selected_assignment_manifest_payload(self.assignments)
        ):
            raise ValueError("selected assignment manifest hash is inconsistent")
        object.__setattr__(
            self,
            "_assignment_by_tex",
            MappingProxyType(dict(self.assignments)),
        )

    @property
    def assignment_by_tex(self) -> Mapping[str, str | None]:
        return self._assignment_by_tex


def selected_assignment_manifest_payload(
    assignments: Sequence[tuple[str, str | None]],
) -> list[list[str | None]]:
    """Serialize the separately versioned selected-assignment hash contract."""

    return [[tex_id, candidate_id] for tex_id, candidate_id in assignments]


def selected_assignment_manifest_sha256(
    assignments: Sequence[tuple[str, str | None]],
) -> str:
    return _digest(selected_assignment_manifest_payload(assignments))


def _assignments_from_alignment(
    paper: PreparedPaper,
    selected_edges: Sequence[Any],
) -> tuple[tuple[str, str | None], ...]:
    selected = {edge.source_id: edge.candidate_id for edge in selected_edges}
    return tuple(
        sorted((row.tex_id, selected.get(row.tex_id)) for row in paper.tex_rows)
    )


def run_shared_core_policy(
    paper: PreparedPaper,
    manifest: EvidenceManifest,
    *,
    origin: Literal["production_replay", "shared_core_challenger"],
) -> PolicyRun:
    """Run the definitive matcher from immutable prepared rows and evidence."""

    if origin not in {"production_replay", "shared_core_challenger"}:
        raise ValueError("historical assignments cannot seed a live shared-core run")
    if manifest.paper_id != paper.paper_id or (
        manifest.ordered_input_sha256 != paper.ordered_input_sha256
    ):
        raise ValueError("evidence manifest does not match prepared ordered inputs")
    alignment = align_statements_with_replayed_evidence(
        paper.source_rows(),
        paper.llm_rows(),
        order_contract=paper.order.matcher_contract,
        source_manifest=manifest.source_manifest,
        candidate_manifest=manifest.candidate_manifest,
        evidence_by_pair=manifest.by_pair,
        evidence_integrity=manifest.evidence_integrity,
    )
    assignments = _assignments_from_alignment(paper, alignment.selected_edges)
    order = paper.order.to_payload(
        crossing_unique_exact_anchors=(
            alignment.statistics.crossing_unique_exact_edge_count > 0
        )
    )
    return PolicyRun(
        paper_id=paper.paper_id,
        policy_id=DEFINITIVE_STATEMENT_ALIGNMENT_POLICY.policy_id,
        policy_digest=DEFINITIVE_STATEMENT_ALIGNMENT_POLICY.digest,
        origin=origin,
        ordered_input_sha256=paper.ordered_input_sha256,
        evidence_manifest_sha256=manifest.sha256,
        assignments=assignments,
        selected_assignment_manifest_sha256=selected_assignment_manifest_sha256(
            assignments
        ),
        order_disposition=order,
        alignment_sha256=alignment.digest,
    )


def run_production_replay(
    paper: PreparedPaper,
    manifest: EvidenceManifest,
) -> PolicyRun:
    """Replay precomputed evidence through the selected assignment core."""

    return run_shared_core_policy(
        paper,
        manifest,
        origin="production_replay",
    )


def assert_comparable_inputs(
    baseline: PolicyRun,
    challenger: PolicyRun,
    *,
    lane: ComparisonLane,
) -> dict[str, object]:
    same_ordered_inputs = (
        baseline.ordered_input_sha256 == challenger.ordered_input_sha256
    )
    same_evidence = (
        baseline.evidence_manifest_sha256 == challenger.evidence_manifest_sha256
    )
    if lane == "matcher_only" and (not same_ordered_inputs or not same_evidence):
        raise ValueError(
            "matcher-only comparison requires identical ordered inputs and evidence manifest"
        )
    return {
        "lane": lane,
        "same_ordered_inputs": same_ordered_inputs,
        "same_evidence_manifest": same_evidence,
        "input_change_expected": lane == "regenerated_gold",
    }


@dataclass(frozen=True, slots=True)
class StatementTruth:
    """One reviewed truth record for one stable TeX statement identity."""

    paper_id: str
    tex_id: str
    exact_candidate_id: str | None
    candidate_search_exhaustive: bool
    strata: tuple[str, ...] = ()
    version: str = TRUTH_VERSION

    def __post_init__(self) -> None:
        if self.version != TRUTH_VERSION:
            raise ValueError("unsupported statement truth version")
        if not self.paper_id or not self.tex_id:
            raise ValueError("statement truth requires stable paper and TeX identities")
        if not isinstance(self.candidate_search_exhaustive, bool):
            raise TypeError("candidate-search review flag must be boolean")
        if self.exact_candidate_id is not None and not self.exact_candidate_id:
            raise ValueError("exact candidate identity cannot be blank")
        if tuple(sorted(set(self.strata))) != self.strata:
            raise ValueError("truth strata must be unique and sorted")

    @property
    def key(self) -> tuple[str, str]:
        return (self.paper_id, self.tex_id)

    def to_payload(self) -> dict[str, object]:
        return {
            "version": self.version,
            "paper_id": self.paper_id,
            "tex_id": self.tex_id,
            "exact_candidate_id": self.exact_candidate_id,
            "candidate_search_exhaustive": self.candidate_search_exhaustive,
            "strata": list(self.strata),
        }


def truth_records_from_rows(
    rows: Iterable[Mapping[str, object]],
) -> tuple[StatementTruth, ...]:
    """Load reviewed truth rows; blank labels remain unreviewed, never negative."""

    records: list[StatementTruth] = []
    for row in rows:
        label = row.get("label")
        if not isinstance(label, str) or not label.strip():
            continue
        if label not in {"correct_match", "no_exact_candidate"}:
            raise ValueError(f"unsupported statement truth label: {label!r}")
        paper_id = row.get("paper_id")
        tex_id = row.get("tex_id")
        if not isinstance(paper_id, str) or not paper_id:
            raise ValueError("truth row requires paper_id")
        if not isinstance(tex_id, str) or not tex_id:
            raise ValueError("truth row requires tex_id")
        candidate = row.get("exact_candidate_id")
        if label == "correct_match" and (
            not isinstance(candidate, str) or not candidate
        ):
            raise ValueError("correct_match truth requires exact_candidate_id")
        if label == "no_exact_candidate":
            candidate = None
        exhaustive = row.get("candidate_search_exhaustive", False)
        if not isinstance(exhaustive, bool):
            raise ValueError("candidate_search_exhaustive must be boolean")
        raw_stratum = row.get("stratum")
        strata = (raw_stratum,) if isinstance(raw_stratum, str) and raw_stratum else ()
        records.append(
            StatementTruth(
                paper_id=paper_id,
                tex_id=tex_id,
                exact_candidate_id=candidate if isinstance(candidate, str) else None,
                candidate_search_exhaustive=exhaustive,
                strata=strata,
            )
        )
    return collapse_truth_records(records)


def collapse_truth_records(
    records: Iterable[StatementTruth],
) -> tuple[StatementTruth, ...]:
    """Collapse duplicate review rows and reject conflicting exact targets."""

    by_key: dict[tuple[str, str], list[StatementTruth]] = defaultdict(list)
    for record in records:
        by_key[record.key].append(record)
    collapsed: list[StatementTruth] = []
    for key, rows in sorted(by_key.items()):
        targets = {row.exact_candidate_id for row in rows if row.exact_candidate_id}
        if len(targets) > 1:
            raise ValueError(
                f"conflicting exact truth targets for {key}: {sorted(targets)}"
            )
        target = next(iter(targets), None)
        if target is not None and any(
            row.exact_candidate_id is None and row.candidate_search_exhaustive
            for row in rows
        ):
            raise ValueError(f"conflicting candidate-search truth for {key}")
        collapsed.append(
            StatementTruth(
                paper_id=key[0],
                tex_id=key[1],
                exact_candidate_id=target,
                candidate_search_exhaustive=any(
                    row.candidate_search_exhaustive for row in rows
                ),
                strata=tuple(sorted({item for row in rows for item in row.strata})),
            )
        )
    return tuple(collapsed)


def exact_target_counts_for_run(
    paper: PreparedPaper,
    run: PolicyRun,
    truths: Sequence[StatementTruth],
) -> ExactTargetCounts:
    """Adapt one prepared-paper run into the canonical exact-target scorer."""

    if (
        run.paper_id != paper.paper_id
        or run.ordered_input_sha256 != paper.ordered_input_sha256
    ):
        raise ValueError("policy run does not belong to prepared paper")
    truth_by_tex = {
        truth.tex_id: truth
        for truth in collapse_truth_records(truths)
        if truth.paper_id == paper.paper_id
    }
    unknown_truth = sorted(set(truth_by_tex) - {row.tex_id for row in paper.tex_rows})
    if unknown_truth:
        raise ValueError(f"truth records name unknown TeX identities: {unknown_truth}")
    canonical_truth = {
        tex_id: ExactTargetTruth(
            truth.exact_candidate_id, truth.candidate_search_exhaustive
        )
        for tex_id, truth in truth_by_tex.items()
    }
    return score_exact_targets(canonical_truth, run.assignment_by_tex)


def score_policy_run(
    paper: PreparedPaper,
    run: PolicyRun,
    truths: Sequence[StatementTruth],
    *,
    counts: ExactTargetCounts | None = None,
) -> dict[str, object]:
    """Render reviewed quality separately from corpus operating coverage."""

    collapsed = collapse_truth_records(truths)
    truth_by_tex = {
        truth.tex_id: truth for truth in collapsed if truth.paper_id == paper.paper_id
    }
    raw = counts or exact_target_counts_for_run(paper, run, collapsed)
    assignments = run.assignment_by_tex

    assigned_candidate_ids = {
        candidate_id
        for candidate_id in assignments.values()
        if candidate_id is not None
    }
    available_candidate_ids = {row.llm_stable_id for row in paper.candidate_rows}
    surplus_count = len(available_candidate_ids - assigned_candidate_ids)
    selected_count = len(assigned_candidate_ids)
    all_tex_reviewed_exhaustively = len(truth_by_tex) == len(paper.tex_rows) and all(
        truth.candidate_search_exhaustive for truth in truth_by_tex.values()
    )
    quality = raw.render()
    return {
        "paper_id": paper.paper_id,
        "policy_id": run.policy_id,
        "reviewed_coverage": {
            "reviewed_tex_count": raw.reviewed,
            "tex_statement_count": len(paper.tex_rows),
            "reviewed_tex_rate": rate(raw.reviewed, len(paper.tex_rows)),
            "exact_target_truth_count": raw.exact_target_truth,
            "exhaustive_no_target_truth_count": raw.exhaustive_no_target_truth,
            "candidate_search_exhaustive": all_tex_reviewed_exhaustively,
        },
        "exact_target_link_quality": quality,
        "end_to_end_tex_recall": {
            "value": rate(raw.true_positive, len(paper.tex_rows))
            if all_tex_reviewed_exhaustively
            else None,
            "denominator": len(paper.tex_rows)
            if all_tex_reviewed_exhaustively
            else None,
            "unavailable_reason": None
            if all_tex_reviewed_exhaustively
            else "candidate_search_truth_not_exhaustive_for_every_tex_statement",
        },
        "operating_coverage": {
            "selected_assignment_count": selected_count,
            "selected_assignment_rate": rate(selected_count, len(paper.tex_rows)),
            "candidate_count": len(paper.candidate_rows),
            "llm_surplus_unmatched_candidate_count": surplus_count,
            "llm_surplus_unmatched_candidate_rate": rate(
                surplus_count, len(paper.candidate_rows)
            ),
            "surplus_semantics": "operating_coverage_not_false_positives",
            "unavailable_candidate_count": len(paper.unavailable_candidates),
            "candidate_slot_count": (
                len(paper.candidate_rows) + len(paper.unavailable_candidates)
            ),
        },
    }


def _evidence_class(evidence: StatementPairEvidence | None) -> str:
    if evidence is None:
        return "unavailable"
    if evidence.exact_safe_equal:
        return "exact"
    if DEFINITIVE_STATEMENT_ALIGNMENT_POLICY.admission_gates[0].accepts(
        evidence.scores
    ):
        return "strong_full_body"
    if DEFINITIVE_STATEMENT_ALIGNMENT_POLICY.admission_gates[1].accepts(
        evidence.scores
    ):
        return "contained_or_partial"
    return "weak"


def compare_policy_runs(
    paper: PreparedPaper,
    baseline: PolicyRun,
    challenger: PolicyRun,
    truths: Sequence[StatementTruth],
    *,
    lane: ComparisonLane = "matcher_only",
    baseline_counts: ExactTargetCounts | None = None,
    challenger_counts: ExactTargetCounts | None = None,
) -> dict[str, object]:
    comparability = assert_comparable_inputs(baseline, challenger, lane=lane)
    truth_by_tex = {
        row.tex_id: row
        for row in collapse_truth_records(truths)
        if row.paper_id == paper.paper_id and row.exact_candidate_id is not None
    }
    canonical_truth = {
        tex_id: ExactTargetTruth(row.exact_candidate_id, True)
        for tex_id, row in truth_by_tex.items()
    }
    paired = paired_exact_target_counts(
        canonical_truth, baseline.assignment_by_tex, challenger.assignment_by_tex
    )
    reviewed_changes: list[dict[str, object]] = []
    for tex_id in sorted(
        set(baseline.assignment_by_tex) | set(challenger.assignment_by_tex)
    ):
        baseline_candidate = baseline.assignment_by_tex.get(tex_id)
        challenger_candidate = challenger.assignment_by_tex.get(tex_id)
        truth = truth_by_tex.get(tex_id)
        if truth is None:
            continue
        baseline_correct = baseline_candidate == truth.exact_candidate_id
        challenger_correct = challenger_candidate == truth.exact_candidate_id
        if baseline_candidate != challenger_candidate:
            reviewed_changes.append(
                {
                    "paper_id": paper.paper_id,
                    "tex_id": tex_id,
                    "production_candidate_id": baseline_candidate,
                    "challenger_candidate_id": challenger_candidate,
                    "human_reviewed": True,
                    "production_correct": baseline_correct,
                    "challenger_correct": challenger_correct,
                }
            )
    return {
        "comparability": comparability,
        "baseline": score_policy_run(paper, baseline, truths, counts=baseline_counts),
        "challenger": score_policy_run(
            paper, challenger, truths, counts=challenger_counts
        ),
        "paired_reviewed_assignments": {
            "both_correct": paired.both_correct,
            "production_only_correct": paired.baseline_only_correct,
            "challenger_only_correct": paired.challenger_only_correct,
            "neither_correct": paired.neither_correct,
            "missing_production_record_count": paired.missing_baseline_record,
            "missing_challenger_record_count": paired.missing_challenger_record,
            "challenger_net_correct": paired.challenger_net_correct,
            "reviewed_changes": reviewed_changes,
        },
    }


def build_disagreement_queue(
    papers: Sequence[PreparedPaper],
    baselines: Mapping[str, PolicyRun],
    challengers: Mapping[str, PolicyRun],
    manifests: Mapping[str, EvidenceManifest],
    *,
    max_per_stratum: int = 20,
    max_per_paper: int = 4,
) -> list[dict[str, object]]:
    """Build a deterministic blind, paper-stratified disagreement queue."""

    if max_per_stratum <= 0 or max_per_paper <= 0:
        raise ValueError("disagreement queue bounds must be positive")
    candidates: list[dict[str, object]] = []
    for paper in sorted(papers, key=lambda row: row.paper_id):
        baseline = baselines[paper.paper_id]
        challenger = challengers[paper.paper_id]
        assert_comparable_inputs(baseline, challenger, lane="matcher_only")
        evidence = manifests[paper.paper_id].by_pair
        source_exact_counts = Counter(
            row.content.exact_key for row in paper.tex_rows if row.content.exact_key
        )
        candidate_exact_counts = Counter(
            row.content.exact_key
            for row in paper.candidate_rows
            if row.content.exact_key
        )
        tex_by_id = {row.tex_id: row for row in paper.tex_rows}
        candidate_by_id = {row.llm_stable_id: row for row in paper.candidate_rows}
        for tex_id in sorted(baseline.assignment_by_tex):
            current = baseline.assignment_by_tex[tex_id]
            proposed = challenger.assignment_by_tex[tex_id]
            if current == proposed:
                continue
            direction = (
                "production_only"
                if current is not None and proposed is None
                else "challenger_only"
                if current is None and proposed is not None
                else "changed_candidate"
            )
            selected_candidate = proposed or current
            pair = (
                evidence.get((tex_id, selected_candidate))
                if selected_candidate is not None
                else None
            )
            source = tex_by_id[tex_id]
            selected_row = candidate_by_id.get(selected_candidate or "")
            duplicate_or_tied = bool(
                source.content.exact_key
                and (
                    source_exact_counts[source.content.exact_key] > 1
                    or candidate_exact_counts[source.content.exact_key] > 1
                )
            )
            evidence_class = _evidence_class(pair)
            command_class = (
                "command_conflicted"
                if pair is not None and pair.command_evidence.conflicting
                else "command_safe_or_unavailable"
            )
            layout = "multi_file" if paper.candidate_file_count > 1 else "single_file"
            body_class = (
                "duplicate_or_tied_body" if duplicate_or_tied else "unique_body"
            )
            recovery_class = (
                "strong_residual_candidate"
                if direction == "challenger_only"
                and evidence_class in {"exact", "strong_full_body"}
                else "weak_or_contained_suggestion"
                if evidence_class in {"weak", "contained_or_partial"}
                else "ordinary_disagreement"
            )
            stratum = "|".join(
                (direction, layout, recovery_class, body_class, command_class)
            )
            case_id = _digest(
                {
                    "paper_id": paper.paper_id,
                    "tex_id": tex_id,
                    "direction": direction,
                    "production_candidate_id": current,
                    "challenger_candidate_id": proposed,
                }
            )[:20]
            candidates.append(
                {
                    "case_id": case_id,
                    "paper_id": paper.paper_id,
                    "tex_id": tex_id,
                    "direction": direction,
                    "stratum": stratum,
                    "layout": layout,
                    "evidence_class": evidence_class,
                    "body_class": body_class,
                    "command_class": command_class,
                    "production_candidate_id": current,
                    "challenger_candidate_id": proposed,
                    "candidate_part_file": (
                        selected_row.llm_stable_id.split("#", 1)[0]
                        if selected_row is not None
                        else None
                    ),
                    "blind": True,
                }
            )

    selected: list[dict[str, object]] = []
    per_stratum: Counter[str] = Counter()
    per_paper: Counter[str] = Counter()
    for row in sorted(
        candidates, key=lambda item: (str(item["stratum"]), str(item["case_id"]))
    ):
        stratum = str(row["stratum"])
        paper_id = str(row["paper_id"])
        if (
            per_stratum[stratum] >= max_per_stratum
            or per_paper[paper_id] >= max_per_paper
        ):
            continue
        selected.append(row)
        per_stratum[stratum] += 1
        per_paper[paper_id] += 1
    return selected


def build_comparison_report(
    paper: PreparedPaper,
    manifest: EvidenceManifest,
    baseline: PolicyRun,
    challenger: PolicyRun,
    truths: Sequence[StatementTruth],
    *,
    lane: ComparisonLane = "matcher_only",
    baseline_counts: ExactTargetCounts | None = None,
    challenger_counts: ExactTargetCounts | None = None,
) -> dict[str, object]:
    """Return deterministic machine output; generation time is caller metadata."""

    collapsed_truths = collapse_truth_records(truths)
    comparison = compare_policy_runs(
        paper,
        baseline,
        challenger,
        collapsed_truths,
        lane=lane,
        baseline_counts=baseline_counts,
        challenger_counts=challenger_counts,
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "paper_id": paper.paper_id,
        "provenance": {
            "source_inputs_sha256": _digest(
                [list(row) for row in paper.source_input_hashes]
            ),
            "prepared_rows_sha256": paper.ordered_input_sha256,
            "ordered_gold_candidate_payload_sha256": paper.ordered_input_sha256,
            "labels_sha256": _digest([row.to_payload() for row in collapsed_truths]),
            "preparation_version": STATEMENT_PREPARATION_VERSION,
            "evidence_version": STATEMENT_PAIR_EVIDENCE_VERSION,
            "evidence_manifest_version": manifest.version,
            "evidence_manifest_sha256": manifest.sha256,
            "alignment_algorithm_version": STATEMENT_ALIGNMENT_ALGORITHM_VERSION,
            "production_linker_version": STATEMENT_LINKER_VERSION,
            "production_policy": DEFINITIVE_STATEMENT_ALIGNMENT_POLICY.to_payload(),
            "production_policy_sha256": baseline.policy_digest,
            "challenger_policy_sha256": challenger.policy_digest,
            "production_selected_assignment_manifest_sha256": (
                baseline.selected_assignment_manifest_sha256
            ),
            "challenger_selected_assignment_manifest_sha256": (
                challenger.selected_assignment_manifest_sha256
            ),
            "selected_assignment_manifest_version": (
                SELECTED_ASSIGNMENT_MANIFEST_VERSION
            ),
        },
        "order_confidence": {
            "production": dict(baseline.order_disposition),
            "challenger": dict(challenger.order_disposition),
        },
        "paper_level_results": comparison,
        "interpretation_limits": [
            "corpus operating coverage is not human-reviewed precision or recall",
            "unassigned LLM surplus is reported separately and is not a false positive",
            "end-to-end TeX recall is unavailable without exhaustive candidate-search review",
            "historical checkpoints are comparison-only and cannot seed live assignment",
        ],
    }


def report_bytes(report: Mapping[str, object]) -> bytes:
    """Serialize deterministically, excluding an optional generation timestamp."""

    stable = dict(report)
    stable.pop("generated_at_utc", None)
    return _canonical_bytes(stable) + b"\n"


__all__ = [
    "EVIDENCE_MANIFEST_VERSION",
    "EvidenceManifest",
    "ExactTargetCounts",
    "ExactTargetTruth",
    "PairedCounts",
    "PREPARED_PAPER_VERSION",
    "PaperOrderDisposition",
    "PolicyRun",
    "PreparedPaper",
    "SCHEMA_VERSION",
    "SELECTED_ASSIGNMENT_MANIFEST_VERSION",
    "StatementTruth",
    "TRUTH_VERSION",
    "UnavailableCandidateIdentity",
    "assert_comparable_inputs",
    "build_comparison_report",
    "build_disagreement_queue",
    "build_evidence_manifest",
    "collapse_truth_records",
    "compare_policy_runs",
    "exact_target_counts_for_run",
    "paired_exact_target_counts",
    "prepare_candidate_payloads",
    "prepare_replay_paper",
    "rate",
    "replay_paper_input_payload",
    "report_bytes",
    "run_production_replay",
    "run_shared_core_policy",
    "score_policy_run",
    "score_exact_targets",
    "selected_assignment_manifest_payload",
    "selected_assignment_manifest_sha256",
    "sum_exact_target_counts",
    "sum_paired_counts",
    "truth_records_from_replay",
    "truth_records_from_rows",
    "wilson_interval",
]
