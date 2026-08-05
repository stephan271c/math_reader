"""Research-only replay of the selected statement assignment algorithm."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from core.digests import canonical_json_bytes, sha256_hex

from doc_processing.matching.content import (
    STATEMENT_PREPARATION_VERSION,
    PreparedStatementContent,
)
from doc_processing.matching.statement_alignment import (
    DEFINITIVE_STATEMENT_ALIGNMENT_POLICY,
    InputOrderContract,
    OrderedStatementRow,
    StatementAlignmentPolicy,
    StatementAlignmentResult,
    _align_statements,
)
from doc_processing.matching.statement_identity import StatementPairEvidence


def _content_payload(row: OrderedStatementRow) -> dict[str, object]:
    def prepared_payload(value: PreparedStatementContent | None) -> object:
        if value is None:
            return None
        return {
            "text": value.text,
            "lossy_commands": list(value.lossy_commands),
            "unknown_commands": list(value.unknown_commands),
        }

    return {
        "preparation_version": STATEMENT_PREPARATION_VERSION,
        "content": prepared_payload(row.content),
        "command_content": prepared_payload(row.command_content),
        "raw_command_content": prepared_payload(row.raw_command_content),
    }


@dataclass(frozen=True, slots=True)
class ReplayedStatementRow:
    """Stable row identity bound to its exact prepared-content manifest."""

    stable_id: str
    sequence_index: int
    content_sha256: str

    @classmethod
    def from_row(cls, row: OrderedStatementRow) -> ReplayedStatementRow:
        return cls(
            stable_id=row.stable_id,
            sequence_index=row.sequence_index,
            content_sha256=sha256_hex(canonical_json_bytes(_content_payload(row))),
        )

    def to_payload(self) -> dict[str, object]:
        return {
            "stable_id": self.stable_id,
            "sequence_index": self.sequence_index,
            "content_sha256": self.content_sha256,
        }


def replayed_statement_rows(
    rows: Sequence[OrderedStatementRow],
) -> tuple[ReplayedStatementRow, ...]:
    return tuple(ReplayedStatementRow.from_row(row) for row in rows)


def _evidence_integrity_sha256(
    source: ReplayedStatementRow,
    candidate: ReplayedStatementRow,
    evidence: StatementPairEvidence,
) -> str:
    return sha256_hex(
        canonical_json_bytes(
            {
                "source": source.to_payload(),
                "candidate": candidate.to_payload(),
                "evidence": evidence.to_payload(),
            }
        )
    )


def replayed_evidence_integrity(
    source_manifest: Sequence[ReplayedStatementRow],
    candidate_manifest: Sequence[ReplayedStatementRow],
    evidence_by_pair: Mapping[tuple[str, str], StatementPairEvidence],
) -> tuple[tuple[str, str, str], ...]:
    """Bind every typed evidence value to its stable prepared row pair."""

    source_by_id = {row.stable_id: row for row in source_manifest}
    candidate_by_id = {row.stable_id: row for row in candidate_manifest}
    return tuple(
        (
            source_id,
            candidate_id,
            _evidence_integrity_sha256(
                source_by_id[source_id],
                candidate_by_id[candidate_id],
                evidence,
            ),
        )
        for (source_id, candidate_id), evidence in sorted(evidence_by_pair.items())
    )


def align_statements_with_replayed_evidence(
    source_rows: Sequence[OrderedStatementRow],
    candidate_rows: Sequence[OrderedStatementRow],
    *,
    source_manifest: Sequence[ReplayedStatementRow],
    candidate_manifest: Sequence[ReplayedStatementRow],
    evidence_by_pair: Mapping[tuple[str, str], StatementPairEvidence],
    evidence_integrity: Sequence[tuple[str, str, str]],
    order_contract: InputOrderContract,
    policy: StatementAlignmentPolicy = DEFINITIVE_STATEMENT_ALIGNMENT_POLICY,
) -> StatementAlignmentResult:
    """Replay evidence only after validating its complete prepared-row universe."""

    sources = tuple(source_rows)
    candidates = tuple(candidate_rows)
    if tuple(source_manifest) != replayed_statement_rows(sources) or tuple(
        candidate_manifest
    ) != replayed_statement_rows(candidates):
        raise ValueError("replayed evidence does not match the prepared row manifest")

    expected_pairs = {
        (source.stable_id, candidate.stable_id)
        for source in sources
        for candidate in candidates
    }
    actual_pairs = set(evidence_by_pair)
    missing_pairs = expected_pairs - actual_pairs
    extra_pairs = actual_pairs - expected_pairs
    if missing_pairs or extra_pairs:
        raise ValueError(
            "replayed evidence pair universe is incomplete "
            f"(missing={len(missing_pairs)}, extra={len(extra_pairs)})"
        )
    if any(
        not isinstance(evidence, StatementPairEvidence)
        for evidence in evidence_by_pair.values()
    ):
        raise TypeError("replayed statement evidence must be typed")
    integrity_records = tuple(evidence_integrity)
    integrity_by_pair = {
        (source_id, candidate_id): digest
        for source_id, candidate_id, digest in integrity_records
    }
    if set(integrity_by_pair) != expected_pairs or len(integrity_by_pair) != len(
        integrity_records
    ):
        raise ValueError("replayed evidence integrity manifest is incomplete")
    expected_integrity = {
        (source_id, candidate_id): digest
        for source_id, candidate_id, digest in replayed_evidence_integrity(
            source_manifest,
            candidate_manifest,
            evidence_by_pair,
        )
    }
    if integrity_by_pair != expected_integrity:
        raise ValueError("replayed evidence is paired with the wrong prepared rows")

    return _align_statements(
        sources,
        candidates,
        order_contract=order_contract,
        policy=policy,
        evidence_by_pair=evidence_by_pair,
    )


__all__ = [
    "ReplayedStatementRow",
    "align_statements_with_replayed_evidence",
    "replayed_evidence_integrity",
    "replayed_statement_rows",
]
