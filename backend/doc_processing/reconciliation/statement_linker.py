"""One deterministic production-owned TeX/LLM statement linker."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, cast

from doc_processing.matching.content import (
    ContentGateThresholds,
    ContentMatchScores,
    PreparedStatementContent,
    score_content,
)

from .scoring import (
    CommandEvidence,
    CommandEvidenceCategory,
    CommandEvidenceSignature,
    classify_command_evidence,
)


STATEMENT_LINKER_VERSION = "statement-linker-v1"
STATEMENT_LINK_GATE = ContentGateThresholds(3, 0.80, 0.70, 0.70)
STATEMENT_PARTIAL_LINK_GATE = ContentGateThresholds(6, 0.35, 0.82, 0.55)
MAX_LINK_COMMAND_OBSERVATIONS = 16

StatementLinkOutcome = Literal["linked", "unlinked"]
StatementNoLinkReason = Literal[
    "no_admissible_pair",
    "admissible_pair_assigned_elsewhere",
]


@dataclass(frozen=True, slots=True)
class StatementLinkTexRow:
    """One stable TeX row prepared for statement linking."""

    tex_id: str
    content: PreparedStatementContent
    command_content: PreparedStatementContent | None = None
    raw_command_content: PreparedStatementContent | None = None
    sequence_index: int | None = None

    def __post_init__(self) -> None:
        if not self.tex_id or self.tex_id.strip() != self.tex_id:
            raise ValueError("statement-link TeX identity must be non-empty and stable")
        if not isinstance(self.content, PreparedStatementContent):
            raise TypeError("statement-link TeX content must be prepared")
        for value in (self.command_content, self.raw_command_content):
            if value is not None and not isinstance(value, PreparedStatementContent):
                raise TypeError("statement-link command content must be prepared")
        if self.sequence_index is not None and (
            isinstance(self.sequence_index, bool)
            or not isinstance(self.sequence_index, int)
            or self.sequence_index < 0
        ):
            raise ValueError("statement-link TeX sequence index must be non-negative")


@dataclass(frozen=True, slots=True)
class StatementLinkLlmRow:
    """One stable LLM row prepared for statement linking."""

    llm_stable_id: str
    content: PreparedStatementContent
    sequence_index: int | None = None

    def __post_init__(self) -> None:
        if not self.llm_stable_id or self.llm_stable_id.strip() != self.llm_stable_id:
            raise ValueError("statement-link LLM identity must be non-empty and stable")
        if not isinstance(self.content, PreparedStatementContent):
            raise TypeError("statement-link LLM content must be prepared")
        if self.sequence_index is not None and (
            isinstance(self.sequence_index, bool)
            or not isinstance(self.sequence_index, int)
            or self.sequence_index < 0
        ):
            raise ValueError("statement-link LLM sequence index must be non-negative")


def _bounded_signature(
    signature: CommandEvidenceSignature | None,
) -> CommandEvidenceSignature | None:
    if signature is None:
        return None
    return CommandEvidenceSignature(
        lossy_commands=signature.lossy_commands[:MAX_LINK_COMMAND_OBSERVATIONS],
        unknown_commands=signature.unknown_commands[:MAX_LINK_COMMAND_OBSERVATIONS],
    )


def _bounded_command_evidence(evidence: CommandEvidence) -> CommandEvidence:
    return CommandEvidence(
        category=evidence.category,
        source_signature=_bounded_signature(evidence.source_signature),
        candidate_signature=_bounded_signature(evidence.candidate_signature),
        reason=evidence.reason,
        raw_source_signature=_bounded_signature(evidence.raw_source_signature),
    )


@dataclass(frozen=True, slots=True)
class StatementLinkDecision:
    """A compact identity-only decision for one stable TeX statement row."""

    tex_id: str
    outcome: StatementLinkOutcome
    llm_stable_id: str | None
    exact_safe: bool | None
    scores: ContentMatchScores | None
    tie_break_id: str | None
    command_evidence: CommandEvidence | None
    reason: StatementNoLinkReason | None
    linker_version: str = STATEMENT_LINKER_VERSION

    def __post_init__(self) -> None:
        if not self.tex_id or self.tex_id.strip() != self.tex_id:
            raise ValueError("statement link requires a stable TeX identity")
        if self.linker_version != STATEMENT_LINKER_VERSION:
            raise ValueError("unsupported statement linker version")
        if self.outcome == "linked":
            if (
                not self.llm_stable_id
                or self.llm_stable_id.strip() != self.llm_stable_id
                or not isinstance(self.exact_safe, bool)
                or not isinstance(self.scores, ContentMatchScores)
                or self.tie_break_id != f"{self.tex_id}|{self.llm_stable_id}"
                or not isinstance(self.command_evidence, CommandEvidence)
                or self.reason is not None
            ):
                raise ValueError("linked statement decision has incomplete evidence")
            return
        if self.outcome != "unlinked":
            raise ValueError("unknown statement link outcome")
        if (
            self.llm_stable_id is not None
            or self.exact_safe is not None
            or self.scores is not None
            or self.tie_break_id is not None
            or self.command_evidence is not None
            or self.reason
            not in {
                "no_admissible_pair",
                "admissible_pair_assigned_elsewhere",
            }
        ):
            raise ValueError("unlinked statement decision has contradictory evidence")

    def to_payload(self) -> dict[str, object]:
        """Serialize the fixed link schema without statement bodies."""

        return {
            "linker_version": self.linker_version,
            "outcome": self.outcome,
            "tex_id": self.tex_id,
            "llm_stable_id": self.llm_stable_id,
            "exact_safe": self.exact_safe,
            "scores": _scores_payload(self.scores),
            "tie_break_id": self.tie_break_id,
            "command_evidence": _command_evidence_payload(self.command_evidence),
            "reason": self.reason,
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, object]) -> StatementLinkDecision:
        """Hydrate exactly the current immutable link schema."""

        expected = {
            "linker_version",
            "outcome",
            "tex_id",
            "llm_stable_id",
            "exact_safe",
            "scores",
            "tie_break_id",
            "command_evidence",
            "reason",
        }
        if set(payload) != expected:
            raise ValueError("statement link payload has an invalid vocabulary")
        linker_version = payload["linker_version"]
        outcome = payload["outcome"]
        tex_id = payload["tex_id"]
        llm_stable_id = payload["llm_stable_id"]
        exact_safe = payload["exact_safe"]
        tie_break_id = payload["tie_break_id"]
        reason = payload["reason"]
        if not isinstance(linker_version, str):
            raise ValueError("statement linker version must be a string")
        if outcome not in {"linked", "unlinked"}:
            raise ValueError("statement link outcome is invalid")
        if not isinstance(tex_id, str):
            raise ValueError("statement link TeX identity must be a string")
        if llm_stable_id is not None and not isinstance(llm_stable_id, str):
            raise ValueError("statement link LLM identity must be a string or null")
        if exact_safe is not None and not isinstance(exact_safe, bool):
            raise ValueError("statement link exact observation must be boolean or null")
        if tie_break_id is not None and not isinstance(tie_break_id, str):
            raise ValueError(
                "statement link tie-break identity must be a string or null"
            )
        if reason is not None and reason not in {
            "no_admissible_pair",
            "admissible_pair_assigned_elsewhere",
        }:
            raise ValueError("statement no-link reason is invalid")
        return cls(
            tex_id=tex_id,
            outcome=cast(StatementLinkOutcome, outcome),
            llm_stable_id=llm_stable_id,
            exact_safe=exact_safe,
            scores=_scores_from_payload(payload["scores"]),
            tie_break_id=tie_break_id,
            command_evidence=_command_evidence_from_payload(
                payload["command_evidence"]
            ),
            reason=cast(StatementNoLinkReason | None, reason),
            linker_version=linker_version,
        )


def _scores_payload(scores: ContentMatchScores | None) -> dict[str, object] | None:
    if scores is None:
        return None
    return {
        "overlap_count": scores.overlap_count,
        "tex_recall": scores.multiset_recall,
        "llm_precision": scores.multiset_precision,
        "ordered_similarity": scores.ordered_similarity,
    }


def _scores_from_payload(value: object) -> ContentMatchScores | None:
    if value is None:
        return None
    if not isinstance(value, Mapping) or set(value) != {
        "overlap_count",
        "tex_recall",
        "llm_precision",
        "ordered_similarity",
    }:
        raise ValueError("statement link scores have an invalid shape")
    overlap = value["overlap_count"]
    rates = (
        value["tex_recall"],
        value["llm_precision"],
        value["ordered_similarity"],
    )
    if isinstance(overlap, bool) or not isinstance(overlap, int):
        raise ValueError("statement link overlap must be an integer")
    if any(
        isinstance(rate, bool) or not isinstance(rate, (int, float)) for rate in rates
    ):
        raise ValueError("statement link score rates must be numeric")
    return ContentMatchScores(overlap, *rates)


def _signature_payload(
    signature: CommandEvidenceSignature | None,
) -> dict[str, object] | None:
    if signature is None:
        return None
    return {
        "lossy_commands": list(signature.lossy_commands),
        "unknown_commands": list(signature.unknown_commands),
    }


def _signature_from_payload(value: object) -> CommandEvidenceSignature | None:
    if value is None:
        return None
    if not isinstance(value, Mapping) or set(value) != {
        "lossy_commands",
        "unknown_commands",
    }:
        raise ValueError("statement link command signature has an invalid shape")
    lossy = value["lossy_commands"]
    unknown = value["unknown_commands"]
    if not isinstance(lossy, list) or not isinstance(unknown, list):
        raise ValueError("statement link command observations must be arrays")
    if (
        len(lossy) > MAX_LINK_COMMAND_OBSERVATIONS
        or len(unknown) > MAX_LINK_COMMAND_OBSERVATIONS
        or any(
            not isinstance(command, str) or not command
            for command in (*lossy, *unknown)
        )
    ):
        raise ValueError("statement link command observations are invalid")
    return CommandEvidenceSignature(tuple(lossy), tuple(unknown))


def _command_evidence_payload(
    evidence: CommandEvidence | None,
) -> dict[str, object] | None:
    if evidence is None:
        return None
    return {
        "category": evidence.category,
        "reason": evidence.reason,
        "resolved": evidence.resolved,
        "conflicting": evidence.conflicting,
        "source_signature": _signature_payload(evidence.source_signature),
        "candidate_signature": _signature_payload(evidence.candidate_signature),
        "raw_source_signature": _signature_payload(evidence.raw_source_signature),
    }


def _command_evidence_from_payload(value: object) -> CommandEvidence | None:
    if value is None:
        return None
    if not isinstance(value, Mapping) or set(value) != {
        "category",
        "reason",
        "resolved",
        "conflicting",
        "source_signature",
        "candidate_signature",
        "raw_source_signature",
    }:
        raise ValueError("statement link command evidence has an invalid shape")
    category = value["category"]
    reason = value["reason"]
    resolved = value["resolved"]
    conflicting = value["conflicting"]
    if not isinstance(category, str) or not isinstance(reason, str):
        raise ValueError("statement link command category and reason must be strings")
    if not isinstance(resolved, bool) or not isinstance(conflicting, bool):
        raise ValueError("statement link command observations must be boolean")
    evidence = CommandEvidence(
        category=cast(CommandEvidenceCategory, category),
        source_signature=_signature_from_payload(value["source_signature"]),
        candidate_signature=_signature_from_payload(value["candidate_signature"]),
        reason=reason,
        raw_source_signature=_signature_from_payload(value["raw_source_signature"]),
    )
    if evidence.resolved != resolved or evidence.conflicting != conflicting:
        raise ValueError("statement link command evidence contains contradictory bits")
    return evidence


@dataclass(frozen=True, slots=True)
class _AdmissiblePair:
    tex_id: str
    llm_stable_id: str
    exact_safe: bool
    scores: ContentMatchScores
    command_evidence: CommandEvidence

    @property
    def tie_break_id(self) -> str:
        return f"{self.tex_id}|{self.llm_stable_id}"


def _pair_preference(pair: _AdmissiblePair) -> tuple[object, ...]:
    return (
        -int(pair.exact_safe),
        -pair.scores.multiset_recall,
        -pair.scores.multiset_precision,
        -pair.scores.ordered_similarity,
        -pair.scores.overlap_count,
        pair.llm_stable_id,
        pair.tex_id,
    )


def _admissible_pair(
    tex: StatementLinkTexRow,
    llm: StatementLinkLlmRow,
) -> _AdmissiblePair | None:
    scores = score_content(tex.content, llm.content)
    exact_safe = bool(
        tex.content.exact_key is not None
        and tex.content.exact_key == llm.content.exact_key
    )
    if (
        not exact_safe
        and not STATEMENT_LINK_GATE.accepts(scores)
        and not STATEMENT_PARTIAL_LINK_GATE.accepts(scores)
    ):
        return None
    command_evidence = classify_command_evidence(
        tex.command_content or tex.content,
        llm.content,
        raw_source=tex.raw_command_content,
    )
    return _AdmissiblePair(
        tex_id=tex.tex_id,
        llm_stable_id=llm.llm_stable_id,
        exact_safe=exact_safe,
        scores=scores,
        command_evidence=_bounded_command_evidence(command_evidence),
    )


def link_statements(
    tex_rows: Sequence[StatementLinkTexRow],
    llm_rows: Sequence[StatementLinkLlmRow],
) -> tuple[StatementLinkDecision, ...]:
    """Link two monotone statement sequences with exact anchors and local DP."""

    ordered_tex = sorted(
        tex_rows,
        key=lambda row: (
            row.sequence_index if row.sequence_index is not None else 0,
            row.tex_id,
        ),
    )
    ordered_llm = sorted(
        llm_rows,
        key=lambda row: (
            row.sequence_index if row.sequence_index is not None else 0,
            row.llm_stable_id,
        ),
    )
    if len({row.tex_id for row in ordered_tex}) != len(ordered_tex):
        raise ValueError("statement linker requires unique TeX identities")
    if len({row.llm_stable_id for row in ordered_llm}) != len(ordered_llm):
        raise ValueError("statement linker requires unique LLM identities")
    for name, rows in (("TeX", ordered_tex), ("LLM", ordered_llm)):
        indices = [row.sequence_index for row in rows]
        present = [index for index in indices if index is not None]
        if present and len(present) != len(indices):
            raise ValueError(
                f"statement linker requires complete {name} sequence indices"
            )
        if len(present) != len(set(present)):
            raise ValueError(
                f"statement linker requires unique {name} sequence indices"
            )

    tex_exact: dict[object, list[int]] = {}
    llm_exact: dict[object, list[int]] = {}
    for index, row in enumerate(ordered_tex):
        if row.content.exact_key is not None:
            tex_exact.setdefault(row.content.exact_key, []).append(index)
    for index, row in enumerate(ordered_llm):
        if row.content.exact_key is not None:
            llm_exact.setdefault(row.content.exact_key, []).append(index)
    exact_edges = sorted(
        (tex_indices[0], llm_exact[key][0])
        for key, tex_indices in tex_exact.items()
        if len(tex_indices) == 1 and len(llm_exact.get(key, ())) == 1
    )

    # Unique exact matches are strong anchors. Keep their longest monotone
    # subsequence so bad or duplicated source order cannot create crossings.
    anchor_paths: list[tuple[int, ...]] = []
    for edge_index, (_, llm_index) in enumerate(exact_edges):
        best: tuple[int, ...] = ()
        for previous_index, path in enumerate(anchor_paths):
            if exact_edges[previous_index][1] < llm_index and len(path) > len(best):
                best = path
        anchor_paths.append((*best, edge_index))
    anchor_path: tuple[int, ...] = ()
    for path in anchor_paths:
        if len(path) > len(anchor_path) or (
            len(path) == len(anchor_path)
            and tuple(exact_edges[index] for index in path)
            < tuple(exact_edges[index] for index in anchor_path)
        ):
            anchor_path = path
    anchors = [exact_edges[index] for index in anchor_path]

    pair_by_tex: dict[str, _AdmissiblePair] = {}
    has_option: set[str] = set()

    @dataclass(frozen=True, slots=True)
    class _Alignment:
        pairs: tuple[_AdmissiblePair, ...] = ()

        @property
        def quality(self) -> tuple[float, ...]:
            return (
                float(len(self.pairs)),
                float(sum(pair.exact_safe for pair in self.pairs)),
                sum(pair.scores.multiset_recall for pair in self.pairs),
                sum(pair.scores.multiset_precision for pair in self.pairs),
                sum(pair.scores.ordered_similarity for pair in self.pairs),
                float(sum(pair.scores.overlap_count for pair in self.pairs)),
            )

    def better(left: _Alignment, right: _Alignment) -> _Alignment:
        if left.quality != right.quality:
            return left if left.quality > right.quality else right
        left_ids = tuple(pair.tie_break_id for pair in left.pairs)
        right_ids = tuple(pair.tie_break_id for pair in right.pairs)
        return left if left_ids <= right_ids else right

    def align_segment(
        tex_start: int, tex_end: int, llm_start: int, llm_end: int
    ) -> tuple[_AdmissiblePair, ...]:
        tex_segment = ordered_tex[tex_start:tex_end]
        llm_segment = ordered_llm[llm_start:llm_end]
        edges: dict[tuple[int, int], _AdmissiblePair] = {}
        for tex_offset, tex in enumerate(tex_segment):
            for llm_offset, llm in enumerate(llm_segment):
                pair = _admissible_pair(tex, llm)
                if pair is not None:
                    edges[(tex_offset, llm_offset)] = pair
                    has_option.add(tex.tex_id)
        rows = len(tex_segment)
        columns = len(llm_segment)
        dp = [[_Alignment() for _ in range(columns + 1)] for _ in range(rows + 1)]
        for tex_offset in range(1, rows + 1):
            for llm_offset in range(1, columns + 1):
                selected = better(
                    dp[tex_offset - 1][llm_offset],
                    dp[tex_offset][llm_offset - 1],
                )
                pair = edges.get((tex_offset - 1, llm_offset - 1))
                if pair is not None:
                    selected = better(
                        selected,
                        _Alignment((*dp[tex_offset - 1][llm_offset - 1].pairs, pair)),
                    )
                dp[tex_offset][llm_offset] = selected
        return dp[rows][columns].pairs

    boundaries = [(-1, -1), *anchors, (len(ordered_tex), len(ordered_llm))]
    for previous, current in zip(boundaries, boundaries[1:]):
        for pair in align_segment(
            previous[0] + 1,
            current[0],
            previous[1] + 1,
            current[1],
        ):
            pair_by_tex[pair.tex_id] = pair
        if current[0] < len(ordered_tex):
            tex = ordered_tex[current[0]]
            llm = ordered_llm[current[1]]
            pair = _admissible_pair(tex, llm)
            if pair is None:
                raise AssertionError("exact anchor was not admissible")
            pair_by_tex[pair.tex_id] = pair
            has_option.add(pair.tex_id)

    decisions: list[StatementLinkDecision] = []
    for tex in sorted(ordered_tex, key=lambda row: row.tex_id):
        pair = pair_by_tex.get(tex.tex_id)
        if pair is None:
            decisions.append(
                StatementLinkDecision(
                    tex_id=tex.tex_id,
                    outcome="unlinked",
                    llm_stable_id=None,
                    exact_safe=None,
                    scores=None,
                    tie_break_id=None,
                    command_evidence=None,
                    reason=(
                        "admissible_pair_assigned_elsewhere"
                        if tex.tex_id in has_option
                        else "no_admissible_pair"
                    ),
                )
            )
            continue
        decisions.append(
            StatementLinkDecision(
                tex_id=pair.tex_id,
                outcome="linked",
                llm_stable_id=pair.llm_stable_id,
                exact_safe=pair.exact_safe,
                scores=pair.scores,
                tie_break_id=pair.tie_break_id,
                command_evidence=pair.command_evidence,
                reason=None,
            )
        )
    return tuple(decisions)


__all__ = [
    "MAX_LINK_COMMAND_OBSERVATIONS",
    "STATEMENT_LINKER_VERSION",
    "STATEMENT_LINK_GATE",
    "StatementLinkDecision",
    "StatementLinkLlmRow",
    "StatementLinkTexRow",
    "link_statements",
]
