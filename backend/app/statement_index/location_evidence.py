"""Typed, compact statement-location evidence owned by the application.

The extraction pipeline may emit richer audit evidence.  Once a statement is
admitted to the application, only the retained best-effort span and the facts
that affect consumer safety are carried through persistence and the API.

The existing nullable JSON columns need no schema migration: writers emit v2,
while the application decoder continues to accept shipped audit-v1 rows during
the staged rollout. Null historical rows remain null rather than gaining
inferred evidence.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, Self, TypedDict, cast

from app.statement_index.contracts import StatementIndexContractError
from doc_processing.statement_location_contracts import (
    BOUNDARY_EVIDENCE_VALUES,
    STATEMENT_LOCATION_METHODS,
    STATEMENT_LOCATION_POLICY_ID,
    BoundaryEvidence,
    StatementLocationMethod,
    StatementLocationPolicyId,
    is_best_effort_highlight_eligible,
)
from doc_processing.text_spans import TextSpan


STATEMENT_LOCATION_SCHEMA_VERSION = "statement-location-v2"


class StatementLocationEstimatedSpanPayload(TypedDict):
    start_offset: int
    end_offset: int


class StatementLocationBoundaryPayload(TypedDict):
    start: BoundaryEvidence
    end: BoundaryEvidence


class StatementLocationEvidencePayload(TypedDict):
    """Versioned JSON representation written to SQL and projected into the API."""

    schema_version: Literal["statement-location-v2"]
    policy_id: StatementLocationPolicyId
    estimated_span: StatementLocationEstimatedSpanPayload | None
    method: StatementLocationMethod
    boundary_evidence: StatementLocationBoundaryPayload
    anomalies: list[str]


@dataclass(frozen=True, slots=True)
class StatementLocationEvidence:
    """Retained uncertain location, distinct from canonical row offsets.

    ``estimated_span`` may support highlighting but never establishes canonical
    offsets. Canonical offsets remain solely in the statement row's validated
    markdown span columns.
    """

    estimated_span: TextSpan | None
    method: StatementLocationMethod
    start_evidence: BoundaryEvidence
    end_evidence: BoundaryEvidence
    anomalies: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.method not in STATEMENT_LOCATION_METHODS:
            raise ValueError("unknown statement location method")
        if (
            self.start_evidence not in BOUNDARY_EVIDENCE_VALUES
            or self.end_evidence not in BOUNDARY_EVIDENCE_VALUES
        ):
            raise ValueError("unknown statement boundary evidence")
        if self.estimated_span is not None and not isinstance(
            self.estimated_span, TextSpan
        ):
            raise ValueError("estimated span must be a TextSpan")
        if self.method == "unlocated":
            if self.estimated_span is not None:
                raise ValueError("unlocated evidence cannot carry an estimated span")
            if self.start_evidence != "none" or self.end_evidence != "none":
                raise ValueError("unlocated evidence cannot carry boundary evidence")
        elif self.estimated_span is None:
            raise ValueError("located evidence requires an estimated span")
        if self.estimated_span is not None and (
            self.estimated_span.start < 0
            or self.estimated_span.start >= self.estimated_span.end
        ):
            raise ValueError("estimated span must be an ordered half-open span")
        if any(
            not isinstance(anomaly, str) or not anomaly for anomaly in self.anomalies
        ):
            raise ValueError("location anomalies must be non-empty strings")
        if len(set(self.anomalies)) != len(self.anomalies):
            raise ValueError("location anomalies must be unique")

    @property
    def best_effort_eligible(self) -> bool:
        return is_best_effort_highlight_eligible(
            span_present=self.estimated_span is not None,
            method=self.method,
            anomalies=self.anomalies,
        )

    def to_payload(self) -> StatementLocationEvidencePayload:
        span_payload: StatementLocationEstimatedSpanPayload | None = None
        if self.estimated_span is not None:
            span_payload = {
                "start_offset": self.estimated_span.start,
                "end_offset": self.estimated_span.end,
            }
        return StatementLocationEvidencePayload(
            schema_version=STATEMENT_LOCATION_SCHEMA_VERSION,
            policy_id=STATEMENT_LOCATION_POLICY_ID,
            estimated_span=span_payload,
            method=self.method,
            boundary_evidence={
                "start": self.start_evidence,
                "end": self.end_evidence,
            },
            anomalies=list(self.anomalies),
        )

    @classmethod
    def from_compact_payload(
        cls,
        value: Mapping[str, object],
        *,
        statement_index: int,
        field_name: str,
    ) -> Self:
        expected_fields = {
            "schema_version",
            "policy_id",
            "estimated_span",
            "method",
            "boundary_evidence",
            "anomalies",
        }
        if set(value) != expected_fields:
            raise StatementIndexContractError(
                f"Statement payload {field_name} has an invalid compact field "
                f"vocabulary for statement_index={statement_index}."
            )
        if value.get("schema_version") != STATEMENT_LOCATION_SCHEMA_VERSION:
            raise StatementIndexContractError(
                f"Statement payload {field_name} has an unsupported schema version "
                f"for statement_index={statement_index}."
            )
        if value.get("policy_id") != STATEMENT_LOCATION_POLICY_ID:
            raise StatementIndexContractError(
                f"Statement payload {field_name} has an unsupported policy id for "
                f"statement_index={statement_index}."
            )
        method = value.get("method")
        boundaries = value.get("boundary_evidence")
        anomalies = value.get("anomalies")
        if method not in STATEMENT_LOCATION_METHODS:
            raise StatementIndexContractError(
                f"Statement payload {field_name} location method is invalid for "
                f"statement_index={statement_index}."
            )
        if not isinstance(boundaries, Mapping) or set(boundaries) != {"start", "end"}:
            raise StatementIndexContractError(
                f"Statement payload {field_name} boundary evidence is invalid for "
                f"statement_index={statement_index}."
            )
        start_evidence = boundaries.get("start")
        end_evidence = boundaries.get("end")
        if (
            start_evidence not in BOUNDARY_EVIDENCE_VALUES
            or end_evidence not in BOUNDARY_EVIDENCE_VALUES
        ):
            raise StatementIndexContractError(
                f"Statement payload {field_name} boundary evidence is invalid for "
                f"statement_index={statement_index}."
            )
        if (
            not isinstance(anomalies, list)
            or any(not isinstance(item, str) or not item for item in anomalies)
            or len(set(anomalies)) != len(anomalies)
        ):
            raise StatementIndexContractError(
                f"Statement payload {field_name} anomalies must be unique non-empty "
                f"strings for statement_index={statement_index}."
            )

        span_value = value.get("estimated_span")
        estimated_span: TextSpan | None
        if span_value is None:
            estimated_span = None
        elif isinstance(span_value, Mapping) and set(span_value) == {
            "start_offset",
            "end_offset",
        }:
            start = span_value.get("start_offset")
            end = span_value.get("end_offset")
            if (
                not isinstance(start, int)
                or isinstance(start, bool)
                or not isinstance(end, int)
                or isinstance(end, bool)
                or start < 0
                or start >= end
            ):
                raise StatementIndexContractError(
                    f"Statement payload {field_name} estimated span is invalid for "
                    f"statement_index={statement_index}."
                )
            estimated_span = TextSpan(start, end)
        else:
            raise StatementIndexContractError(
                f"Statement payload {field_name} estimated span is invalid for "
                f"statement_index={statement_index}."
            )
        try:
            return cls(
                estimated_span=estimated_span,
                method=cast(StatementLocationMethod, method),
                start_evidence=cast(BoundaryEvidence, start_evidence),
                end_evidence=cast(BoundaryEvidence, end_evidence),
                anomalies=tuple(cast(list[str], anomalies)),
            )
        except ValueError as exc:
            raise StatementIndexContractError(
                f"Statement payload {field_name} has contradictory location "
                f"evidence for statement_index={statement_index}."
            ) from exc


__all__ = [
    "STATEMENT_LOCATION_POLICY_ID",
    "STATEMENT_LOCATION_SCHEMA_VERSION",
    "StatementLocationEvidence",
    "StatementLocationEvidencePayload",
    "StatementLocationEstimatedSpanPayload",
]
