"""Structured equation-link payloads attached to resolved references.

Equation links can succeed by finding a statement target or by preserving bbox
evidence only. Bbox-only success is useful for analysis, but statement resolution
may still reject it when an explicit statement target was requested.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, cast

from doc_processing.latex_utils.references.normalization import (
    normalize_reference_label_canonical,
)

EquationLinkStatus = Literal["unresolved", "linked_statement", "linked_bbox_only"]

EQUATION_LINK_STATUS_UNRESOLVED: EquationLinkStatus = "unresolved"
EQUATION_LINK_STATUS_LINKED_STATEMENT: EquationLinkStatus = "linked_statement"
EQUATION_LINK_STATUS_LINKED_BBOX_ONLY: EquationLinkStatus = "linked_bbox_only"

EQUATION_LINK_SUCCESS_STATUSES = frozenset(
    {
        EQUATION_LINK_STATUS_LINKED_STATEMENT,
        EQUATION_LINK_STATUS_LINKED_BBOX_ONLY,
    }
)
EQUATION_LINK_STATUSES = frozenset(
    {
        EQUATION_LINK_STATUS_UNRESOLVED,
        EQUATION_LINK_STATUS_LINKED_STATEMENT,
        EQUATION_LINK_STATUS_LINKED_BBOX_ONLY,
    }
)


@dataclass(slots=True)
class EquationLabelMatch:
    """Per-label evidence produced while searching OCR bbox indexes."""

    equation_label: str
    source: str
    bbox_refs: list[dict[str, Any]] = field(default_factory=list)
    statement_indices: list[int] = field(default_factory=list)

    def to_payload(self) -> dict[str, Any]:
        return {
            "equation_label": self.equation_label,
            "source": self.source,
            "bbox_refs": self.bbox_refs,
            "statement_indices": self.statement_indices,
        }


@dataclass(slots=True)
class EquationLink:
    """Serializable equation-link result stored under ``reference["equation_link"]``."""

    status: EquationLinkStatus
    equation_labels: list[str] = field(default_factory=list)
    search_mode: str = ""
    statement_anchor_bboxes: list[dict[str, Any]] = field(default_factory=list)
    equation_bbox_matches: list[EquationLabelMatch] = field(default_factory=list)
    linked_statement_indices: list[int] = field(default_factory=list)
    linked_bbox_refs: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def unresolved(
        cls,
        *,
        equation_labels: list[str],
        search_mode: str,
        statement_anchor_bboxes: list[dict[str, Any]] | None = None,
        equation_bbox_matches: list[EquationLabelMatch] | None = None,
    ) -> "EquationLink":
        return cls(
            status=EQUATION_LINK_STATUS_UNRESOLVED,
            equation_labels=equation_labels,
            search_mode=search_mode,
            statement_anchor_bboxes=statement_anchor_bboxes or [],
            equation_bbox_matches=equation_bbox_matches or [],
        )

    @classmethod
    def linked_statement(
        cls,
        *,
        equation_labels: list[str],
        search_mode: str,
        statement_anchor_bboxes: list[dict[str, Any]],
        equation_bbox_matches: list[EquationLabelMatch],
        linked_statement_indices: list[int],
    ) -> "EquationLink":
        return cls(
            status=EQUATION_LINK_STATUS_LINKED_STATEMENT,
            equation_labels=equation_labels,
            search_mode=search_mode,
            statement_anchor_bboxes=statement_anchor_bboxes,
            equation_bbox_matches=equation_bbox_matches,
            linked_statement_indices=linked_statement_indices,
        )

    @classmethod
    def linked_bbox_only(
        cls,
        *,
        equation_labels: list[str],
        search_mode: str,
        statement_anchor_bboxes: list[dict[str, Any]],
        equation_bbox_matches: list[EquationLabelMatch],
        linked_bbox_refs: list[dict[str, Any]],
    ) -> "EquationLink":
        return cls(
            status=EQUATION_LINK_STATUS_LINKED_BBOX_ONLY,
            equation_labels=equation_labels,
            search_mode=search_mode,
            statement_anchor_bboxes=statement_anchor_bboxes,
            equation_bbox_matches=equation_bbox_matches,
            linked_bbox_refs=linked_bbox_refs,
        )

    @property
    def is_success(self) -> bool:
        return self.status in EQUATION_LINK_SUCCESS_STATUSES

    @property
    def is_bbox_only(self) -> bool:
        return self.status == EQUATION_LINK_STATUS_LINKED_BBOX_ONLY

    def to_payload(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "equation_labels": self.equation_labels,
            "search_mode": self.search_mode,
            "statement_anchor_bboxes": self.statement_anchor_bboxes,
            "equation_bbox_matches": [
                match.to_payload() for match in self.equation_bbox_matches
            ],
            "linked_statement_indices": self.linked_statement_indices,
            "linked_bbox_refs": self.linked_bbox_refs,
        }


def equation_link_from_payload(payload: object) -> EquationLink | None:
    if not isinstance(payload, Mapping):
        return None

    status = equation_link_status(payload)
    if status is None:
        return None

    equation_labels = _list_value(payload.get("equation_labels"))
    search_mode = payload.get("search_mode")
    statement_anchor_bboxes = _dict_list_value(payload.get("statement_anchor_bboxes"))
    linked_statement_indices = _int_list_value(payload.get("linked_statement_indices"))
    linked_bbox_refs = _dict_list_value(payload.get("linked_bbox_refs"))

    equation_bbox_matches: list[EquationLabelMatch] = []
    raw_matches = payload.get("equation_bbox_matches")
    if isinstance(raw_matches, list):
        for item in raw_matches:
            if not isinstance(item, Mapping):
                continue
            label = item.get("equation_label")
            source = item.get("source")
            equation_bbox_matches.append(
                EquationLabelMatch(
                    equation_label=label if isinstance(label, str) else "",
                    source=source if isinstance(source, str) else "",
                    bbox_refs=_dict_list_value(item.get("bbox_refs")),
                    statement_indices=_int_list_value(item.get("statement_indices")),
                )
            )

    return EquationLink(
        status=status,
        equation_labels=[item for item in equation_labels if isinstance(item, str)],
        search_mode=search_mode if isinstance(search_mode, str) else "",
        statement_anchor_bboxes=statement_anchor_bboxes,
        equation_bbox_matches=equation_bbox_matches,
        linked_statement_indices=linked_statement_indices,
        linked_bbox_refs=linked_bbox_refs,
    )


def equation_link_status(payload: object) -> EquationLinkStatus | None:
    if not isinstance(payload, Mapping):
        return None

    status = payload.get("status")
    if status not in EQUATION_LINK_STATUSES:
        return None
    return cast(EquationLinkStatus, status)


def equation_link_is_success(payload: object) -> bool:
    status = equation_link_status(payload)
    return status in EQUATION_LINK_SUCCESS_STATUSES


def equation_link_is_bbox_only(payload: object) -> bool:
    return equation_link_status(payload) == EQUATION_LINK_STATUS_LINKED_BBOX_ONLY


def equation_link_labels(payload: object) -> list[str]:
    if not isinstance(payload, Mapping):
        return []

    source = payload.get("equation_labels")
    if not isinstance(source, list):
        return []

    labels: list[str] = []
    seen: set[str] = set()
    for item in source:
        normalized = normalize_reference_label_canonical(item)
        if normalized and normalized not in seen:
            seen.add(normalized)
            labels.append(normalized)
    return labels


def equation_bbox_ref_identity_key(ref: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        ref.get("paper_id"),
        ref.get("page_index"),
        ref.get("block_index"),
        ref.get("global_block_index"),
        ref.get("matched_equation_label"),
    )


def _list_value(value: object) -> list[Any]:
    return list(value) if isinstance(value, list) else []


def _dict_list_value(value: object) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return [dict(item) for item in value if isinstance(item, Mapping)]


def _int_list_value(value: object) -> list[int]:
    if not isinstance(value, list):
        return []
    return [
        item for item in value if isinstance(item, int) and not isinstance(item, bool)
    ]


__all__ = [
    "EQUATION_LINK_STATUS_LINKED_BBOX_ONLY",
    "EQUATION_LINK_STATUS_LINKED_STATEMENT",
    "EQUATION_LINK_STATUS_UNRESOLVED",
    "EquationLabelMatch",
    "EquationLink",
    "EquationLinkStatus",
    "equation_bbox_ref_identity_key",
    "equation_link_from_payload",
    "equation_link_is_bbox_only",
    "equation_link_is_success",
    "equation_link_labels",
    "equation_link_status",
]
