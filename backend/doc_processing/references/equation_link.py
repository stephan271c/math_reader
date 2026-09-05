"""Canonical semantic and geometry results for equation references.

Runtime links own exactly one semantic result and one independent geometry
result.  The historical flat owner/bbox/status fields exist only in
``to_compatibility_payload`` and in the legacy hydration adapter.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

from doc_processing.latex_utils.references.normalization import (
    normalize_reference_label_canonical,
)

from .equation_locator import canonical_equation_label

EQUATION_LINK_SCHEMA_VERSION = 1

EquationLinkStatus = Literal[
    "unresolved",
    "linked_statement",
    "linked_bbox_only",
    "linked_equation",
]
EquationSemanticStatus = Literal[
    "unresolved",
    "ambiguous",
    "resolved_owner",
    "resolved_target",
]
EquationGeometryExactness = Literal[
    "exact_bbox",
    "inferred_bbox",
    "owner_region",
    "none",
]
EquationGeometryStatus = Literal["unresolved", "suggested", "resolved"]

EQUATION_LINK_STATUS_UNRESOLVED: EquationLinkStatus = "unresolved"
EQUATION_LINK_STATUS_LINKED_STATEMENT: EquationLinkStatus = "linked_statement"
EQUATION_LINK_STATUS_LINKED_BBOX_ONLY: EquationLinkStatus = "linked_bbox_only"
EQUATION_LINK_STATUS_LINKED_EQUATION: EquationLinkStatus = "linked_equation"

EQUATION_LINK_SUCCESS_STATUSES = frozenset(
    {
        EQUATION_LINK_STATUS_LINKED_STATEMENT,
        EQUATION_LINK_STATUS_LINKED_BBOX_ONLY,
        EQUATION_LINK_STATUS_LINKED_EQUATION,
    }
)
EQUATION_LINK_STATUSES = frozenset(
    {
        EQUATION_LINK_STATUS_UNRESOLVED,
        EQUATION_LINK_STATUS_LINKED_STATEMENT,
        EQUATION_LINK_STATUS_LINKED_BBOX_ONLY,
        EQUATION_LINK_STATUS_LINKED_EQUATION,
    }
)
_SEMANTIC_STATUSES = frozenset(
    {"unresolved", "ambiguous", "resolved_owner", "resolved_target"}
)
_GEOMETRY_EXACTNESS = frozenset({"exact_bbox", "inferred_bbox", "owner_region", "none"})


class EquationLinkPayloadError(ValueError):
    """A stored equation-link payload is malformed or contradictory."""


@dataclass(frozen=True, slots=True)
class EquationLabelMatch:
    """Legacy per-label geometry view derived from canonical results."""

    equation_label: str
    source: str
    bbox_refs: tuple[dict[str, Any], ...] = ()
    statement_indices: tuple[int, ...] = ()

    def to_payload(self) -> dict[str, Any]:
        return {
            "equation_label": self.equation_label,
            "source": self.source,
            "bbox_refs": [dict(item) for item in self.bbox_refs],
            "statement_indices": list(self.statement_indices),
        }


@dataclass(frozen=True, slots=True)
class EquationSemanticResolution:
    """Canonical semantic identity, owner, and retained owner suggestions."""

    status: EquationSemanticStatus
    method: str
    owner_statement_index: int | None = None
    owner_statement_id: str | None = None
    target_identity: dict[str, Any] | None = None
    alternatives: tuple[dict[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if self.status not in _SEMANTIC_STATUSES:
            raise ValueError("unknown equation semantic status")
        if not isinstance(self.method, str) or not self.method:
            raise ValueError("equation semantic method must be non-empty")
        if self.owner_statement_index is not None and (
            not isinstance(self.owner_statement_index, int)
            or isinstance(self.owner_statement_index, bool)
            or self.owner_statement_index < 0
        ):
            raise ValueError("equation owner index must be non-negative")
        if self.owner_statement_id is not None and (
            not isinstance(self.owner_statement_id, str) or not self.owner_statement_id
        ):
            raise ValueError("equation owner id must be a non-empty string")
        if self.target_identity is not None and not isinstance(
            self.target_identity, dict
        ):
            raise ValueError("equation target identity must be an object")
        if not isinstance(self.alternatives, tuple) or any(
            not isinstance(item, dict) for item in self.alternatives
        ):
            raise ValueError("equation owner alternatives must be typed objects")

        has_owner = (
            self.owner_statement_index is not None
            or self.owner_statement_id is not None
        )
        if self.status == "resolved_owner" and not has_owner:
            raise ValueError("resolved equation owner requires stable owner identity")
        if self.status != "resolved_owner" and self.owner_statement_index is not None:
            raise ValueError("only resolved-owner evidence may carry an owner index")
        if self.status == "resolved_target" and self.target_identity is None:
            raise ValueError("resolved equation target requires target identity")
        if (
            self.status in {"unresolved", "ambiguous"}
            and self.target_identity is not None
        ):
            raise ValueError("unresolved equation semantics cannot carry a target")
        if self.status == "ambiguous" and not self.alternatives:
            raise ValueError("ambiguous equation semantics require candidates")
        if self.status == "unresolved" and self.alternatives:
            raise ValueError("retained owner candidates require ambiguous status")

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"status": self.status, "method": self.method}
        if self.owner_statement_index is not None:
            payload["owner_statement_index"] = self.owner_statement_index
        if self.owner_statement_id is not None:
            payload["owner_statement_id"] = self.owner_statement_id
        if self.target_identity is not None:
            payload["target_identity"] = dict(self.target_identity)
        if self.alternatives:
            payload["alternatives"] = [dict(item) for item in self.alternatives]
        return payload


@dataclass(frozen=True, slots=True)
class EquationGeometryResolution:
    """Canonical exact, approximate, owner-region, or absent geometry."""

    exactness: EquationGeometryExactness
    method: str
    bbox_refs: tuple[dict[str, Any], ...] = ()
    owner_regions: tuple[dict[str, Any], ...] = ()
    label_occurrence_count: int = 0
    marker_omitted: bool = False
    status: EquationGeometryStatus | None = None

    def __post_init__(self) -> None:
        if self.exactness not in _GEOMETRY_EXACTNESS:
            raise ValueError("unknown equation geometry exactness")
        if not isinstance(self.method, str) or not self.method:
            raise ValueError("equation geometry method must be non-empty")
        for field_name, values in (
            ("bbox refs", self.bbox_refs),
            ("owner regions", self.owner_regions),
        ):
            if not isinstance(values, tuple) or any(
                not isinstance(item, dict) for item in values
            ):
                raise ValueError(
                    f"equation geometry {field_name} must be typed objects"
                )
        if (
            not isinstance(self.label_occurrence_count, int)
            or isinstance(self.label_occurrence_count, bool)
            or self.label_occurrence_count < 0
        ):
            raise ValueError("equation label occurrence count must be non-negative")
        if not isinstance(self.marker_omitted, bool):
            raise ValueError("equation marker-omitted state must be boolean")
        status = self.status
        if status is None:
            status = (
                "unresolved"
                if self.exactness == "none"
                else "suggested"
                if self.method.startswith("global_")
                else "resolved"
            )
            object.__setattr__(self, "status", status)
        if status not in {"unresolved", "suggested", "resolved"}:
            raise ValueError("unknown equation geometry status")
        if self.exactness in {"exact_bbox", "inferred_bbox"} and not self.bbox_refs:
            raise ValueError("bbox geometry requires bbox refs")
        if self.exactness == "owner_region" and not self.owner_regions:
            raise ValueError("owner-region geometry requires owner regions")
        if self.exactness == "none" and (self.bbox_refs or self.owner_regions):
            raise ValueError("absent geometry cannot carry regions")
        if self.exactness != "owner_region" and self.owner_regions:
            raise ValueError("only owner-region geometry may carry owner regions")
        if (status == "unresolved") != (self.exactness == "none"):
            raise ValueError("geometry status contradicts geometry availability")
        if self.exactness == "owner_region" and status != "resolved":
            raise ValueError("owner-region geometry must be confirmed")

    @property
    def is_available(self) -> bool:
        return self.exactness != "none"

    @property
    def used_global_fallback(self) -> bool:
        return self.method.startswith("global_")

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "status": self.status,
            "exactness": self.exactness,
            "method": self.method,
        }
        if self.bbox_refs:
            payload["bbox_refs"] = [dict(item) for item in self.bbox_refs]
        if self.owner_regions:
            payload["owner_regions"] = [dict(item) for item in self.owner_regions]
        if self.label_occurrence_count:
            payload["label_occurrence_count"] = self.label_occurrence_count
        if self.marker_omitted:
            payload["marker_omitted"] = True
        return payload


@dataclass(frozen=True, slots=True)
class EquationLink:
    """Independent canonical semantic and geometry outcomes for one reference."""

    semantic_resolution: EquationSemanticResolution
    geometry_resolution: EquationGeometryResolution
    equation_labels: tuple[str, ...] = ()
    search_mode: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.semantic_resolution, EquationSemanticResolution):
            raise ValueError("equation link requires typed semantic resolution")
        if not isinstance(self.geometry_resolution, EquationGeometryResolution):
            raise ValueError("equation link requires typed geometry resolution")
        if not isinstance(self.equation_labels, tuple) or any(
            not isinstance(label, str) or not label for label in self.equation_labels
        ):
            raise ValueError("equation labels must be non-empty strings")
        if len(set(self.equation_labels)) != len(self.equation_labels):
            raise ValueError("equation labels must be unique")
        if not isinstance(self.search_mode, str):
            raise ValueError("equation search mode must be a string")
        if (
            self.geometry_resolution.exactness == "owner_region"
            and self.semantic_resolution.status != "resolved_owner"
        ):
            raise ValueError("owner-region geometry requires a resolved owner")

    @classmethod
    def unresolved(
        cls,
        *,
        equation_labels: list[str] | tuple[str, ...],
        search_mode: str,
        semantic_resolution: EquationSemanticResolution | None = None,
        geometry_resolution: EquationGeometryResolution | None = None,
    ) -> EquationLink:
        link = cls(
            semantic_resolution=semantic_resolution
            or EquationSemanticResolution("unresolved", "legacy_unresolved"),
            geometry_resolution=geometry_resolution
            or EquationGeometryResolution("none", "legacy_none"),
            equation_labels=tuple(equation_labels),
            search_mode=search_mode,
        )
        if link.status != "unresolved":
            raise ValueError("unresolved factory requires absent semantic and geometry")
        return link

    @classmethod
    def linked_statement(
        cls,
        *,
        equation_labels: list[str] | tuple[str, ...],
        search_mode: str,
        semantic_resolution: EquationSemanticResolution,
        geometry_resolution: EquationGeometryResolution,
    ) -> EquationLink:
        link = cls(
            semantic_resolution=semantic_resolution,
            geometry_resolution=geometry_resolution,
            equation_labels=tuple(equation_labels),
            search_mode=search_mode,
        )
        if link.status != "linked_statement":
            raise ValueError("linked-statement factory requires a resolved owner")
        return link

    @classmethod
    def linked_bbox_only(
        cls,
        *,
        equation_labels: list[str] | tuple[str, ...],
        search_mode: str,
        semantic_resolution: EquationSemanticResolution,
        geometry_resolution: EquationGeometryResolution,
    ) -> EquationLink:
        link = cls(
            semantic_resolution=semantic_resolution,
            geometry_resolution=geometry_resolution,
            equation_labels=tuple(equation_labels),
            search_mode=search_mode,
        )
        if link.status != "linked_bbox_only":
            raise ValueError("bbox-only factory requires geometry without owner")
        return link

    @classmethod
    def linked_equation(
        cls,
        *,
        equation_labels: list[str] | tuple[str, ...],
        search_mode: str,
        semantic_resolution: EquationSemanticResolution,
        geometry_resolution: EquationGeometryResolution,
    ) -> EquationLink:
        link = cls(
            semantic_resolution=semantic_resolution,
            geometry_resolution=geometry_resolution,
            equation_labels=tuple(equation_labels),
            search_mode=search_mode,
        )
        if link.status != "linked_equation":
            raise ValueError("linked-equation factory requires a resolved target")
        return link

    @property
    def status(self) -> EquationLinkStatus:
        semantic = self.semantic_resolution
        if semantic.status == "resolved_owner":
            return EQUATION_LINK_STATUS_LINKED_STATEMENT
        if semantic.status == "resolved_target":
            return EQUATION_LINK_STATUS_LINKED_EQUATION
        if self.geometry_resolution.status == "resolved":
            return EQUATION_LINK_STATUS_LINKED_BBOX_ONLY
        return EQUATION_LINK_STATUS_UNRESOLVED

    @property
    def linked_statement_indices(self) -> list[int]:
        owner = self.semantic_resolution.owner_statement_index
        return [owner] if owner is not None else []

    @property
    def linked_bbox_refs(self) -> list[dict[str, Any]]:
        # The shipped flat contract populated this alias only for bbox-only links.
        # Statement/equation links exposed the same geometry through
        # ``equation_bbox_matches`` instead.
        if not self.is_bbox_only:
            return []
        return [dict(item) for item in self.geometry_resolution.bbox_refs]

    @property
    def equation_bbox_matches(self) -> list[EquationLabelMatch]:
        owner_indices = tuple(self.linked_statement_indices)
        refs = self.geometry_resolution.bbox_refs
        source = (
            "statement_equations_fallback"
            if self.geometry_resolution.exactness == "none"
            and self.semantic_resolution.method == "exact_statement_equation_registry"
            else self.geometry_resolution.method
        )
        return [
            EquationLabelMatch(
                equation_label=label,
                source=source,
                bbox_refs=refs,
                statement_indices=owner_indices,
            )
            for label in self.equation_labels
        ]

    @property
    def is_success(self) -> bool:
        return self.status in EQUATION_LINK_SUCCESS_STATUSES

    @property
    def is_bbox_only(self) -> bool:
        return self.status == EQUATION_LINK_STATUS_LINKED_BBOX_ONLY

    def to_payload(self) -> dict[str, Any]:
        """Serialize sparse canonical v1 state without legacy aliases."""
        payload: dict[str, Any] = {
            "schema_version": EQUATION_LINK_SCHEMA_VERSION,
            "semantic_resolution": self.semantic_resolution.to_payload(),
            "geometry_resolution": self.geometry_resolution.to_payload(),
        }
        if self.equation_labels:
            payload["equation_labels"] = list(self.equation_labels)
        if self.search_mode:
            payload["search_mode"] = self.search_mode
        return payload

    def to_compatibility_payload(self) -> dict[str, Any]:
        """Project the shipped flat fields from canonical truth."""
        payload = self.to_payload()
        payload.update(
            {
                "status": self.status,
                "statement_anchor_bboxes": [],
                "equation_bbox_matches": [
                    match.to_payload() for match in self.equation_bbox_matches
                ],
                "linked_statement_indices": self.linked_statement_indices,
                "linked_bbox_refs": self.linked_bbox_refs,
            }
        )
        return payload


def _strict_string(value: object, *, field_name: str) -> str:
    if not isinstance(value, str) or not value:
        raise EquationLinkPayloadError(f"{field_name} must be a non-empty string")
    return value


def _strict_optional_string(value: object, *, field_name: str) -> str | None:
    if value is None:
        return None
    return _strict_string(value, field_name=field_name)


def _strict_optional_index(value: object, *, field_name: str) -> int | None:
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise EquationLinkPayloadError(f"{field_name} must be non-negative")
    return value


def _strict_dict(value: object, *, field_name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise EquationLinkPayloadError(f"{field_name} must be an object")
    return dict(value)


def _strict_dict_list(value: object, *, field_name: str) -> list[dict[str, Any]]:
    if not isinstance(value, list) or any(
        not isinstance(item, Mapping) for item in value
    ):
        raise EquationLinkPayloadError(f"{field_name} must be a list of objects")
    return [dict(cast(Mapping[str, Any], item)) for item in value]


def _strict_int_list(value: object, *, field_name: str) -> list[int]:
    if not isinstance(value, list) or any(
        not isinstance(item, int) or isinstance(item, bool) or item < 0
        for item in value
    ):
        raise EquationLinkPayloadError(
            f"{field_name} must be a list of non-negative integers"
        )
    return cast(list[int], list(value))


def _semantic_resolution_from_payload(value: object) -> EquationSemanticResolution:
    if not isinstance(value, Mapping):
        raise EquationLinkPayloadError("semantic_resolution must be an object")
    allowed = {
        "status",
        "method",
        "owner_statement_index",
        "owner_statement_id",
        "target_identity",
        "alternatives",
        # Historical audit-only fields accepted but deliberately discarded.
        "locality_facts",
        "locality_selected",
    }
    if set(value) - allowed:
        raise EquationLinkPayloadError("semantic_resolution has unknown fields")
    status = value.get("status")
    if status not in _SEMANTIC_STATUSES:
        raise EquationLinkPayloadError("semantic_resolution has invalid status")
    target = value.get("target_identity")
    alternatives = value.get("alternatives", [])
    if not isinstance(alternatives, list):
        raise EquationLinkPayloadError("semantic alternatives must be a list")
    try:
        return EquationSemanticResolution(
            status=cast(EquationSemanticStatus, status),
            method=_strict_string(
                value.get("method"), field_name="semantic_resolution.method"
            ),
            owner_statement_index=_strict_optional_index(
                value.get("owner_statement_index"),
                field_name="semantic_resolution.owner_statement_index",
            ),
            owner_statement_id=_strict_optional_string(
                value.get("owner_statement_id"),
                field_name="semantic_resolution.owner_statement_id",
            ),
            target_identity=(
                _strict_dict(target, field_name="semantic_resolution.target_identity")
                if target is not None
                else None
            ),
            alternatives=tuple(
                _strict_dict(item, field_name="semantic_resolution.alternative")
                for item in alternatives
            ),
        )
    except ValueError as exc:
        raise EquationLinkPayloadError(str(exc)) from exc


def _geometry_resolution_from_payload(
    value: object,
    *,
    require_status: bool,
) -> EquationGeometryResolution:
    if not isinstance(value, Mapping):
        raise EquationLinkPayloadError("geometry_resolution must be an object")
    allowed = {
        "exactness",
        "status",
        "method",
        "bbox_refs",
        "owner_regions",
        "label_occurrence_count",
        "marker_omitted",
        # Historical stats-only fields accepted but deliberately discarded.
        "global_fallback",
        "excluded_source_count",
    }
    if set(value) - allowed:
        raise EquationLinkPayloadError("geometry_resolution has unknown fields")
    exactness = value.get("exactness")
    if exactness not in _GEOMETRY_EXACTNESS:
        raise EquationLinkPayloadError("geometry_resolution has invalid exactness")
    status = value.get("status")
    if require_status and status is None:
        raise EquationLinkPayloadError("geometry_resolution.status is required")
    if status is not None and status not in {"unresolved", "suggested", "resolved"}:
        raise EquationLinkPayloadError("geometry_resolution has invalid status")
    occurrence_count = value.get("label_occurrence_count", 0)
    if (
        not isinstance(occurrence_count, int)
        or isinstance(occurrence_count, bool)
        or occurrence_count < 0
    ):
        raise EquationLinkPayloadError("label_occurrence_count must be non-negative")
    marker_omitted = value.get("marker_omitted", False)
    if not isinstance(marker_omitted, bool):
        raise EquationLinkPayloadError("marker_omitted must be boolean")
    bbox_refs = value.get("bbox_refs", [])
    owner_regions = value.get("owner_regions", [])
    try:
        return EquationGeometryResolution(
            exactness=cast(EquationGeometryExactness, exactness),
            method=_strict_string(
                value.get("method"), field_name="geometry_resolution.method"
            ),
            bbox_refs=tuple(
                _strict_dict_list(bbox_refs, field_name="geometry_resolution.bbox_refs")
            ),
            owner_regions=tuple(
                _strict_dict_list(
                    owner_regions, field_name="geometry_resolution.owner_regions"
                )
            ),
            label_occurrence_count=occurrence_count,
            marker_omitted=marker_omitted,
            status=cast(EquationGeometryStatus | None, status),
        )
    except ValueError as exc:
        raise EquationLinkPayloadError(str(exc)) from exc


def _legacy_semantic_resolution(
    payload: Mapping[str, object],
) -> EquationSemanticResolution:
    indices = _strict_int_list(
        payload.get("linked_statement_indices", []),
        field_name="linked_statement_indices",
    )
    if not indices:
        return EquationSemanticResolution("unresolved", "legacy_unresolved")
    return EquationSemanticResolution(
        "resolved_owner",
        "legacy_linked_statement",
        owner_statement_index=indices[0],
        alternatives=tuple({"owner_statement_index": index} for index in indices[1:]),
    )


def _legacy_geometry_resolution(
    payload: Mapping[str, object],
) -> EquationGeometryResolution:
    refs = _strict_dict_list(
        payload.get("linked_bbox_refs", []), field_name="linked_bbox_refs"
    )
    if not refs and "equation_bbox_matches" in payload:
        matches = payload["equation_bbox_matches"]
        if not isinstance(matches, list):
            raise EquationLinkPayloadError("equation_bbox_matches must be a list")
        for match in matches:
            match_payload = _strict_legacy_match(match)
            refs.extend(cast(list[dict[str, Any]], match_payload["bbox_refs"]))
    refs = _dedupe_bbox_refs(refs)
    return EquationGeometryResolution(
        "exact_bbox" if refs else "none",
        "legacy_bbox" if refs else "legacy_none",
        bbox_refs=tuple(refs),
        label_occurrence_count=len(refs),
    )


def _legacy_status_from_payload(
    payload: Mapping[str, object],
) -> EquationLinkStatus | None:
    if "status" not in payload:
        return None
    status = payload["status"]
    if status not in EQUATION_LINK_STATUSES:
        raise EquationLinkPayloadError("equation link status is invalid")
    return cast(EquationLinkStatus, status)


def _strict_legacy_match(value: object) -> dict[str, Any]:
    item = _strict_dict(value, field_name="equation_bbox_match")
    return {
        "equation_label": _strict_string(
            item.get("equation_label"),
            field_name="equation_bbox_match.equation_label",
        ),
        "source": _strict_string(
            item.get("source"), field_name="equation_bbox_match.source"
        ),
        "bbox_refs": _strict_dict_list(
            item.get("bbox_refs", []),
            field_name="equation_bbox_match.bbox_refs",
        ),
        "statement_indices": _strict_int_list(
            item.get("statement_indices", []),
            field_name="equation_bbox_match.statement_indices",
        ),
    }


def _validate_legacy_aliases(
    payload: Mapping[str, object],
    link: EquationLink,
    *,
    validate_arrays: bool,
    strict_projection: bool,
) -> None:
    legacy_status = _legacy_status_from_payload(payload)
    legacy_suggested_projection = _is_legacy_suggested_bbox_projection(
        payload,
        link,
        legacy_status=legacy_status,
        strict_projection=strict_projection,
    )
    if (
        legacy_status is not None
        and legacy_status != link.status
        and not legacy_suggested_projection
    ):
        raise EquationLinkPayloadError("legacy status contradicts canonical outcomes")
    if "statement_anchor_bboxes" in payload:
        anchors = _strict_dict_list(
            payload["statement_anchor_bboxes"],
            field_name="statement_anchor_bboxes",
        )
        if strict_projection and anchors:
            raise EquationLinkPayloadError(
                "v1 compatibility projection cannot carry statement anchors"
            )
    parsed_matches: list[dict[str, Any]] | None = None
    if "equation_bbox_matches" in payload:
        matches_value = payload["equation_bbox_matches"]
        if not isinstance(matches_value, list):
            raise EquationLinkPayloadError("equation_bbox_matches must be a list")
        parsed_matches = [_strict_legacy_match(item) for item in matches_value]
    # Purely legacy payloads use these arrays to construct the canonical
    # outcomes, so they cannot also be treated as a second truth to compare.
    # Dual-form v1 payloads, by contrast, must agree exactly.
    if not validate_arrays:
        return
    if "linked_statement_indices" in payload:
        indices = _strict_int_list(
            payload["linked_statement_indices"],
            field_name="linked_statement_indices",
        )
        if indices != link.linked_statement_indices:
            raise EquationLinkPayloadError("legacy owner indices contradict semantics")
    if "linked_bbox_refs" in payload:
        refs = _strict_dict_list(
            payload["linked_bbox_refs"], field_name="linked_bbox_refs"
        )
        if (
            strict_projection
            and refs != link.linked_bbox_refs
            and not legacy_suggested_projection
        ):
            raise EquationLinkPayloadError("legacy bbox refs contradict geometry")
        if not strict_projection and _bbox_identity_set(refs) != _bbox_identity_set(
            link.linked_bbox_refs
        ):
            raise EquationLinkPayloadError("legacy bbox refs contradict geometry")
    if parsed_matches is not None:
        expected_matches = [match.to_payload() for match in link.equation_bbox_matches]
        if strict_projection and parsed_matches != expected_matches:
            raise EquationLinkPayloadError(
                "legacy bbox matches contradict canonical outcomes"
            )
        match_refs: list[dict[str, Any]] = []
        match_owners: set[int] = set()
        for item in parsed_matches:
            match_refs.extend(cast(list[dict[str, Any]], item["bbox_refs"]))
            match_owners.update(cast(list[int], item["statement_indices"]))
        if _bbox_identity_set(match_refs) != _bbox_identity_set(
            link.geometry_resolution.bbox_refs
        ):
            raise EquationLinkPayloadError("legacy bbox matches contradict geometry")
        if parsed_matches and match_owners != set(link.linked_statement_indices):
            raise EquationLinkPayloadError("legacy bbox matches contradict semantics")


def _is_legacy_suggested_bbox_projection(
    payload: Mapping[str, object],
    link: EquationLink,
    *,
    legacy_status: EquationLinkStatus | None,
    strict_projection: bool,
) -> bool:
    """Recognize the formerly shipped success alias for canonical suggestions."""

    if (
        not strict_projection
        or legacy_status != EQUATION_LINK_STATUS_LINKED_BBOX_ONLY
        or link.status != EQUATION_LINK_STATUS_UNRESOLVED
        or link.geometry_resolution.status != "suggested"
        or "linked_bbox_refs" not in payload
    ):
        return False
    refs = _strict_dict_list(
        payload["linked_bbox_refs"],
        field_name="linked_bbox_refs",
    )
    return refs == [dict(item) for item in link.geometry_resolution.bbox_refs]


def equation_link_from_payload(payload: object) -> EquationLink | None:
    """Hydrate legacy or canonical payloads, rejecting malformed dual truth."""
    if payload is None:
        return None
    if not isinstance(payload, Mapping):
        raise EquationLinkPayloadError("equation link payload must be an object")

    version = payload.get("schema_version")
    if version is not None and version != EQUATION_LINK_SCHEMA_VERSION:
        raise EquationLinkPayloadError("unsupported equation link schema version")
    if version == EQUATION_LINK_SCHEMA_VERSION:
        allowed = {
            "schema_version",
            "semantic_resolution",
            "geometry_resolution",
            "equation_labels",
            "search_mode",
            # Explicit compatibility projection may accompany canonical v1.
            "status",
            "statement_anchor_bboxes",
            "equation_bbox_matches",
            "linked_statement_indices",
            "linked_bbox_refs",
        }
        if set(payload) - allowed:
            raise EquationLinkPayloadError("equation link v1 has unknown fields")

    has_semantic = "semantic_resolution" in payload
    has_geometry = "geometry_resolution" in payload
    if has_semantic != has_geometry:
        raise EquationLinkPayloadError(
            "semantic and geometry resolutions must be present together"
        )
    semantic = (
        _semantic_resolution_from_payload(payload["semantic_resolution"])
        if has_semantic
        else _legacy_semantic_resolution(payload)
    )
    geometry = (
        _geometry_resolution_from_payload(
            payload["geometry_resolution"],
            require_status=version == EQUATION_LINK_SCHEMA_VERSION,
        )
        if has_geometry
        else _legacy_geometry_resolution(payload)
    )

    labels_value = payload.get("equation_labels", [])
    if not isinstance(labels_value, list) or any(
        not isinstance(item, str) or not item for item in labels_value
    ):
        raise EquationLinkPayloadError("equation_labels must be non-empty strings")
    search_mode = payload.get("search_mode", "")
    if not isinstance(search_mode, str):
        raise EquationLinkPayloadError("search_mode must be a string")
    try:
        link = EquationLink(
            semantic_resolution=semantic,
            geometry_resolution=geometry,
            equation_labels=tuple(cast(list[str], labels_value)),
            search_mode=search_mode,
        )
    except ValueError as exc:
        raise EquationLinkPayloadError(str(exc)) from exc
    _validate_legacy_aliases(
        payload,
        link,
        validate_arrays=has_semantic,
        strict_projection=version == EQUATION_LINK_SCHEMA_VERSION,
    )
    return link


def equation_link_status(payload: object) -> EquationLinkStatus | None:
    if not isinstance(payload, Mapping):
        return None
    status = payload.get("status")
    if status in EQUATION_LINK_STATUSES:
        return cast(EquationLinkStatus, status)
    if payload.get("schema_version") == EQUATION_LINK_SCHEMA_VERSION:
        try:
            link = equation_link_from_payload(payload)
        except EquationLinkPayloadError:
            return None
        return link.status if link is not None else None
    return None


def equation_link_is_success(payload: object) -> bool:
    return equation_link_status(payload) in EQUATION_LINK_SUCCESS_STATUSES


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
        normalized = canonical_equation_label(
            item
        ) or normalize_reference_label_canonical(item)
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


def _bbox_identity_set(refs: Sequence[Mapping[str, Any]]) -> set[tuple[Any, ...]]:
    return {equation_bbox_ref_identity_key(ref) for ref in refs}


def _dedupe_bbox_refs(refs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for ref in refs:
        key = equation_bbox_ref_identity_key(ref)
        if key in seen:
            continue
        seen.add(key)
        output.append(dict(ref))
    return output


__all__ = [
    "EQUATION_LINK_SCHEMA_VERSION",
    "EQUATION_LINK_STATUSES",
    "EQUATION_LINK_SUCCESS_STATUSES",
    "EquationGeometryResolution",
    "EquationLabelMatch",
    "EquationLink",
    "EquationLinkPayloadError",
    "EquationSemanticResolution",
    "equation_bbox_ref_identity_key",
    "equation_link_from_payload",
    "equation_link_is_bbox_only",
    "equation_link_is_success",
    "equation_link_labels",
    "equation_link_status",
]
