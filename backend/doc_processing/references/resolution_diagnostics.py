"""Versioned absolute-reference diagnostics with legacy transport hydration."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from typing import Any

ABSOLUTE_RESOLUTION_DIAGNOSTIC_VERSION = "absolute-reference-resolution-v1"


def _strict_int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    return value if isinstance(value, int) else None


def _valid_current_envelope(payload: Mapping[str, Any]) -> bool:
    identity = payload.get("identity")
    mention_context = payload.get("mention_context")
    guards = payload.get("guards")
    outcome = payload.get("outcome")
    candidates = payload.get("candidates")
    if (
        not isinstance(identity, Mapping)
        or not isinstance(mention_context, Mapping)
        or not isinstance(guards, Mapping)
        or not isinstance(outcome, Mapping)
        or not isinstance(candidates, list)
    ):
        return False

    selected = outcome.get("selected_index")
    if selected is not None and _strict_int(selected) is None:
        return False
    reason = outcome.get("reason")
    if not isinstance(reason, str) or not reason:
        return False

    seen_indices: set[int] = set()
    selected_rank: int | None = None
    for candidate in candidates:
        if not isinstance(candidate, Mapping):
            return False
        index = _strict_int(candidate.get("index"))
        rank = _strict_int(candidate.get("rank"))
        signed_distance = candidate.get("signed_distance")
        rejection_reason = candidate.get("rejection_reason")
        if (
            index is None
            or index < 0
            or index in seen_indices
            or rank is None
            or rank < 1
            or (signed_distance is not None and _strict_int(signed_distance) is None)
            or (rejection_reason is not None and not isinstance(rejection_reason, str))
        ):
            return False
        seen_indices.add(index)
        if index == selected:
            if rejection_reason is not None:
                return False
            selected_rank = rank
        elif rejection_reason is None:
            return False
    return selected is None or (selected in seen_indices and selected_rank == 1)


def hydrate_candidate_resolution_diagnostics(
    value: object,
) -> tuple[dict[str, Any], ...]:
    """Hydrate legacy rows and reject unknown or contradictory envelopes.

    Legacy flat candidate dictionaries had no schema version and remain an
    opaque transport contract. Versioned envelopes are retained only when their
    selected identity and rank reconcile; diagnostics never create resolution.
    """

    if not isinstance(value, list):
        return ()
    hydrated: list[dict[str, Any]] = []
    for item in value:
        if not isinstance(item, Mapping):
            continue
        version = item.get("schema_version")
        if version is None:
            hydrated.append(deepcopy(dict(item)))
        elif (
            version == ABSOLUTE_RESOLUTION_DIAGNOSTIC_VERSION
            and _valid_current_envelope(item)
        ):
            hydrated.append(deepcopy(dict(item)))
    return tuple(hydrated)


__all__ = [
    "ABSOLUTE_RESOLUTION_DIAGNOSTIC_VERSION",
    "hydrate_candidate_resolution_diagnostics",
]
