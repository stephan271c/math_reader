from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from doc_processing.latex_utils.references.normalization import (
    normalize_reference_label_canonical,
)

from .mention_contracts import ReferenceMention
from .contracts import (
    REFERENCE_RESOLUTION_STATUSES,
    ReferenceResolutionResult,
    ReferenceTarget,
)
from .target_index import ReferenceTargetIndex


@dataclass(frozen=True, slots=True)
class ReferenceResolutionPolicy:
    reference_scope: str = "math"
    aux_compile_available: bool = True
    allow_non_math_targets: bool = False


def _result(
    mention: ReferenceMention,
    status: str,
    *,
    target: ReferenceTarget | None = None,
    reason: str | None = None,
    candidates: list[ReferenceTarget] | None = None,
    metadata: Mapping[str, object] | None = None,
) -> ReferenceResolutionResult:
    if status not in REFERENCE_RESOLUTION_STATUSES:
        raise ValueError(f"unknown reference resolution status: {status!r}")
    if status == "linked":
        if target is None:
            raise ValueError("linked reference resolution requires a target")
        candidate_targets = tuple(candidates or (target,))
        candidate_count = max(len(candidate_targets), 1)
    else:
        if target is not None:
            raise ValueError(f"{status} reference resolution must not carry a target")
        candidate_targets = tuple(candidates or ())
        candidate_count = len(candidate_targets)
    return ReferenceResolutionResult(
        mention=mention,
        status=status,  # type: ignore[arg-type]
        target=target,
        reason=reason,
        candidate_count=candidate_count,
        candidate_targets=candidate_targets,
        metadata=metadata or {},
    )


def _choose(
    mention: ReferenceMention,
    candidates: list[ReferenceTarget],
    *,
    metadata: Mapping[str, object] | None = None,
) -> ReferenceResolutionResult | None:
    if len(candidates) == 1:
        return _result(
            mention,
            "linked",
            target=candidates[0],
            reason="resolved",
            metadata=metadata,
        )
    if len(candidates) > 1:
        return _result(
            mention,
            "unlinked",
            reason="ambiguous",
            candidates=candidates,
            metadata=metadata,
        )
    return None


def _dedupe_targets(candidates: list[ReferenceTarget]) -> list[ReferenceTarget]:
    seen: set[tuple[str, int, str | None, str | None]] = set()
    deduped: list[ReferenceTarget] = []
    for candidate in candidates:
        key = (
            candidate.target_kind,
            candidate.index,
            candidate.label,
            candidate.display_text,
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(candidate)
    return deduped


def _resolve_non_math_label(
    mention: ReferenceMention,
    label_key: str,
    targets: ReferenceTargetIndex,
    policy: ReferenceResolutionPolicy,
) -> ReferenceResolutionResult | None:
    scope_reason = targets.non_math_label_scopes.get(label_key)
    if scope_reason is None:
        return None

    metadata = {"scope_reason": scope_reason}
    if policy.reference_scope == "math" and not policy.allow_non_math_targets:
        return _result(
            mention,
            "out_of_scope",
            reason="out_of_scope",
            candidates=targets.non_math_objects_by_label.get(label_key, []),
            metadata=metadata,
        )

    result = _choose(
        mention,
        targets.non_math_objects_by_label.get(label_key, []),
        metadata=metadata,
    )
    if result is not None:
        return result
    return _result(
        mention,
        "out_of_scope",
        reason="out_of_scope",
        metadata=metadata,
    )


def _aux_equation_target(label_key: str, display_number: str) -> ReferenceTarget:
    candidate = {
        "display_numbers": [display_number],
        "latex_labels": [label_key],
        "source_file": "_aux",
        "source_file_rel": "_aux",
        "line_number": 0,
        "line_context": {"prev": "", "line": "", "next": ""},
        "content_excerpt": "",
    }
    return ReferenceTarget(
        target_kind="equation",
        index=-1,
        label=label_key,
        locator=display_number,
        display_text=display_number,
        payload={"candidate": candidate, "provenance": "aux_label"},
    )


def _casefold_unique(value: str, exact_keys: Mapping[str, object]) -> list[str]:
    matches = [key for key in exact_keys if key.casefold() == value.casefold()]
    return matches if len(matches) == 1 else matches


def _bib_candidate_keys(
    citation_item: str,
    exact_keys: Mapping[str, object],
    marker_to_bib_keys: Mapping[str, list[str]],
) -> list[str]:
    if citation_item in exact_keys:
        return [citation_item]
    casefold_candidates = _casefold_unique(citation_item, exact_keys)
    if len(casefold_candidates) == 1:
        return casefold_candidates
    if citation_item.isdigit() and citation_item in marker_to_bib_keys:
        return marker_to_bib_keys[citation_item]
    if citation_item.startswith("[") and citation_item.endswith("]"):
        token = citation_item.strip("[]")
        if token in exact_keys:
            return [token]
        return _casefold_unique(token, exact_keys)
    return casefold_candidates


def _resolve_semantic(
    mention: ReferenceMention,
    targets: ReferenceTargetIndex,
) -> ReferenceResolutionResult:
    citation_item = mention.citation_items[0] if mention.citation_items else None
    if not citation_item:
        return _result(mention, "unlinked", reason="not_found")

    source_keys = _bib_candidate_keys(
        citation_item,
        targets.bibliography_by_key,
        {},
    )
    if len(source_keys) == 1 and source_keys[0] in targets.bibliography_by_key:
        return _result(
            mention,
            "linked",
            target=targets.bibliography_by_key[source_keys[0]],
            reason="resolved",
        )
    if len(source_keys) > 1:
        return _result(
            mention,
            "unlinked",
            reason="ambiguous",
            candidates=[
                targets.bibliography_by_key[key]
                for key in source_keys
                if key in targets.bibliography_by_key
            ],
        )

    aux_keys = _bib_candidate_keys(
        citation_item,
        targets.aux_bibliography_by_key,
        targets.marker_to_bib_keys,
    )
    if len(aux_keys) == 1 and aux_keys[0] in targets.aux_bibliography_by_key:
        return _result(
            mention,
            "linked",
            target=targets.aux_bibliography_by_key[aux_keys[0]],
            reason="resolved",
        )
    if len(aux_keys) > 1:
        return _result(
            mention,
            "unlinked",
            reason="ambiguous",
            candidates=[
                targets.aux_bibliography_by_key[key]
                for key in aux_keys
                if key in targets.aux_bibliography_by_key
            ],
        )
    return _result(mention, "unlinked", reason="not_found")


def _resolve_aux_number_labels(
    mention: ReferenceMention,
    eq_label: str,
    aux_label_keys: list[str],
    targets: ReferenceTargetIndex,
) -> ReferenceResolutionResult | None:
    statement_candidates: list[ReferenceTarget] = []
    for label_key in aux_label_keys:
        statement_candidates.extend(targets.by_label.get(label_key, []))
    result = _choose(mention, _dedupe_targets(statement_candidates))
    if result is not None:
        return result

    statement_equation_candidates: list[ReferenceTarget] = []
    for label_key in aux_label_keys:
        statement_equation_candidates.extend(
            targets.by_equation_label.get(label_key, [])
        )
    result = _choose(mention, _dedupe_targets(statement_equation_candidates))
    if result is not None:
        return result

    equation_candidates: list[ReferenceTarget] = []
    for label_key in aux_label_keys:
        for target in targets.equation_by_label.get(label_key, []):
            equation_candidates.append(
                ReferenceTarget(
                    target_kind=target.target_kind,
                    index=target.index,
                    statement_index=target.statement_index,
                    label=label_key,
                    locator=eq_label,
                    display_text=eq_label,
                    payload=target.payload,
                )
            )
    result = _choose(mention, _dedupe_targets(equation_candidates))
    if result is not None:
        return result

    label_candidates: list[ReferenceTarget] = []
    for label_key in aux_label_keys:
        label_candidates.extend(targets.label_objects_by_label.get(label_key, []))
    return _choose(mention, _dedupe_targets(label_candidates))


def resolve_reference_mention(
    mention: ReferenceMention,
    targets: ReferenceTargetIndex,
    *,
    policy: ReferenceResolutionPolicy | None = None,
) -> ReferenceResolutionResult:
    effective_policy = policy if policy is not None else ReferenceResolutionPolicy()

    if mention.kind == "semantic":
        return _resolve_semantic(mention, targets)
    if mention.kind != "absolute":
        return _result(mention, "unlinked", reason="not_found")

    command_label_key = normalize_reference_label_canonical(mention.label)
    is_command_ref = bool(mention.command and command_label_key)
    if is_command_ref and command_label_key:
        for candidates in (
            targets.by_label.get(command_label_key, []),
            targets.by_equation_label.get(command_label_key, []),
            targets.equation_by_label.get(command_label_key, []),
        ):
            result = _choose(mention, candidates)
            if result is not None:
                return result

        non_math = _resolve_non_math_label(
            mention, command_label_key, targets, effective_policy
        )
        if non_math is not None:
            return non_math

        result = _choose(
            mention, targets.label_objects_by_label.get(command_label_key, [])
        )
        if result is not None:
            return result

        if mention.command == "eqref":
            aux_display_number = targets.aux_label_to_number.get(command_label_key)
            if aux_display_number:
                return _result(
                    mention,
                    "linked",
                    target=_aux_equation_target(command_label_key, aux_display_number),
                    reason="resolved",
                )

        reason = (
            "compile_unavailable"
            if not effective_policy.aux_compile_available
            else "not_found"
        )
        return _result(mention, "unlinked", reason=reason)

    parsed_type = mention.ref_type
    parsed_label_key = normalize_reference_label_canonical(mention.locator)
    if parsed_type and parsed_label_key:
        typed_candidate_sets = (
            targets.by_type_number.get((parsed_type, parsed_label_key), []),
            targets.by_type_label_suffix.get((parsed_type, parsed_label_key), []),
        )
        for candidates in typed_candidate_sets:
            result = _choose(mention, candidates)
            if result is not None:
                return result

    equation_labels = mention.equation_labels
    if equation_labels:
        eq_label = normalize_reference_label_canonical(equation_labels[0])
        if eq_label:
            for candidates in (
                targets.by_equation_number.get(eq_label, []),
                targets.equation_by_number.get(eq_label, []),
            ):
                result = _choose(mention, candidates)
                if result is not None:
                    return result

            aux_label_keys = targets.aux_number_to_labels.get(eq_label, [])
            if aux_label_keys:
                result = _resolve_aux_number_labels(
                    mention, eq_label, aux_label_keys, targets
                )
                if result is not None:
                    return result

            return _result(mention, "unlinked", reason="not_found")

    return _result(mention, "unlinked", reason="not_found")


__all__ = [
    "ReferenceResolutionPolicy",
    "resolve_reference_mention",
]
