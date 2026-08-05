"""Resolve normalized reference mentions against a prepared target index.

Resolution is intentionally conservative: a mention links only when a lookup
produces exactly one candidate, ambiguous matches remain unlinked, and non-math
labels are reported as out of scope unless policy explicitly permits them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from doc_processing.latex_utils.references.normalization import (
    SourceLabelKey,
    normalize_reference_label_canonical,
    normalize_source_statement_type,
    normalize_source_label_key,
)
from doc_processing.references.equation_locator import canonical_equation_label

from .mention_contracts import ReferenceMention
from .contracts import (
    ReferenceResolutionResult,
)
from ..contracts import TexReferenceTarget
from .target_index import ReferenceTargetIndex


@dataclass(frozen=True, slots=True)
class ReferenceResolutionPolicy:
    """Scope switches that affect out-of-scope and aux fallback outcomes."""

    reference_scope: str = "math"
    aux_compile_available: bool = True
    allow_non_math_targets: bool = False


def _dedupe_targets(
    candidates: list[TexReferenceTarget],
) -> list[TexReferenceTarget]:
    """Collapse equivalent lookup hits before applying singleton resolution."""
    seen: set[str] = set()
    deduped: list[TexReferenceTarget] = []
    for candidate in candidates:
        semantic_id = candidate.semantic_id or candidate.target_id
        if semantic_id in seen:
            continue
        seen.add(semantic_id)
        deduped.append(candidate)
    return deduped


def _resolve_non_math_label(
    mention: ReferenceMention,
    label_key: SourceLabelKey,
    targets: ReferenceTargetIndex,
    policy: ReferenceResolutionPolicy,
) -> ReferenceResolutionResult | None:
    scope_reason = targets.non_math_label_scopes.get(label_key)
    if scope_reason is None:
        return None

    metadata = {"scope_reason": scope_reason}
    if policy.reference_scope == "math" and not policy.allow_non_math_targets:
        return ReferenceResolutionResult.out_of_scope(
            mention,
            reason="out_of_scope",
            candidates=targets.non_math_objects_by_label.get(label_key, []),
            metadata=metadata,
        )

    result = ReferenceResolutionResult.choose(
        mention,
        targets.non_math_objects_by_label.get(label_key, []),
        metadata=metadata,
    )
    if result is not None:
        return result
    return ReferenceResolutionResult.out_of_scope(
        mention,
        reason="out_of_scope",
        metadata=metadata,
    )


def _aux_equation_target(
    targets: ReferenceTargetIndex,
    label_key: str,
    display_number: str,
) -> TexReferenceTarget:
    """Create an equation target backed only by aux label-number data."""
    return targets.add_target(
        TexReferenceTarget(
            target_id=f"tex-target-aux-equation-{label_key}",
            target_kind="equation",
            semantic_id=f"tex-target-aux-equation-{label_key}",
            latex_label=label_key,
            display_number=display_number,
            provenance="aux_label",
            source_file_rel="_aux",
        )
    )


def _bib_candidate_keys(
    citation_item: str,
    exact_keys: Mapping[str, object],
    marker_to_bib_keys: Mapping[str, list[str]],
) -> list[str]:
    if citation_item in exact_keys:
        return [citation_item]
    casefold_candidates = [
        key for key in exact_keys if key.casefold() == citation_item.casefold()
    ]
    if len(casefold_candidates) == 1:
        return casefold_candidates
    if citation_item.isdigit() and citation_item in marker_to_bib_keys:
        return marker_to_bib_keys[citation_item]
    if citation_item.startswith("[") and citation_item.endswith("]"):
        token = citation_item.strip("[]")
        if token in exact_keys:
            return [token]
        return [key for key in exact_keys if key.casefold() == token.casefold()]
    return casefold_candidates


def _resolve_semantic(
    mention: ReferenceMention,
    targets: ReferenceTargetIndex,
) -> ReferenceResolutionResult:
    """Resolve citation-style mentions against source bibliography before aux."""
    citation_item = mention.citation_items[0] if mention.citation_items else None
    if not citation_item:
        return ReferenceResolutionResult.unlinked(mention, reason="not_found")

    source_keys = _bib_candidate_keys(
        citation_item,
        targets.bibliography_by_key,
        {},
    )
    if len(source_keys) == 1 and source_keys[0] in targets.bibliography_by_key:
        result = ReferenceResolutionResult.choose(
            mention, targets.bibliography_by_key[source_keys[0]]
        )
        if result is not None:
            return result
    if len(source_keys) > 1:
        return ReferenceResolutionResult.ambiguous(
            mention,
            candidates=[
                target
                for key in source_keys
                for target in targets.bibliography_by_key.get(key, [])
            ],
        )

    aux_keys = _bib_candidate_keys(
        citation_item,
        targets.aux_bibliography_by_key,
        targets.marker_to_bib_keys,
    )
    if len(aux_keys) == 1 and aux_keys[0] in targets.aux_bibliography_by_key:
        return ReferenceResolutionResult.linked(
            mention,
            targets.aux_bibliography_by_key[aux_keys[0]],
            reason="resolved",
        )
    if len(aux_keys) > 1:
        return ReferenceResolutionResult.ambiguous(
            mention,
            candidates=[
                targets.aux_bibliography_by_key[key]
                for key in aux_keys
                if key in targets.aux_bibliography_by_key
            ],
        )
    return ReferenceResolutionResult.unlinked(mention, reason="not_found")


def _resolve_aux_number_labels(
    mention: ReferenceMention,
    eq_label: str,
    aux_label_keys: Sequence[SourceLabelKey],
    targets: ReferenceTargetIndex,
) -> ReferenceResolutionResult | None:
    statement_candidates: list[TexReferenceTarget] = []
    for label_key in aux_label_keys:
        statement_candidates.extend(targets.by_label.get(label_key, []))
    result = ReferenceResolutionResult.choose(
        mention, _dedupe_targets(statement_candidates)
    )
    if result is not None:
        return result

    statement_equation_candidates: list[TexReferenceTarget] = []
    for label_key in aux_label_keys:
        statement_equation_candidates.extend(
            targets.by_equation_label.get(label_key, [])
        )
    result = ReferenceResolutionResult.choose(
        mention, _dedupe_targets(statement_equation_candidates)
    )
    if result is not None:
        return result

    equation_candidates: list[TexReferenceTarget] = []
    for label_key in aux_label_keys:
        for target in targets.equation_by_label.get(label_key, []):
            equation_candidates.append(target)
    result = ReferenceResolutionResult.choose(
        mention, _dedupe_targets(equation_candidates)
    )
    if result is not None:
        return result

    label_candidates: list[TexReferenceTarget] = []
    for label_key in aux_label_keys:
        label_candidates.extend(targets.label_objects_by_label.get(label_key, []))
    return ReferenceResolutionResult.choose(mention, _dedupe_targets(label_candidates))


def resolve_reference_mention(
    mention: ReferenceMention,
    targets: ReferenceTargetIndex,
    *,
    policy: ReferenceResolutionPolicy | None = None,
) -> ReferenceResolutionResult:
    """Resolve one mention without mutating the target index or mention payload."""
    effective_policy = policy if policy is not None else ReferenceResolutionPolicy()

    if mention.metadata.get("unsupported_dynamic_label") is True:
        return ReferenceResolutionResult.unlinked(
            mention, reason="unsupported_dynamic_label"
        )
    if mention.metadata.get("unsupported_reference_wrapper") is True:
        return ReferenceResolutionResult.unlinked(
            mention, reason="unsupported_reference_wrapper"
        )

    if mention.kind == "semantic":
        return _resolve_semantic(mention, targets)
    if mention.kind != "absolute":
        return ReferenceResolutionResult.unlinked(mention, reason="not_found")

    command_label_key = normalize_source_label_key(mention.label)
    is_command_ref = bool(mention.command and command_label_key)
    if is_command_ref and command_label_key:
        # Command refs prefer in-scope statement/equation hits before generic
        # label objects; non-math labels preserve scope diagnostics.
        for candidates in (
            targets.by_label.get(command_label_key, []),
            targets.by_equation_label.get(command_label_key, []),
            targets.equation_by_label.get(command_label_key, []),
        ):
            result = ReferenceResolutionResult.choose(mention, candidates)
            if result is not None:
                return result

        non_math = _resolve_non_math_label(
            mention, command_label_key, targets, effective_policy
        )
        if non_math is not None:
            return non_math

        result = ReferenceResolutionResult.choose(
            mention, targets.label_objects_by_label.get(command_label_key, [])
        )
        if result is not None:
            return result

        if mention.command == "eqref":
            aux_display_number = targets.aux_label_to_number.get(command_label_key)
            if aux_display_number:
                return ReferenceResolutionResult.linked(
                    mention,
                    _aux_equation_target(
                        targets, command_label_key, aux_display_number
                    ),
                    reason="resolved",
                )

        reason = (
            "compile_unavailable"
            if not effective_policy.aux_compile_available
            else "not_found"
        )
        return ReferenceResolutionResult.unlinked(mention, reason=reason)

    parsed_type = mention.ref_type
    parsed_label_key = normalize_reference_label_canonical(mention.locator)
    source_type = (
        normalize_source_statement_type(parsed_type)
        if mention.metadata.get("_source_type_discriminator") is True
        else None
    )
    if parsed_type and parsed_label_key:
        typed_candidate_sets = (
            targets.by_source_type_number.get((source_type, parsed_label_key), [])
            if source_type is not None
            else [],
            targets.by_type_number.get((parsed_type, parsed_label_key), []),
            targets.by_type_label_suffix.get((parsed_type, parsed_label_key), []),
        )
        for candidates in typed_candidate_sets:
            result = ReferenceResolutionResult.choose(mention, candidates)
            if result is not None:
                return result

    equation_labels = mention.equation_labels
    if equation_labels:
        eq_label = canonical_equation_label(equation_labels[0])
        if eq_label:
            # Equation-number mentions first try statement-owned equations, then
            # standalone TeX equation candidates, then aux number-to-label links.
            for candidates in (
                targets.by_equation_number.get(eq_label, []),
                targets.equation_by_number.get(eq_label, []),
            ):
                result = ReferenceResolutionResult.choose(mention, candidates)
                if result is not None:
                    return result

            aux_label_keys = targets.aux_number_to_labels.get(eq_label, [])
            if aux_label_keys:
                result = _resolve_aux_number_labels(
                    mention, eq_label, aux_label_keys, targets
                )
                if result is not None:
                    return result

            return ReferenceResolutionResult.unlinked(mention, reason="not_found")

    return ReferenceResolutionResult.unlinked(mention, reason="not_found")


__all__ = [
    "ReferenceResolutionPolicy",
    "resolve_reference_mention",
]
