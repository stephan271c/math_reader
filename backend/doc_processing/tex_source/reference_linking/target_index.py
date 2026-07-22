"""Build resolver lookup indexes from statement and TeX reference artifacts.

Statement lookups use the extracted statement index that downstream analysis
treats as the zero-based statement-list position. Other targets keep local
candidate indices; the terminal research serializer owns historical JSON indices.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from doc_processing.latex_utils.references.labels import parse_typed_label_suffix
from doc_processing.latex_utils.references.normalization import (
    normalize_reference_label_canonical,
    normalize_type,
)

from .contracts import ReferenceTarget


StatementEquationFactProvider = Callable[
    [str, Mapping[str, str]], tuple[Sequence[str], Sequence[str]]
]


@dataclass(frozen=True, slots=True)
class StatementReferenceFacts:
    """Normalized statement identity used to populate resolver lookup tables."""

    statement_index: int
    statement_type: str | None = None
    locator: str | None = None
    labels: tuple[str, ...] = ()
    equation_labels: tuple[str, ...] = ()
    equation_numbers: tuple[str, ...] = ()

    @classmethod
    def from_statement_payload(
        cls,
        payload: Mapping[str, Any],
        position: int,
        *,
        aux_label_to_number: Mapping[str, str] | None = None,
        equation_labels: Sequence[str] | None = None,
        equation_numbers: Sequence[str] | None = None,
    ) -> StatementReferenceFacts:
        """Validate one extracted statement row before indexing references."""
        row = _ExtractedStatementRow.from_payload(payload, position=position)
        return row.to_reference_facts(
            aux_label_to_number=_normalized_aux_label_map(aux_label_to_number or {}),
            equation_labels=equation_labels or (),
            equation_numbers=equation_numbers or (),
        )

    @classmethod
    def from_payloads(
        cls,
        statements: Sequence[Mapping[str, Any]],
        *,
        aux_label_to_number: Mapping[str, str] | None = None,
        equation_fact_provider: StatementEquationFactProvider | None = None,
    ) -> list[StatementReferenceFacts]:
        """Build normalized facts while preserving statement-owned indices."""
        return _StatementReferenceBatch.from_payloads(
            statements,
            aux_label_to_number=aux_label_to_number or {},
        ).to_reference_facts(equation_fact_provider=equation_fact_provider)


@dataclass(frozen=True, slots=True)
class _ExtractedStatementRow:
    statement_index: int
    statement_type: str
    scan_text: str
    raw_label: str | None
    labels: tuple[str, ...]

    @classmethod
    def from_payload(
        cls,
        payload: Mapping[str, Any],
        *,
        position: int,
    ) -> _ExtractedStatementRow:
        if not isinstance(payload, Mapping):
            raise ValueError(f"statement row at position {position} must be a mapping")
        context = f"statement row at position {position}"
        if "index" in payload:
            context = f"{context} (index={payload['index']!r})"

        raw_index = payload.get("index")
        if isinstance(raw_index, bool) or not isinstance(raw_index, int):
            raise ValueError(f"{context} index must be an int")

        statement_type = payload.get("type")
        if not isinstance(statement_type, str) or not statement_type.strip():
            raise ValueError(f"{context} type must be a non-empty string")

        statement_text = payload.get("statement")
        if not isinstance(statement_text, str):
            raise ValueError(f"{context} statement must be a string")

        proof = payload.get("proof")
        if proof is not None and not isinstance(proof, str):
            raise ValueError(f"{context} proof must be string|null")

        raw_labels: list[str] = []
        raw_label = payload.get("label")
        primary_label = raw_label if isinstance(raw_label, str) else None
        if primary_label is not None:
            raw_labels.append(primary_label)
        all_labels = payload.get("_all_labels")
        if isinstance(all_labels, list):
            raw_labels.extend(str(raw) for raw in all_labels)

        text_parts = [statement_text, proof or ""]
        return cls(
            statement_index=raw_index,
            statement_type=statement_type.strip(),
            scan_text="\n".join(part for part in text_parts if part),
            raw_label=primary_label,
            labels=tuple(_dedupe_normalized(raw_labels)),
        )

    def to_reference_facts(
        self,
        *,
        aux_label_to_number: Mapping[str, str],
        equation_labels: Sequence[str],
        equation_numbers: Sequence[str],
    ) -> StatementReferenceFacts:
        locator = None
        for label_key in self.labels:
            locator = aux_label_to_number.get(label_key)
            if locator:
                break
        if locator is None and self.raw_label is not None:
            locator = self.raw_label.strip() or None

        return StatementReferenceFacts(
            statement_index=self.statement_index,
            statement_type=self.statement_type,
            locator=locator,
            labels=self.labels,
            equation_labels=tuple(_dedupe_normalized(equation_labels)),
            equation_numbers=tuple(_dedupe_normalized(equation_numbers)),
        )


@dataclass(frozen=True, slots=True)
class _StatementReferenceBatch:
    rows: tuple[_ExtractedStatementRow, ...]
    normalized_aux_label_to_number: dict[str, str]

    @classmethod
    def from_payloads(
        cls,
        statements: Sequence[Mapping[str, Any]],
        *,
        aux_label_to_number: Mapping[str, str],
    ) -> _StatementReferenceBatch:
        return cls(
            rows=tuple(
                _ExtractedStatementRow.from_payload(payload, position=position)
                for position, payload in enumerate(statements)
            ),
            normalized_aux_label_to_number=_normalized_aux_label_map(
                aux_label_to_number
            ),
        )

    def to_reference_facts(
        self,
        *,
        equation_fact_provider: StatementEquationFactProvider | None = None,
    ) -> list[StatementReferenceFacts]:
        facts: list[StatementReferenceFacts] = []
        for row in self.rows:
            equation_labels: Sequence[str] = ()
            equation_numbers: Sequence[str] = ()
            if equation_fact_provider is not None:
                equation_labels, equation_numbers = equation_fact_provider(
                    row.scan_text,
                    self.normalized_aux_label_to_number,
                )
            facts.append(
                row.to_reference_facts(
                    aux_label_to_number=self.normalized_aux_label_to_number,
                    equation_labels=equation_labels,
                    equation_numbers=equation_numbers,
                )
            )
        return facts


@dataclass(slots=True)
class ReferenceTargetIndex:
    """Resolver lookup tables keyed by normalized labels, numbers, and bib keys."""

    statements: list[dict[str, Any]]
    by_label: dict[str, list[ReferenceTarget]]
    by_type_number: dict[tuple[str, str], list[ReferenceTarget]]
    by_type_label_suffix: dict[tuple[str, str], list[ReferenceTarget]]
    by_equation_number: dict[str, list[ReferenceTarget]]
    by_equation_label: dict[str, list[ReferenceTarget]]
    equation_by_label: dict[str, list[ReferenceTarget]] = field(default_factory=dict)
    equation_by_number: dict[str, list[ReferenceTarget]] = field(default_factory=dict)
    label_objects_by_label: dict[str, list[ReferenceTarget]] = field(
        default_factory=dict
    )
    non_math_objects_by_label: dict[str, list[ReferenceTarget]] = field(
        default_factory=dict
    )
    non_math_label_scopes: dict[str, str] = field(default_factory=dict)
    bibliography_by_key: dict[str, list[ReferenceTarget]] = field(default_factory=dict)
    aux_bibliography_by_key: dict[str, ReferenceTarget] = field(default_factory=dict)
    marker_to_bib_keys: dict[str, list[str]] = field(default_factory=dict)
    aux_label_to_number: dict[str, str] = field(default_factory=dict)
    aux_number_to_labels: dict[str, list[str]] = field(default_factory=dict)


def _normalized_aux_label_map(
    aux_label_to_number: Mapping[str, str],
) -> dict[str, str]:
    return {
        key: value
        for raw_key, raw_value in aux_label_to_number.items()
        if (key := normalize_reference_label_canonical(raw_key))
        and (value := normalize_reference_label_canonical(raw_value))
    }


def _aux_number_to_labels_from_normalized_aux(
    aux_map: Mapping[str, str],
) -> dict[str, list[str]]:
    aux_number_to_labels: dict[str, list[str]] = defaultdict(list)
    aux_number_to_label_set: dict[str, set[str]] = defaultdict(set)
    for label_key, number_key in aux_map.items():
        seen_labels = aux_number_to_label_set[number_key]
        if label_key in seen_labels:
            continue
        seen_labels.add(label_key)
        aux_number_to_labels[number_key].append(label_key)
    return dict(aux_number_to_labels)


def _dedupe_normalized(values: Sequence[str]) -> list[str]:
    deduped: list[str] = []
    seen: set[str] = set()
    for raw_value in values:
        normalized = normalize_reference_label_canonical(raw_value)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        deduped.append(normalized)
    return deduped


def _coerce_statement_index(statement: Mapping[str, Any], *, position: int) -> int:
    """Validate the persisted statement identity used in legacy target links."""
    if "index" not in statement:
        raise ValueError(
            f"statement target index is missing statement index at position {position}"
        )
    raw_index = statement["index"]
    if isinstance(raw_index, bool):
        raise ValueError("statement target index has invalid bool statement index")
    if not isinstance(raw_index, int):
        raise ValueError(
            "statement target index has invalid statement index at "
            f"position {position}: {raw_index!r} ({type(raw_index).__name__})"
        )
    return raw_index


def _statements_by_index(
    statements: list[dict[str, Any]],
) -> dict[int, dict[str, Any]]:
    statements_by_index: dict[int, dict[str, Any]] = {}
    for position, statement in enumerate(statements):
        statement_index = _coerce_statement_index(statement, position=position)
        if statement_index in statements_by_index:
            raise ValueError(
                f"statement target index has duplicate statement index {statement_index}"
            )
        statements_by_index[statement_index] = statement
    return statements_by_index


def _statement_target(
    statement: dict[str, Any],
    label: str | None = None,
    *,
    locator: str | None = None,
) -> ReferenceTarget:
    """Create a target whose serialized index remains the statement index."""
    statement_index = _coerce_statement_index(statement, position=-1)
    return ReferenceTarget(
        target_kind="statement",
        index=statement_index,
        statement_index=statement_index,
        label=label,
        locator=locator,
        display_text=locator,
        payload={"statement": statement},
    )


def _statement_equation_target(
    statement: dict[str, Any],
    *,
    label: str | None = None,
    locator: str | None = None,
) -> ReferenceTarget:
    """Represent a statement-local equation without changing its target kind."""

    statement_index = _coerce_statement_index(statement, position=-1)
    source_file_rel = str(
        statement.get("source_file_rel") or statement.get("source_file") or "_statement"
    )
    line_number = statement.get("line_number")
    if isinstance(line_number, bool) or not isinstance(line_number, int):
        line_number = 0
    candidate = {
        "display_numbers": [locator] if locator else [],
        "latex_labels": [label] if label else [],
        "source_file": str(statement.get("source_file") or source_file_rel),
        "source_file_rel": source_file_rel,
        "line_number": line_number,
        "line_context": statement.get("line_context") or {},
        "content_excerpt": str(statement.get("statement") or ""),
    }
    return ReferenceTarget(
        target_kind="equation",
        index=statement_index,
        statement_index=statement_index,
        label=label,
        locator=locator,
        display_text=locator or label,
        payload={
            "candidate": candidate,
            "provenance": "statement_equation_fallback",
        },
    )


def build_statement_reference_target_index_from_facts(
    statements: list[dict[str, Any]],
    statement_facts: Sequence[StatementReferenceFacts],
    *,
    aux_label_to_number: Mapping[str, str] | None = None,
) -> ReferenceTargetIndex:
    """Index statements from precomputed facts and normalized aux references."""
    aux_map = _normalized_aux_label_map(aux_label_to_number or {})
    return _build_statement_reference_target_index_from_normalized_facts(
        statements,
        statement_facts,
        normalized_aux_label_to_number=aux_map,
    )


def _build_statement_reference_target_index_from_normalized_facts(
    statements: list[dict[str, Any]],
    statement_facts: Sequence[StatementReferenceFacts],
    *,
    normalized_aux_label_to_number: Mapping[str, str],
) -> ReferenceTargetIndex:
    aux_map = normalized_aux_label_to_number
    statements_by_index = _statements_by_index(statements)
    by_label: dict[str, list[ReferenceTarget]] = defaultdict(list)
    by_type_number: dict[tuple[str, str], list[ReferenceTarget]] = defaultdict(list)
    by_type_label_suffix: dict[tuple[str, str], list[ReferenceTarget]] = defaultdict(
        list
    )
    by_equation_number: dict[str, list[ReferenceTarget]] = defaultdict(list)
    by_equation_label: dict[str, list[ReferenceTarget]] = defaultdict(list)

    for facts in statement_facts:
        fact_index = facts.statement_index
        if isinstance(fact_index, bool) or not isinstance(fact_index, int):
            raise ValueError(
                "statement reference facts refer to unknown statement index "
                f"{fact_index}"
            )
        statement = statements_by_index.get(fact_index)
        if statement is None:
            raise ValueError(
                "statement reference facts refer to unknown statement index "
                f"{facts.statement_index}; known statement count={len(statements_by_index)}"
            )

        normalized_type = normalize_type(facts.statement_type)
        equation_labels = _dedupe_normalized(facts.equation_labels)
        equation_label_set = set(equation_labels)
        unique_label_keys = [
            label
            for label in _dedupe_normalized(facts.labels)
            if label not in equation_label_set
        ]
        locator = (
            facts.locator.strip() if isinstance(facts.locator, str) else None
        ) or None

        aux_typed_number_keys: list[str] = []
        for label_key in unique_label_keys:
            resolved_number = aux_map.get(label_key)
            if resolved_number:
                if "_resolved_number" not in statement:
                    statement["_resolved_number"] = resolved_number
                    locator = resolved_number
                if resolved_number not in aux_typed_number_keys:
                    aux_typed_number_keys.append(resolved_number)
        locator_key = normalize_reference_label_canonical(facts.locator)

        for label_key in unique_label_keys:
            by_label[label_key].append(
                _statement_target(statement, label=label_key, locator=locator)
            )

            if normalized_type:
                typed_suffix = parse_typed_label_suffix(label_key)
                if typed_suffix and typed_suffix[0] == normalized_type:
                    by_type_label_suffix[typed_suffix].append(
                        _statement_target(statement, label=label_key, locator=locator)
                    )

        if normalized_type:
            for label_key in unique_label_keys:
                resolved_number = aux_map.get(label_key)
                if not resolved_number:
                    continue
                by_type_number[(normalized_type, resolved_number)].append(
                    _statement_target(
                        statement,
                        label=label_key,
                        locator=resolved_number,
                    )
                )
            if locator_key and locator_key not in aux_typed_number_keys:
                by_type_number[(normalized_type, locator_key)].append(
                    _statement_target(
                        statement,
                        label=unique_label_keys[0] if unique_label_keys else None,
                        locator=locator,
                    )
                )

        equation_numbers = _dedupe_normalized(facts.equation_numbers)
        for eq_label in _dedupe_normalized(facts.equation_labels):
            mapped = aux_map.get(eq_label)
            if mapped and mapped not in equation_numbers:
                equation_numbers.append(mapped)
        statement["_equation_numbers"] = equation_numbers
        for eq in equation_numbers:
            by_equation_number[eq].append(
                _statement_equation_target(statement, locator=eq)
            )

        statement["_equation_labels"] = equation_labels
        for eq_label in equation_labels:
            by_equation_label[eq_label].append(
                _statement_equation_target(statement, label=eq_label, locator=locator)
            )

    return ReferenceTargetIndex(
        statements=statements,
        by_label=dict(by_label),
        by_type_number=dict(by_type_number),
        by_type_label_suffix=dict(by_type_label_suffix),
        by_equation_number=dict(by_equation_number),
        by_equation_label=dict(by_equation_label),
        aux_label_to_number={key: value for key, value in aux_map.items()},
        aux_number_to_labels=_aux_number_to_labels_from_normalized_aux(aux_map),
    )


def build_statement_reference_target_index_from_payloads(
    statements: list[dict[str, Any]],
    *,
    aux_label_to_number: Mapping[str, str] | None = None,
    equation_fact_provider: StatementEquationFactProvider | None = None,
) -> ReferenceTargetIndex:
    """Validate extracted statement payloads before building resolver indexes."""
    batch = _StatementReferenceBatch.from_payloads(
        statements,
        aux_label_to_number=aux_label_to_number or {},
    )
    statement_facts = batch.to_reference_facts(
        equation_fact_provider=equation_fact_provider,
    )
    return _build_statement_reference_target_index_from_normalized_facts(
        statements,
        statement_facts,
        normalized_aux_label_to_number=batch.normalized_aux_label_to_number,
    )


def build_statement_reference_target_index(
    statements: list[dict[str, Any]],
    *,
    aux_label_to_number: Mapping[str, str] | None = None,
) -> ReferenceTargetIndex:
    return build_statement_reference_target_index_from_payloads(
        statements,
        aux_label_to_number=aux_label_to_number,
    )


def _equation_target(
    candidate: Mapping[str, Any],
    index: int,
    *,
    label: str | None = None,
    locator: str | None = None,
    provenance: str = "source_registry",
) -> ReferenceTarget:
    return ReferenceTarget(
        target_kind="equation",
        index=index,
        label=label,
        locator=locator,
        display_text=locator or label,
        payload={"candidate": dict(candidate), "provenance": provenance},
    )


def _object_target(
    kind: Literal["label", "non_math"],
    candidate: Mapping[str, Any],
    index: int,
    *,
    label: str | None,
    scope_reason: str | None = None,
) -> ReferenceTarget:
    payload: dict[str, Any] = {"candidate": dict(candidate)}
    if scope_reason:
        payload["scope_reason"] = scope_reason
    return ReferenceTarget(
        target_kind=kind,
        index=index,
        label=label,
        display_text=label,
        payload=payload,
    )


def enrich_tex_reference_target_index(
    index: ReferenceTargetIndex,
    *,
    equation_candidates: Sequence[Mapping[str, Any]],
    bibliography_registry: Mapping[str, Mapping[str, Any]],
    non_math_label_scopes: Mapping[str, str],
    non_math_label_objects: Mapping[str, Sequence[Mapping[str, Any]]],
    global_label_index: Mapping[str, Sequence[Mapping[str, Any]]],
    aux_bib_key_to_marker: Mapping[str, str],
) -> ReferenceTargetIndex:
    """Add equation, label, non-math, and bibliography candidate indexes."""
    equation_by_label: dict[str, list[ReferenceTarget]] = defaultdict(list)
    equation_by_number: dict[str, list[ReferenceTarget]] = defaultdict(list)
    for eq_idx, candidate in enumerate(equation_candidates):
        for label in candidate.get("latex_labels", []):
            label_key = normalize_reference_label_canonical(label)
            if label_key:
                equation_by_label[label_key].append(
                    _equation_target(candidate, eq_idx, label=label_key)
                )
        for number in candidate.get("display_numbers", []):
            number_key = normalize_reference_label_canonical(number)
            if number_key:
                equation_by_number[number_key].append(
                    _equation_target(candidate, eq_idx, locator=number_key)
                )

    label_objects_by_label: dict[str, list[ReferenceTarget]] = defaultdict(list)
    for raw_label, candidates in global_label_index.items():
        label_key = normalize_reference_label_canonical(raw_label)
        if not label_key:
            continue
        for candidate_idx, candidate in enumerate(candidates):
            label_objects_by_label[label_key].append(
                _object_target("label", candidate, candidate_idx, label=label_key)
            )

    normalized_non_math_scopes: dict[str, str] = {}
    for raw_label, reason in non_math_label_scopes.items():
        label_key = normalize_reference_label_canonical(raw_label)
        if label_key:
            normalized_non_math_scopes[label_key] = str(reason)

    non_math_objects_by_label: dict[str, list[ReferenceTarget]] = defaultdict(list)
    for raw_label, candidates in non_math_label_objects.items():
        label_key = normalize_reference_label_canonical(raw_label)
        if not label_key:
            continue
        scope_reason = normalized_non_math_scopes.get(label_key)
        for candidate_idx, candidate in enumerate(candidates):
            non_math_objects_by_label[label_key].append(
                _object_target(
                    "non_math",
                    candidate,
                    candidate_idx,
                    label=label_key,
                    scope_reason=scope_reason,
                )
            )

    candidate_registry = getattr(bibliography_registry, "candidates_by_key", None)
    if not isinstance(candidate_registry, Mapping):
        candidate_registry = {
            key: [entry] for key, entry in bibliography_registry.items()
        }
    bibliography_by_key: dict[str, list[ReferenceTarget]] = {}
    bib_index = 0
    for key, entries in candidate_registry.items():
        bibliography_by_key[str(key)] = []
        for entry in entries:
            bibliography_by_key[str(key)].append(
                ReferenceTarget(
                    target_kind="bibliography",
                    index=bib_index,
                    label=str(key),
                    display_text=entry.get("citation_marker") or str(key),
                    payload={"entry": dict(entry), "provenance": "source_registry"},
                )
            )
            bib_index += 1

    aux_bibliography_by_key: dict[str, ReferenceTarget] = {}
    marker_to_bib_keys: dict[str, list[str]] = defaultdict(list)
    for idx, (key, marker) in enumerate(aux_bib_key_to_marker.items()):
        marker_to_bib_keys[str(marker)].append(key)
        aux_bibliography_by_key[key] = ReferenceTarget(
            target_kind="bibliography",
            index=idx,
            label=key,
            display_text=str(marker),
            payload={
                "entry": {
                    "bib_key": key,
                    "citation_marker": str(marker),
                    "entry_text": f"@aux{{{key}}}",
                    "source_file": "_aux",
                    "source_file_rel": "_aux",
                    "provenance": "aux_bibcite",
                },
                "provenance": "aux_bibcite",
            },
        )

    index.equation_by_label = dict(equation_by_label)
    index.equation_by_number = dict(equation_by_number)
    index.label_objects_by_label = dict(label_objects_by_label)
    index.non_math_objects_by_label = dict(non_math_objects_by_label)
    index.non_math_label_scopes = normalized_non_math_scopes
    index.bibliography_by_key = bibliography_by_key
    index.aux_bibliography_by_key = aux_bibliography_by_key
    index.marker_to_bib_keys = dict(marker_to_bib_keys)
    return index


__all__ = [
    "ReferenceTargetIndex",
    "StatementReferenceFacts",
    "build_statement_reference_target_index",
    "build_statement_reference_target_index_from_facts",
    "build_statement_reference_target_index_from_payloads",
    "enrich_tex_reference_target_index",
]
