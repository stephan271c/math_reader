from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Iterator

from doc_processing.latex_utils.references.expansion import expand_grouped_reference
from doc_processing.latex_utils.references.semantics import (
    enrich_reference_classification,
    expand_reference_variants,
)


@dataclass(frozen=True, slots=True)
class MaterializedReference:
    payload: dict[str, Any]
    kind_key: str


def _reference_kind_key(ref_copy: Mapping[str, Any]) -> str:
    kind = ref_copy.get("kind")
    if isinstance(kind, str):
        return kind.lower().strip()
    return "unknown"


def iter_materialized_references(
    ref: Mapping[str, Any],
) -> Iterator[MaterializedReference]:
    if not isinstance(ref, dict):
        return
    for variant in expand_reference_variants(ref):
        for materialized_ref in expand_grouped_reference(variant):
            ref_copy = dict(materialized_ref)
            enrich_reference_classification(ref_copy)
            yield MaterializedReference(
                payload=ref_copy,
                kind_key=_reference_kind_key(ref_copy),
            )
