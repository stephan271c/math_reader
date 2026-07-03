"""Materialize reference variants before resolver mutation.

Traversal yields fresh dictionaries so grouped/semantic expansions can receive
resolution fields independently without mutating the source reference object.
"""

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
    """A traversal copy paired with the normalized kind used for stats and policy."""

    payload: dict[str, Any]
    kind_key: str


def iter_materialized_references(
    ref: Mapping[str, Any],
) -> Iterator[MaterializedReference]:
    """Expand grouped and semantic references into independently resolvable copies."""
    if not isinstance(ref, dict):
        return
    for variant in expand_reference_variants(ref):
        for materialized_ref in expand_grouped_reference(variant):
            ref_copy = dict(materialized_ref)
            enrich_reference_classification(ref_copy)
            kind = ref_copy.get("kind")
            kind_key = kind.lower().strip() if isinstance(kind, str) else "unknown"
            yield MaterializedReference(
                payload=ref_copy,
                kind_key=kind_key,
            )
