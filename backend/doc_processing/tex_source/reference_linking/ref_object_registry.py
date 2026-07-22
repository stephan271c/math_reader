"""Intern non-statement reference targets into serialized ``ref_objects``.

The registry owns the ``ref_objects`` array contract. Statement links bypass it;
equations, bibliography entries, labels, and non-math objects are deduplicated by
their target-specific identity tuple and assigned stable array indices.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .contracts import ReferenceTarget


@dataclass(slots=True)
class ReferenceObjectRegistry:
    """Mutable accumulator for one document's serialized reference objects."""

    ref_objects: list[dict[str, Any]] = field(default_factory=list)
    reference_targets: list[ReferenceTarget] = field(default_factory=list)
    _object_index: dict[tuple[Any, ...], int] = field(default_factory=dict)

    def intern(self, target: ReferenceTarget) -> ReferenceTarget:
        """Return ``target`` with the serialized ref-object index attached."""
        if target.target_kind == "statement":
            return target

        spec = target._ref_object_spec()
        if spec is None:
            raise ValueError(
                f"{target.target_kind} reference target must produce a ref_object"
            )

        existing = self._object_index.get(spec.key)
        if existing is not None:
            return target.with_ref_object_index(existing)

        # The stored object index is positional in the legacy output contract.
        obj_index = len(self.ref_objects)
        self.ref_objects.append({"index": obj_index, **spec.payload})
        self._object_index[spec.key] = obj_index
        indexed_target = target.with_ref_object_index(obj_index)
        self.reference_targets.append(indexed_target)
        return indexed_target


__all__ = ["ReferenceObjectRegistry"]
