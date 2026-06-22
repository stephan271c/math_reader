from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .contracts import ReferenceTarget


@dataclass(slots=True)
class ReferenceObjectRegistry:
    ref_objects: list[dict[str, Any]] = field(default_factory=list)
    _object_index: dict[tuple[Any, ...], int] = field(default_factory=dict)

    def intern(self, target: ReferenceTarget) -> ReferenceTarget:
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

        obj_index = len(self.ref_objects)
        self.ref_objects.append({"index": obj_index, **spec.payload})
        self._object_index[spec.key] = obj_index
        return target.with_ref_object_index(obj_index)


__all__ = ["ReferenceObjectRegistry"]
