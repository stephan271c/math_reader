"""Reference target and resolution result contracts for extracted TeX links.

Linked statements use the zero-based statement index, which downstream analysis
currently treats as a direct statement-list position.
Every other linked target is serialized through ``ref_objects`` after registry
interning, so its ``target_index`` is a ref-object index rather than a source
candidate position.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from .mention_contracts import ReferenceMention


ReferenceTargetKind = Literal[
    "statement",
    "equation",
    "bibliography",
    "label",
    "non_math",
]
ReferenceResolutionStatus = Literal["linked", "unlinked", "out_of_scope"]
REFERENCE_TARGET_KINDS = {"statement", "equation", "bibliography", "label", "non_math"}
REFERENCE_RESOLUTION_STATUSES = {"linked", "unlinked", "out_of_scope"}


def _candidate_payload(
    target: "ReferenceTarget",
    *,
    context: str,
) -> Mapping[str, Any]:
    candidate = target.payload.get("candidate")
    if not isinstance(candidate, Mapping):
        raise ValueError(f"{context} candidate payload must be a mapping")
    return candidate


def _required_non_empty_string(
    candidate: Mapping[str, Any],
    field_name: str,
    *,
    context: str,
) -> str:
    value = candidate.get(field_name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context} {field_name} must be a non-empty string")
    return value


def _required_int(
    candidate: Mapping[str, Any],
    field_name: str,
    *,
    context: str,
) -> int:
    value = candidate.get(field_name)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{context} {field_name} must be an int")
    return value


def _required_field(
    candidate: Mapping[str, Any],
    field_name: str,
    *,
    context: str,
) -> Any:
    if field_name not in candidate:
        raise ValueError(f"{context} {field_name} is required")
    return candidate[field_name]


def _source_identity_fields(
    candidate: Mapping[str, Any],
    *,
    context: str,
) -> tuple[str, str]:
    source_file = candidate.get("source_file")
    source_file_rel = candidate.get("source_file_rel")
    if isinstance(source_file, str):
        source_file = source_file.strip()
    else:
        source_file = ""
    if isinstance(source_file_rel, str):
        source_file_rel = source_file_rel.strip()
    else:
        source_file_rel = ""
    if not source_file and not source_file_rel:
        raise ValueError(
            f"{context} source_file or source_file_rel must be a non-empty string"
        )
    return source_file or source_file_rel, source_file_rel or source_file


def _first_value(candidate: Mapping[str, Any], field_name: str) -> Any:
    values = candidate.get(field_name)
    if not values:
        return None
    if isinstance(values, Sequence) and not isinstance(values, str):
        return values[0] if values else None
    return None


@dataclass(frozen=True, slots=True)
class _ReferenceObjectSpec:
    """Stable registry identity plus serialized ``ref_objects`` payload."""

    key: tuple[Any, ...]
    payload: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ReferenceTarget:
    """A resolver candidate before final statement/ref-object serialization.

    ``index`` starts as the candidate's local source index. For non-statement
    targets, ``ReferenceObjectRegistry`` replaces it with the interned
    ``ref_objects`` index before legacy payload serialization.
    """

    target_kind: ReferenceTargetKind
    index: int
    statement_index: int | None = None
    label: str | None = None
    locator: str | None = None
    display_text: str | None = None
    payload: Mapping[str, Any] = field(default_factory=dict)

    def ref_object_payload(self) -> dict[str, Any] | None:
        """Return the persisted ``ref_objects`` shape for non-statement targets."""
        if self.target_kind == "statement":
            return None
        spec = self._ref_object_spec()
        if spec is None:
            raise ValueError(
                f"{self.target_kind} reference target must produce a ref_object"
            )
        return spec.payload

    def ref_object_key(self) -> tuple[Any, ...] | None:
        """Return the identity tuple used to intern duplicate ref objects."""
        if self.target_kind == "statement":
            return None
        spec = self._ref_object_spec()
        if spec is None:
            raise ValueError(
                f"{self.target_kind} reference target must produce a ref_object"
            )
        return spec.key

    def _ref_object_spec(self) -> _ReferenceObjectSpec | None:
        if self.target_kind == "statement":
            return None
        if self.target_kind == "equation":
            return self._equation_ref_object_spec()
        if self.target_kind == "bibliography":
            return self._bibliography_ref_object_spec()
        if self.target_kind == "non_math":
            return self._non_math_ref_object_spec()
        if self.target_kind == "label":
            return self._label_ref_object_spec()
        raise ValueError(f"unknown reference target kind: {self.target_kind!r}")

    def with_ref_object_index(self, index: int) -> ReferenceTarget:
        """Attach the registry index used by legacy ``target_index`` fields."""
        if self.target_kind == "statement":
            raise ValueError("statement reference targets do not use ref_objects")
        return replace(self, index=index)

    def __post_init__(self) -> None:
        if self.target_kind not in REFERENCE_TARGET_KINDS:
            raise ValueError(f"unknown reference target kind: {self.target_kind!r}")

    def _equation_candidate_payload(self) -> Mapping[str, Any]:
        return _candidate_payload(self, context="linked equation reference target")

    def _equation_ref_object_payload(self) -> dict[str, Any]:
        context = "linked equation reference target"
        candidate = self._equation_candidate_payload()
        line_number = _required_int(candidate, "line_number", context=context)
        line_context = _required_field(candidate, "line_context", context=context)
        content_excerpt = _required_field(candidate, "content_excerpt", context=context)
        display_number = self.locator or _first_value(candidate, "display_numbers")
        latex_label = self.label or _first_value(candidate, "latex_labels")
        return {
            "object_type": "equation",
            "provenance": self.payload.get("provenance") or "source_registry",
            "display_number": display_number,
            "latex_label": latex_label,
            "source_file": candidate.get("source_file"),
            "source_file_rel": candidate.get("source_file_rel"),
            "line_number": line_number,
            "line_context": line_context,
            "content_excerpt": content_excerpt,
        }

    def _equation_ref_object_spec(self) -> _ReferenceObjectSpec:
        payload = self._equation_ref_object_payload()
        source_file_rel = str(payload.get("source_file_rel") or "")
        source_file = str(payload.get("source_file") or "")
        key = (
            "equation",
            source_file_rel,
            int(payload["line_number"]),
            payload.get("display_number") or "",
            payload.get("latex_label") or "",
            source_file,
        )
        return _ReferenceObjectSpec(key=key, payload=payload)

    def _bibliography_entry_payload(self) -> Mapping[str, Any]:
        context = "linked bibliography reference target"
        entry = self.payload.get("entry")
        if not isinstance(entry, Mapping):
            raise ValueError(f"{context} entry payload must be a mapping")
        return entry

    def _bibliography_ref_object_payload(self) -> dict[str, Any]:
        context = "linked bibliography reference target"
        entry = self._bibliography_entry_payload()
        bib_key = _required_non_empty_string(entry, "bib_key", context=context)
        return {
            "object_type": "bibliography",
            "provenance": entry.get("provenance") or "source_registry",
            "bib_key": bib_key,
            "citation_marker": entry.get("citation_marker"),
            "entry_text": entry.get("entry_text"),
            "source_file": entry.get("source_file"),
            "source_file_rel": entry.get("source_file_rel"),
        }

    def _bibliography_ref_object_spec(self) -> _ReferenceObjectSpec:
        payload = self._bibliography_ref_object_payload()
        bib_key = str(payload["bib_key"])
        return _ReferenceObjectSpec(key=("bibliography", bib_key), payload=payload)

    def _non_math_ref_object_payload(self) -> dict[str, Any]:
        context = "linked non_math reference target"
        candidate = _candidate_payload(self, context=context)
        object_type = _required_non_empty_string(
            candidate, "object_type", context=context
        )
        latex_label = _required_non_empty_string(
            candidate, "latex_label", context=context
        )
        source_file, source_file_rel = _source_identity_fields(
            candidate, context=context
        )
        line_number = _required_int(candidate, "line_number", context=context)
        if line_number <= 0:
            raise ValueError(f"{context} line_number must be positive")
        return {
            "object_type": object_type,
            "provenance": "source_registry",
            "latex_label": latex_label,
            "source_file": source_file,
            "source_file_rel": source_file_rel,
            "line_number": line_number,
            "line_context": candidate.get("line_context"),
            "content_excerpt": candidate.get("content_excerpt"),
        }

    def _non_math_ref_object_spec(self) -> _ReferenceObjectSpec:
        payload = self._non_math_ref_object_payload()
        key = (
            "non_math",
            payload["object_type"],
            payload["latex_label"],
            payload["source_file"],
            payload["source_file_rel"],
            payload["line_number"],
        )
        return _ReferenceObjectSpec(key=key, payload=payload)

    def _label_ref_object_payload(self) -> dict[str, Any]:
        context = "linked label reference target"
        candidate = _candidate_payload(self, context=context)
        latex_label = _required_non_empty_string(
            candidate, "latex_label", context=context
        )
        source_file, source_file_rel = _source_identity_fields(
            candidate, context=context
        )
        line_number = _required_int(candidate, "line_number", context=context)
        if line_number <= 0:
            raise ValueError(f"{context} line_number must be positive")
        return {
            "object_type": "label",
            "provenance": "source_registry",
            "latex_label": latex_label,
            "source_file": source_file,
            "source_file_rel": source_file_rel,
            "line_number": line_number,
            "line_context": candidate.get("line_context"),
            "content_excerpt": candidate.get("content_excerpt"),
        }

    def _label_ref_object_spec(self) -> _ReferenceObjectSpec:
        payload = self._label_ref_object_payload()
        key = (
            "label",
            payload["latex_label"],
            payload["source_file"],
            payload["source_file_rel"],
            payload["line_number"],
        )
        return _ReferenceObjectSpec(key=key, payload=payload)


@dataclass(frozen=True, slots=True)
class ReferenceResolutionResult:
    """Resolved mention plus the legacy status fields derived from it."""

    mention: ReferenceMention
    status: ReferenceResolutionStatus
    target: ReferenceTarget | None = None
    reason: str | None = None
    candidate_count: int = 0
    candidate_targets: tuple[ReferenceTarget, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def linked(
        cls,
        mention: ReferenceMention,
        target: ReferenceTarget,
        *,
        reason: str = "resolved",
        candidates: Sequence[ReferenceTarget] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ReferenceResolutionResult:
        candidate_targets = (target,) if candidates is None else tuple(candidates)
        return cls(
            mention=mention,
            status="linked",
            target=target,
            reason=reason,
            candidate_count=len(candidate_targets),
            candidate_targets=candidate_targets,
            metadata=metadata or {},
        )

    @classmethod
    def unlinked(
        cls,
        mention: ReferenceMention,
        *,
        reason: str,
        candidates: Sequence[ReferenceTarget] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ReferenceResolutionResult:
        candidate_targets = tuple(candidates or ())
        return cls(
            mention=mention,
            status="unlinked",
            reason=reason,
            candidate_count=len(candidate_targets),
            candidate_targets=candidate_targets,
            metadata=metadata or {},
        )

    @classmethod
    def out_of_scope(
        cls,
        mention: ReferenceMention,
        *,
        reason: str = "out_of_scope",
        candidates: Sequence[ReferenceTarget] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ReferenceResolutionResult:
        candidate_targets = tuple(candidates or ())
        return cls(
            mention=mention,
            status="out_of_scope",
            reason=reason,
            candidate_count=len(candidate_targets),
            candidate_targets=candidate_targets,
            metadata=metadata or {},
        )

    @classmethod
    def ambiguous(
        cls,
        mention: ReferenceMention,
        candidates: Sequence[ReferenceTarget],
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> ReferenceResolutionResult:
        if len(candidates) < 2:
            raise ValueError(
                "ambiguous reference resolution requires at least two candidates"
            )
        return cls.unlinked(
            mention,
            reason="ambiguous",
            candidates=candidates,
            metadata=metadata,
        )

    @classmethod
    def choose(
        cls,
        mention: ReferenceMention,
        candidates: Sequence[ReferenceTarget],
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> ReferenceResolutionResult | None:
        """Resolve only singleton candidate sets; ambiguity stays unlinked."""
        if len(candidates) == 1:
            return cls.linked(
                mention,
                candidates[0],
                reason="resolved",
                metadata=metadata,
            )
        if len(candidates) > 1:
            return cls.ambiguous(mention, candidates, metadata=metadata)
        return None

    def to_legacy_payload(
        self,
        *,
        base_payload: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Merge resolution into the legacy reference dict contract."""
        payload = dict(base_payload)
        target = self.target

        payload["candidate_count"] = (
            0 if self.status == "out_of_scope" else self.candidate_count
        )
        payload["resolution_status"] = self.status

        if self.status == "linked":
            if target is None:
                raise ValueError("linked reference resolution requires a target")
            payload["target_collection"] = (
                "statements" if target.target_kind == "statement" else "ref_objects"
            )
            payload["target_index"] = (
                target.statement_index
                if target.target_kind == "statement"
                and target.statement_index is not None
                else target.index
            )
            payload["target"] = (
                target.display_text or target.locator
                if target.target_kind == "statement"
                else None
            )
            payload["orphaned"] = False
            payload["orphan_reason"] = None
        else:
            payload["target_collection"] = None
            payload["target_index"] = None
            payload["orphaned"] = True
            payload["orphan_reason"] = self.reason

        scope_reason = self.metadata.get("scope_reason")
        if target is not None and target.target_kind == "non_math":
            payload["ref_scope"] = "non_math"
            payload["out_of_scope_reason"] = scope_reason
        elif self.status == "out_of_scope" or scope_reason:
            payload["ref_scope"] = "non_math"
            payload["out_of_scope_reason"] = scope_reason or self.reason
        else:
            payload["ref_scope"] = "math"
            payload["out_of_scope_reason"] = None

        if self.status == "out_of_scope":
            payload["orphan_reason"] = "out_of_scope"

        return payload

    def __post_init__(self) -> None:
        if self.status not in REFERENCE_RESOLUTION_STATUSES:
            raise ValueError(f"unknown reference resolution status: {self.status!r}")
        if isinstance(self.candidate_count, bool) or not isinstance(
            self.candidate_count, int
        ):
            raise ValueError("reference resolution candidate_count must be an int")
        if self.candidate_count < 0:
            raise ValueError("reference resolution candidate_count must be >= 0")
        if self.candidate_targets and self.candidate_count != len(
            self.candidate_targets
        ):
            raise ValueError(
                "reference resolution candidate_count must match candidate_targets"
            )

        if self.status == "linked":
            if self.target is None:
                raise ValueError("linked reference resolution requires a target")
            if self.candidate_count < 1:
                raise ValueError(
                    "linked reference resolution requires candidate_count >= 1"
                )
            if self.candidate_targets and self.target not in self.candidate_targets:
                raise ValueError(
                    "linked reference resolution target must be included in "
                    "candidate_targets"
                )
            return

        if self.target is not None:
            raise ValueError(
                f"{self.status} reference resolution must not carry a target"
            )


__all__ = [
    "ReferenceResolutionResult",
    "ReferenceResolutionStatus",
    "ReferenceTarget",
    "ReferenceTargetKind",
    "REFERENCE_RESOLUTION_STATUSES",
]
