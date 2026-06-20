from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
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


@dataclass(frozen=True, slots=True)
class ReferenceTarget:
    target_kind: ReferenceTargetKind
    index: int
    statement_index: int | None = None
    label: str | None = None
    locator: str | None = None
    display_text: str | None = None
    payload: Mapping[str, Any] = field(default_factory=dict)

    def non_math_ref_object_payload(self) -> dict[str, Any]:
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
            "latex_label": latex_label,
            "source_file": source_file,
            "source_file_rel": source_file_rel,
            "line_number": line_number,
            "line_context": candidate.get("line_context"),
            "content_excerpt": candidate.get("content_excerpt"),
        }

    def label_ref_object_payload(self) -> dict[str, Any]:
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
            "latex_label": latex_label,
            "source_file": source_file,
            "source_file_rel": source_file_rel,
            "line_number": line_number,
            "line_context": candidate.get("line_context"),
            "content_excerpt": candidate.get("content_excerpt"),
        }


@dataclass(frozen=True, slots=True)
class ReferenceResolutionResult:
    mention: ReferenceMention
    status: ReferenceResolutionStatus
    target: ReferenceTarget | None = None
    reason: str | None = None
    candidate_count: int = 0
    candidate_targets: tuple[ReferenceTarget, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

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
