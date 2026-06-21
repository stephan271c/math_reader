from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any

from doc_processing.latex_utils.references.commands import REF_COMMAND_RE
from doc_processing.latex_utils.references.normalization import (
    normalize_reference_label_canonical,
)
from doc_processing.latex_utils.references.parsing import (
    extract_citation_items,
    extract_locator_from_citation_group,
    parse_citation_groups,
    parse_equation_labels,
)

from .identity import absolute_reference_identity, equation_identities


@dataclass(frozen=True, slots=True)
class ReferenceSignature:
    category: str
    key: str
    kind: str | None = None

    def signature_id(self) -> str:
        if self.category in ("target_statement", "target_equation"):
            return f"{self.category}|{self.key}"
        return f"{self.category}|{self.kind or ''}|{self.key}"

    def to_dict(self) -> dict[str, str | None]:
        return {
            "category": self.category,
            "key": self.key,
            "kind": self.kind,
        }


def normalize_reference_raw(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or ""))
    text = REF_COMMAND_RE.sub(lambda match: f" {match.group('labels')} ", text)
    text = text.replace("\\", " ")
    text = text.lower()
    text = re.sub(r"[^a-z0-9.]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text or "__empty__"


def citation_signature_key(ref: dict[str, Any]) -> str | None:
    items = ref.get("citation_items")
    if isinstance(items, list):
        citation_items = [str(item).strip() for item in items if str(item).strip()]
    else:
        citation_items = extract_citation_items(ref.get("raw"), ref.get("citation"))

    normalized_items = sorted(
        {normalize_reference_raw(item) for item in citation_items if item}
    )
    if not normalized_items:
        return None

    locator = normalize_reference_label_canonical(
        ref.get("citation_locator") or ref.get("citation_statement_number")
    )
    if not locator:
        groups = parse_citation_groups(ref.get("raw"))
        if groups:
            locator = extract_locator_from_citation_group(groups[0])

    key = "|".join(normalized_items)
    if locator:
        key = f"{key}#loc:{locator}"
    return key


def equation_command_labels(raw: Any) -> list[str]:
    if not isinstance(raw, str):
        return []
    labels: list[str] = []
    seen: set[str] = set()
    for match in REF_COMMAND_RE.finditer(raw):
        command = match.group("cmd").lower()
        for item in match.group("labels").split(","):
            normalized = normalize_reference_label_canonical(item)
            if not normalized:
                continue
            if command != "eqref" and not normalized.startswith("eq:"):
                continue
            if normalized not in seen:
                seen.add(normalized)
                labels.append(normalized)
    return labels


def equation_display_labels(ref: dict[str, Any]) -> list[str]:
    labels: list[str] = []
    seen: set[str] = set()

    source = ref.get("equation_labels")
    if isinstance(source, list):
        for identity in equation_identities({"equation_labels": source}):
            normalized = identity.locator
            if normalized and normalized not in seen:
                seen.add(normalized)
                labels.append(normalized)

    equation_link = ref.get("equation_link")
    if isinstance(equation_link, dict):
        source = equation_link.get("equation_labels")
        if isinstance(source, list):
            for item in source:
                normalized = normalize_reference_label_canonical(item)
                if normalized and normalized not in seen:
                    seen.add(normalized)
                    labels.append(normalized)

    if not labels:
        for item in parse_equation_labels(
            str(ref.get("raw") or ""),
            normalize_reference_label_fn=normalize_reference_label_canonical,
        ):
            if item and item not in seen:
                seen.add(item)
                labels.append(item)

    return labels


def statement_surface_signature(
    ref: dict[str, Any], kind: str
) -> ReferenceSignature | None:
    identity = absolute_reference_identity(
        {"raw": ref.get("raw"), "target": ref.get("target")}
    )
    locator = identity.target_label or identity.parsed_label
    if not identity.statement_type or not locator:
        return None
    return ReferenceSignature(
        category="target_statement",
        key=f"{identity.statement_type}|{locator}",
        kind=kind,
    )


def equation_signatures_from_display_labels(
    labels: list[str], kind: str
) -> list[ReferenceSignature]:
    # Kept as a public compatibility surface for research verifier analysis.
    return [
        ReferenceSignature(
            category="target_equation", key=f"display:{label}", kind=kind
        )
        for label in labels
    ]


def equation_signatures_from_command_labels(
    labels: list[str], kind: str
) -> list[ReferenceSignature]:
    # Kept as a public compatibility surface for research verifier analysis.
    return [
        ReferenceSignature(category="target_equation", key=f"label:{label}", kind=kind)
        for label in labels
    ]


def raw_presence_signature(ref: dict[str, Any], kind: str) -> ReferenceSignature:
    citation_key = citation_signature_key(ref)
    if kind == "semantic" and citation_key:
        return ReferenceSignature(
            category="raw_presence",
            key=f"citation:{citation_key}",
            kind=kind,
        )
    return ReferenceSignature(
        category="raw_presence",
        key=normalize_reference_raw(ref.get("raw")),
        kind=kind,
    )


def reference_signatures_from_payload(
    ref: dict[str, Any],
    *,
    ref_objects: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
    role: str = "mention",
) -> tuple[ReferenceSignature, ...]:
    _ = (ref_objects, role)
    kind = str(ref.get("kind") or "unknown").strip().lower() or "unknown"

    display_labels = equation_display_labels(ref)
    if display_labels:
        return tuple(
            ReferenceSignature(
                category="target_equation",
                key=f"display:{label}",
                kind=kind,
            )
            for label in display_labels
        )

    command_labels = equation_command_labels(ref.get("raw"))
    if command_labels:
        return tuple(
            ReferenceSignature(
                category="target_equation",
                key=f"label:{label}",
                kind=kind,
            )
            for label in command_labels
        )

    statement_signature = statement_surface_signature(ref, kind)
    if statement_signature is not None:
        return (statement_signature,)

    return (raw_presence_signature(ref, kind),)


__all__ = [
    "ReferenceSignature",
    "citation_signature_key",
    "equation_command_labels",
    "equation_display_labels",
    "equation_signatures_from_command_labels",
    "equation_signatures_from_display_labels",
    "normalize_reference_raw",
    "raw_presence_signature",
    "reference_signatures_from_payload",
    "statement_surface_signature",
]
