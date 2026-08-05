"""Resolve one canonical statement identity before proofs and references use it."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from doc_processing.latex_utils.references.normalization import (
    normalize_label_canonical,
    normalize_type,
)
from doc_processing.tex_source.contracts import TexStatement

from .statement_linker import (
    StatementCorrectionEligibility,
    canonical_author_label,
)


IdentityAction = Literal[
    "unchanged",
    "corrected_type",
    "corrected_label",
    "corrected_type_and_label",
    "recovered",
]
IdentityReason = Literal[
    "llm_only",
    "strong_tex_identity",
    "weak_link",
    "untrusted_aux",
    "non_primary_label",
    "duplicate_label",
    "ocr_contradiction",
    "ambiguous_conflict",
]


@dataclass(frozen=True, slots=True)
class StatementIdentityDecision:
    """Body-free source facts and the single downstream canonical identity."""

    canonical_type: str
    canonical_author_label: str | None
    original_llm_type: str | None
    original_llm_author_label: str | None
    tex_id: str | None
    llm_stable_id: str | None
    tex_source_environment: str | None
    tex_source_title: str | None
    tex_display_type: str | None
    tex_canonical_type: str | None
    tex_type_mapping: str | None
    tex_source_label: str | None
    tex_display_number: str | None
    tex_number_authoritative: bool
    tex_number_reason: str | None
    ocr_heading_type: str | None
    ocr_heading_label: str | None
    action: IdentityAction
    reason: IdentityReason
    correction_eligibility: StatementCorrectionEligibility | None = None

    def __post_init__(self) -> None:
        if self.tex_id is None and self.llm_stable_id is None:
            raise ValueError("reconciled identity requires a TeX or LLM source")
        if normalize_type(self.canonical_type) != self.canonical_type:
            raise ValueError("reconciled identity type must be canonical")
        if self.canonical_author_label is not None and (
            not self.canonical_author_label.strip()
            or self.canonical_author_label.strip() != self.canonical_author_label
            or normalize_label_canonical(self.canonical_author_label) is None
        ):
            raise ValueError("reconciled author label must be normalized display text")
        if self.action not in {
            "unchanged",
            "corrected_type",
            "corrected_label",
            "corrected_type_and_label",
            "recovered",
        }:
            raise ValueError("unknown statement identity action")
        if self.reason not in {
            "llm_only",
            "strong_tex_identity",
            "weak_link",
            "untrusted_aux",
            "non_primary_label",
            "duplicate_label",
            "ocr_contradiction",
            "ambiguous_conflict",
        }:
            raise ValueError("unknown statement identity reason")
        required_tex_facts = (
            self.tex_source_environment,
            self.tex_display_type,
            self.tex_canonical_type,
            self.tex_type_mapping,
            self.tex_number_reason,
        )
        if self.tex_id is None:
            if (
                any(
                    value is not None
                    for value in (
                        *required_tex_facts,
                        self.tex_source_title,
                        self.tex_source_label,
                        self.tex_display_number,
                    )
                )
                or self.tex_number_authoritative
            ):
                raise ValueError("TeX identity facts require a TeX statement")
        elif any(value is None for value in required_tex_facts):
            raise ValueError("TeX identity facts must occur together")
        if (
            self.tex_canonical_type is not None
            and normalize_type(self.tex_canonical_type) != self.tex_canonical_type
        ):
            raise ValueError("TeX identity type must be canonical")
        if self.tex_type_mapping is not None and self.tex_type_mapping not in {
            "exact",
            "alias",
            "neutral",
            "legacy_unknown",
        }:
            raise ValueError("unknown TeX statement type mapping")
        if self.tex_number_authoritative:
            if (
                self.tex_number_reason != "authoritative"
                or self.tex_source_label is None
                or self.tex_display_number is None
            ):
                raise ValueError(
                    "authoritative TeX identity requires authoritative number facts"
                )
        elif self.tex_number_reason == "authoritative":
            raise ValueError("TeX number authority flag and reason disagree")
        if self.llm_stable_id is None:
            if (
                self.original_llm_type is not None
                or self.original_llm_author_label is not None
            ):
                raise ValueError("original LLM identity requires an LLM statement")
        elif self.original_llm_type is None:
            raise ValueError("an LLM statement requires its original type")
        if self.correction_eligibility is not None and (
            self.correction_eligibility.tex_id != self.tex_id
            or self.correction_eligibility.llm_stable_id != self.llm_stable_id
        ):
            raise ValueError("identity correction eligibility names another link")
        if (self.tex_id is not None and self.llm_stable_id is not None) != (
            self.correction_eligibility is not None
        ):
            raise ValueError(
                "linked statement identity requires correction eligibility"
            )

        original_type = normalize_type(self.original_llm_type) or "other"
        original_label = (
            self.original_llm_author_label.strip()
            if isinstance(self.original_llm_author_label, str)
            and self.original_llm_author_label.strip()
            else None
        )
        type_changed = self.canonical_type != original_type
        label_changed = self.canonical_author_label != original_label
        if self.llm_stable_id is None:
            expected_action: IdentityAction = "recovered"
        elif type_changed and label_changed:
            expected_action = "corrected_type_and_label"
        elif type_changed:
            expected_action = "corrected_type"
        elif label_changed:
            expected_action = "corrected_label"
        else:
            expected_action = "unchanged"
        if self.action != expected_action:
            raise ValueError("statement identity action disagrees with canonical facts")

        untrusted_reasons: dict[str, IdentityReason] = {
            "non_primary_label": "non_primary_label",
            "duplicate_or_colliding_label": "duplicate_label",
            "ambiguous_primary_labels": "ambiguous_conflict",
        }
        expected_untrusted_reason = untrusted_reasons.get(
            self.tex_number_reason or "", "untrusted_aux"
        )
        if self.reason == "llm_only":
            if self.tex_id is not None or self.llm_stable_id is None:
                raise ValueError("LLM-only identity reason disagrees with source facts")
        elif self.reason == "weak_link":
            if self.tex_id is None or self.llm_stable_id is None:
                raise ValueError("weak-link identity reason requires both statements")
        elif self.reason == "strong_tex_identity":
            if not self.tex_number_authoritative:
                raise ValueError("strong TeX identity requires an authoritative number")
        elif self.reason == "ocr_contradiction":
            eligibility = self.correction_eligibility
            if eligibility is None or not (
                eligibility.ocr_type_contradiction
                or eligibility.ocr_label_contradiction
            ):
                raise ValueError("OCR contradiction reason disagrees with source facts")
        elif self.reason != expected_untrusted_reason:
            raise ValueError(
                "untrusted TeX identity reason disagrees with number facts"
            )

    def to_payload(self) -> dict[str, object]:
        return {
            "canonical_type": self.canonical_type,
            "canonical_author_label": self.canonical_author_label,
            "original_llm_type": self.original_llm_type,
            "original_llm_author_label": self.original_llm_author_label,
            "tex_id": self.tex_id,
            "llm_stable_id": self.llm_stable_id,
            "tex_source_environment": self.tex_source_environment,
            "tex_source_title": self.tex_source_title,
            "tex_display_type": self.tex_display_type,
            "tex_canonical_type": self.tex_canonical_type,
            "tex_type_mapping": self.tex_type_mapping,
            "tex_source_label": self.tex_source_label,
            "tex_display_number": self.tex_display_number,
            "tex_number_authoritative": self.tex_number_authoritative,
            "tex_number_reason": self.tex_number_reason,
            "ocr_heading_type": self.ocr_heading_type,
            "ocr_heading_label": self.ocr_heading_label,
            "action": self.action,
            "reason": self.reason,
            "correction_eligibility": (
                self.correction_eligibility.to_payload()
                if self.correction_eligibility is not None
                else None
            ),
        }


def _untrusted_reason(statement: TexStatement) -> IdentityReason:
    reason = statement.number_authority.reason
    if reason == "non_primary_label":
        return "non_primary_label"
    if reason == "duplicate_or_colliding_label":
        return "duplicate_label"
    if reason == "ambiguous_primary_labels":
        return "ambiguous_conflict"
    return "untrusted_aux"


def resolve_statement_identity(
    *,
    statement: TexStatement | None,
    correction_eligibility: StatementCorrectionEligibility | None,
    llm_stable_id: str | None,
    original_llm_type: str | None,
    original_llm_author_label: str | None,
    ocr_heading_type: str | None = None,
    ocr_heading_label: str | None = None,
) -> StatementIdentityDecision:
    """Select one canonical identity while retaining original typed provenance."""

    if correction_eligibility is not None:
        if statement is None or llm_stable_id is None:
            raise ValueError(
                "linked statement identity requires TeX and LLM statements"
            )
        if (
            correction_eligibility.tex_id != statement.tex_id
            or correction_eligibility.llm_stable_id != llm_stable_id
        ):
            raise ValueError("identity correction eligibility names another link")
        if ocr_heading_type is not None or ocr_heading_label is not None:
            raise ValueError("linked OCR heading must come from correction eligibility")
        ocr_heading_type = correction_eligibility.ocr_heading_type
        ocr_heading_label = correction_eligibility.ocr_heading_label
    elif statement is not None and llm_stable_id is not None:
        raise ValueError("linked statement identity requires correction eligibility")
    elif statement is None:
        if llm_stable_id is None:
            raise ValueError("LLM-only identity requires a stable LLM statement")
        if ocr_heading_type is not None or ocr_heading_label is not None:
            raise ValueError("LLM-only identity cannot claim TeX OCR heading evidence")

    llm_type = normalize_type(original_llm_type)
    llm_label = (
        original_llm_author_label.strip()
        if isinstance(original_llm_author_label, str)
        and original_llm_author_label.strip()
        else None
    )
    heading_type = normalize_type(ocr_heading_type)
    heading_label = (
        ocr_heading_label.strip()
        if isinstance(ocr_heading_label, str)
        and canonical_author_label(ocr_heading_label) is not None
        else None
    )
    if statement is None:
        return StatementIdentityDecision(
            canonical_type=llm_type or "other",
            canonical_author_label=llm_label,
            original_llm_type=original_llm_type,
            original_llm_author_label=original_llm_author_label,
            tex_id=None,
            llm_stable_id=llm_stable_id,
            tex_source_environment=None,
            tex_source_title=None,
            tex_display_type=None,
            tex_canonical_type=None,
            tex_type_mapping=None,
            tex_source_label=None,
            tex_display_number=None,
            tex_number_authoritative=False,
            tex_number_reason=None,
            ocr_heading_type=heading_type,
            ocr_heading_label=heading_label,
            action="unchanged",
            reason="llm_only",
        )

    eligibility = correction_eligibility
    strong = eligibility is None or (
        eligibility is not None and eligibility.type_correction_eligible
    )
    canonical_type = statement.canonical_type if strong else llm_type or "other"
    authority = statement.number_authority
    trusted_label = (
        authority.display_number.strip()
        if authority.authoritative and authority.display_number is not None
        else None
    )
    contradiction = bool(
        eligibility is not None and eligibility.ocr_label_contradiction
    )
    label_eligible = eligibility is None or (
        eligibility is not None and eligibility.label_correction_eligible
    )
    if eligibility is not None and eligibility.ocr_label_contradiction:
        canonical_label = llm_label or heading_label
        reason: IdentityReason = "ocr_contradiction"
    elif label_eligible and trusted_label is not None:
        canonical_label = trusted_label
        reason = (
            "ocr_contradiction"
            if contradiction
            or (eligibility is not None and eligibility.ocr_type_contradiction)
            else "strong_tex_identity"
        )
    else:
        canonical_label = llm_label or heading_label
        reason = (
            "ocr_contradiction"
            if contradiction
            or (eligibility is not None and eligibility.ocr_type_contradiction)
            else _untrusted_reason(statement)
            if eligibility is None or eligibility.content_eligible
            else "weak_link"
        )

    type_changed = canonical_type != (llm_type or "other")
    label_changed = canonical_label != llm_label
    if llm_stable_id is None:
        action: IdentityAction = "recovered"
    elif type_changed and label_changed:
        action = "corrected_type_and_label"
    elif type_changed:
        action = "corrected_type"
    elif label_changed:
        action = "corrected_label"
    else:
        action = "unchanged"

    return StatementIdentityDecision(
        canonical_type=canonical_type,
        canonical_author_label=canonical_label,
        original_llm_type=original_llm_type,
        original_llm_author_label=original_llm_author_label,
        tex_id=statement.tex_id,
        llm_stable_id=llm_stable_id,
        tex_source_environment=statement.source_environment,
        tex_source_title=statement.source_title,
        tex_display_type=statement.display_type,
        tex_canonical_type=statement.canonical_type,
        tex_type_mapping=statement.type_mapping,
        tex_source_label=authority.source_label,
        tex_display_number=authority.display_number,
        tex_number_authoritative=authority.authoritative,
        tex_number_reason=authority.reason,
        ocr_heading_type=heading_type,
        ocr_heading_label=heading_label,
        action=action,
        reason=reason,
        correction_eligibility=eligibility,
    )


__all__ = [
    "IdentityAction",
    "IdentityReason",
    "StatementIdentityDecision",
    "resolve_statement_identity",
]
