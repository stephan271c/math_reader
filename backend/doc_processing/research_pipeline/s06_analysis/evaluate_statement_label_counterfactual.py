"""Evaluate qualified TeX identity authority at current production boundaries.

The historical reconciliation adapter cannot evaluate display-label policy: its
archived TeX rows retain source labels, while the archived AUX summary retains
only compiler posture and not label-to-display mappings.  This command therefore
replays the checked-in live TeX source and, when requested, runs the bounded
production AUX compiler to reconstruct canonical display numbers.

The corpus run uses the qualified production policy. Deleted strict-veto and
OCR proof-heading implementations are not reconstructed. Removed proof policy
is represented by bounded reviewed identity/outcome decisions and compared
with current production controls. No statement, proof, or TeX body is
serialized.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Literal

from doc_processing.extraction.parts import FlattenedStatement
from doc_processing.latex_utils.references.normalization import (
    normalize_label_canonical,
    normalize_source_label_key,
    normalize_type,
)
from doc_processing.reconciliation import reconcile_statements
from doc_processing.reconciliation.contracts import ReconciliationResult
from doc_processing.references.tex_overlay import (
    TexReferenceProjectionResult,
    project_reconciled_tex_statement_reference_edges,
)
from doc_processing.tex_source.contracts import (
    AuxCompilationResult,
    ProofOwnershipResolution,
    TexDocumentPosition,
    TexExtractionResult,
    TexProofCandidate,
    TexSourceSpan,
    TexStatement,
    TexStatementDisplayProjection,
)

from .evaluate_reconciliation_corpus import _paper_id
from .run_statement_repair_evaluation import (
    _paper_evaluation_timeout,
    _replay_paper,
)


CURRENT_EVALUATION_SCHEMA_VERSION = "statement-authority-counterfactual-v2"
MAX_REJECTION_EXAMPLES = 24
MAX_POLICY_EXAMPLES = 12
REVIEWED_PROOF_DECISION_SCHEMA_VERSION = "reviewed-proof-policy-controls-v2"
_PROOF_CONTROL_NAMES = {"numbered", "bare", "contradictory", "no_tex"}
_PROOF_HISTORICAL_OUTCOMES = {"attached", "retained", "rejected", "abstained"}
_PROOF_CURRENT_OUTCOMES = _PROOF_HISTORICAL_OUTCOMES | {
    "candidate_reattached",
}
_REVIEWED_PROOF_DECISIONS_PATH = Path(__file__).with_name(
    "reviewed_pre_removal_proof_decisions.json"
)
_REVIEWED_PROOF_ROOT_KEYS = {"schema_version", "cases"}
_REVIEWED_PROOF_CASE_KEYS = {
    "case_id",
    "control",
    "tex_available",
    "statement_identity",
    "heading_identity",
    "historical_outcome",
}
_REVIEWED_PROOF_IDENTITY_KEYS = {"type", "label"}

LabelRelation = Literal["unavailable", "noncanonical", "equal", "unequal"]
AuthorityCohort = Literal[
    "clean_unique",
    "duplicate_label",
    "retained_source",
    "degraded_compile",
    "non_primary_nested_label",
    "cross_object_label_collision",
    "missing_mapping",
    "noncanonical_number",
    "ocr_contradiction",
    "ambiguous_aux_identity",
    "ambiguous_match",
]

_CANONICAL_AUTHOR_LABEL_RE = re.compile(r"^(?:[A-Za-z]?\d+(?:\.\d+)*|[A-Za-z]+)$")


def _reviewed_proof_identity(
    value: object,
    *,
    field_name: str,
    nullable: bool,
) -> dict[str, str | None] | None:
    if value is None:
        if nullable:
            return None
        raise ValueError(f"reviewed proof {field_name} is required")
    if type(value) is not dict or set(value) != _REVIEWED_PROOF_IDENTITY_KEYS:
        raise ValueError(
            f"reviewed proof {field_name} must contain only type and label"
        )
    raw_type = value["type"]
    raw_label = value["label"]
    if raw_type is None:
        if not nullable or raw_label is not None:
            raise ValueError(f"reviewed proof {field_name} type is invalid")
    else:
        if not isinstance(raw_type, str) or not raw_type or len(raw_type) > 32:
            raise ValueError(f"reviewed proof {field_name} type is invalid")
        canonical_type = normalize_type(raw_type)
        if canonical_type is None or canonical_type != raw_type:
            raise ValueError(f"reviewed proof {field_name} type must be canonical")
    if raw_label is not None:
        if not isinstance(raw_label, str) or not raw_label or len(raw_label) > 32:
            raise ValueError(f"reviewed proof {field_name} label is invalid")
        canonical_label = normalize_label_canonical(raw_label)
        if canonical_label != raw_label or not _CANONICAL_AUTHOR_LABEL_RE.fullmatch(
            raw_label
        ):
            raise ValueError(f"reviewed proof {field_name} label must be canonical")
    return {"type": raw_type, "label": raw_label}


def _reviewed_proof_cases(
    reviewed: Mapping[str, object],
) -> tuple[dict[str, object], ...]:
    """Admit the exact bounded, body-free reviewed decision fixture."""

    if type(reviewed) is not dict or set(reviewed) != _REVIEWED_PROOF_ROOT_KEYS:
        raise ValueError("reviewed proof decision root keys do not match the schema")
    if reviewed["schema_version"] != REVIEWED_PROOF_DECISION_SCHEMA_VERSION:
        raise ValueError("reviewed proof decision schema is unsupported")
    raw_cases = reviewed["cases"]
    if not isinstance(raw_cases, list):
        raise ValueError("reviewed proof decisions require a case list")
    if len(raw_cases) != len(_PROOF_CONTROL_NAMES):
        raise ValueError("reviewed proof decisions require exact case coverage")

    cases: list[dict[str, object]] = []
    seen_ids: set[str] = set()
    seen_controls: set[str] = set()
    for raw in raw_cases:
        if type(raw) is not dict or set(raw) != _REVIEWED_PROOF_CASE_KEYS:
            raise ValueError(
                "reviewed proof decision case keys do not match the schema"
            )
        case_id = raw["case_id"]
        control = raw["control"]
        tex_available = raw["tex_available"]
        historical = raw["historical_outcome"]
        if not isinstance(case_id, str) or not case_id:
            raise ValueError("reviewed proof decision requires a case id")
        if case_id in seen_ids:
            raise ValueError("reviewed proof decision case ids must be unique")
        if (
            control not in _PROOF_CONTROL_NAMES
            or historical not in _PROOF_HISTORICAL_OUTCOMES
        ):
            raise ValueError("reviewed proof decision has an invalid bounded outcome")
        if type(tex_available) is not bool:
            raise ValueError("reviewed proof tex_available must be boolean")
        if control in seen_controls:
            raise ValueError("reviewed proof decision controls must be unique")
        statement_identity = _reviewed_proof_identity(
            raw["statement_identity"],
            field_name="statement identity",
            nullable=False,
        )
        heading_identity = _reviewed_proof_identity(
            raw["heading_identity"],
            field_name="heading identity",
            nullable=True,
        )
        seen_ids.add(case_id)
        seen_controls.add(str(control))
        cases.append(
            {
                "case_id": case_id,
                "control": control,
                "tex_available": tex_available,
                "statement_identity": statement_identity,
                "heading_identity": heading_identity,
                "historical_outcome": historical,
            }
        )
    if seen_controls != _PROOF_CONTROL_NAMES:
        raise ValueError("reviewed proof decisions require exact case/control coverage")
    return tuple(cases)


def load_reviewed_proof_policy_decisions() -> dict[str, object]:
    """Load and validate the checked-in, body-free reviewed decisions."""

    reviewed = json.loads(_REVIEWED_PROOF_DECISIONS_PATH.read_text(encoding="utf-8"))
    if not isinstance(reviewed, dict):
        raise ValueError("reviewed proof decision fixture must be an object")
    _reviewed_proof_cases(reviewed)
    return reviewed


def _reviewed_control_tex_result(
    *,
    index: int,
    statement_type: str,
    body: str,
    candidate_proof: str,
    rendered_heading: str | None,
) -> TexExtractionResult:
    """Build the smallest typed TeX authority needed by one reviewed control."""

    statement_id = f"reviewed-statement-{index + 1}"
    source_span = TexSourceSpan(
        "reviewed-proof-policy-control.tex",
        index * 100,
        index * 100 + len(body),
        index + 1,
        index + 1,
    )
    statement = TexStatement(
        tex_id=statement_id,
        canonical_type=statement_type,
        environment_name=statement_type,
        latex_label=None,
        display_number=None,
        raw_tex=body,
        span=source_span,
        source_order=index * 2,
        document_position=TexDocumentPosition(index, 0),
    )
    proof_candidates: tuple[TexProofCandidate, ...] = ()
    proof_display_projections: dict[str, TexStatementDisplayProjection] = {}
    if rendered_heading is not None:
        proof_id = f"reviewed-proof-{index + 1}"
        proof_candidates = (
            TexProofCandidate(
                proof_id=proof_id,
                raw_tex=candidate_proof,
                span=TexSourceSpan(
                    "reviewed-proof-policy-control.tex",
                    index * 100 + len(body) + 1,
                    index * 100 + len(body) + 1 + len(candidate_proof),
                    index + 1,
                    index + 1,
                ),
                source_order=index * 2 + 1,
                title=rendered_heading,
                ownership=ProofOwnershipResolution(
                    status="resolved",
                    claim_kind="structural",
                    owner_statement_id=statement_id,
                    method="structural",
                ),
                document_position=TexDocumentPosition(index, len(body) + 1),
            ),
        )
        proof_display_projections[proof_id] = TexStatementDisplayProjection(
            status="rendered",
            markdown=candidate_proof,
        )
    return TexExtractionResult(
        schema_version=1,
        status="available",
        selected_root="reviewed-proof-policy-control.tex",
        reachable_files=("reviewed-proof-policy-control.tex",),
        alternative_roots=(),
        source_tree_hash=f"reviewed-proof-policy-control-{index + 1}",
        statements=(statement,),
        proof_candidates=proof_candidates,
        reference_mentions=(),
        reference_targets=(),
        aux=AuxCompilationResult(),
        proof_display_projections=proof_display_projections,
    )


def evaluate_current_proof_policy_controls(
    reviewed: Mapping[str, object],
) -> dict[str, dict[str, object]]:
    """Derive bounded control facts through the production reconciliation API."""

    controls: dict[str, dict[str, object]] = {}
    for index, case in enumerate(_reviewed_proof_cases(reviewed)):
        case_id = str(case["case_id"])
        control = str(case["control"])
        identity = case["statement_identity"]
        if not isinstance(identity, dict):  # Guaranteed by the reader above.
            raise AssertionError("validated statement identity was not retained")
        statement_type = str(identity["type"])
        author_label = identity["label"]
        heading_identity = case["heading_identity"]
        if heading_identity is None:
            rendered_heading = None
        else:
            if not isinstance(heading_identity, dict):  # Guaranteed by validation.
                raise AssertionError("validated heading identity was not retained")
            heading_type = heading_identity["type"]
            heading_label = heading_identity["label"]
            if heading_type is None:
                rendered_heading = "Proof."
            else:
                rendered_heading = f"Proof of {str(heading_type).title()}"
                if heading_label is not None:
                    rendered_heading += f" {heading_label}"
                rendered_heading += "."
        body = f"Every bounded policy control {index + 1} has a unique stable witness."
        existing_proof = (
            f"The retained pre-existing proof witness {index + 1} remains authoritative."
            if control == "contradictory"
            else None
        )
        candidate_proof = f"The independently discovered candidate proof witness {index + 1} is complete."
        statement_heading = statement_type.title()
        if author_label is not None:
            statement_heading += f" {author_label}"
        statement_heading += "."
        markdown_parts = [
            f"{statement_heading} {body}",
            *([rendered_heading] if rendered_heading is not None else []),
            candidate_proof,
        ]
        markdown = "\n\n".join(markdown_parts)
        start = markdown.index(body)
        statement = FlattenedStatement.from_payload(
            {
                "type": statement_type.title(),
                "author_label": author_label,
                "system_number": str(index + 1),
                "inferred": False,
                "statement": body,
                "proof": existing_proof,
                "equations": [],
                "references": [],
                "index": 0,
                "part_file": "reviewed-proof-policy-controls.json",
                "part_statement_index": 0,
            }
        )
        tex_result = (
            _reviewed_control_tex_result(
                index=index,
                statement_type=statement_type,
                body=body,
                candidate_proof=candidate_proof,
                rendered_heading=rendered_heading,
            )
            if case["tex_available"] is True
            else None
        )
        result = reconcile_statements(
            (statement,),
            markdown_text=markdown,
            tex_result=tex_result,
            llm_spans={0: (start, start + len(body))},
        )
        current_proof = result.statements[0]["proof"]
        if existing_proof is not None:
            if current_proof == existing_proof:
                outcome = "retained"
            elif current_proof == candidate_proof:
                outcome = "candidate_reattached"
            else:
                outcome = "rejected"
        else:
            outcome = "attached" if current_proof == candidate_proof else "abstained"
        controls[case_id] = {
            "outcome": outcome,
            "constructed_statement_heading": statement_heading,
            "reconciled_author_label": result.statements[0]["author_label"],
            "rendered_heading": rendered_heading,
            "tex_input_status": "available" if tex_result is not None else "absent",
            "proof_candidate_count": (
                len(tex_result.proof_candidates) if tex_result is not None else 0
            ),
            "constructed_tex_proof_title": (
                tex_result.proof_candidates[0].title
                if tex_result is not None and len(tex_result.proof_candidates) == 1
                else None
            ),
            "proof_decision": (
                result.proof_decisions[0].decision if result.proof_decisions else None
            ),
            "retained_existing_proof": current_proof == existing_proof
            if existing_proof is not None
            else None,
            "attached_candidate_proof": current_proof == candidate_proof,
        }
    return controls


def reviewed_proof_policy_comparison(
    *, include_details: bool = True
) -> dict[str, object]:
    """Compare reviewed historical decisions with production-derived controls."""

    reviewed = load_reviewed_proof_policy_decisions()
    return compare_reviewed_proof_policy_decisions(
        reviewed,
        evaluate_current_proof_policy_controls(reviewed),
        include_details=include_details,
    )


def compare_reviewed_proof_policy_decisions(
    reviewed: Mapping[str, object],
    current_controls: Mapping[str, Mapping[str, object]],
    *,
    include_details: bool = True,
) -> dict[str, object]:
    """Compare bounded reviewed legacy decisions with current production output."""

    cases: list[dict[str, object]] = []
    for raw in _reviewed_proof_cases(reviewed):
        case_id = str(raw["case_id"])
        control = raw["control"]
        historical = raw["historical_outcome"]
        current_control = current_controls.get(case_id)
        if not isinstance(current_control, Mapping):
            raise ValueError(f"current proof control is missing for {case_id!r}")
        current = current_control.get("outcome")
        if current not in _PROOF_CURRENT_OUTCOMES:
            raise ValueError(f"current proof outcome is missing for {case_id!r}")
        cases.append(
            {
                "case_id": case_id,
                "control": control,
                "tex_available": raw["tex_available"],
                "statement_identity": raw["statement_identity"],
                "heading_identity": raw["heading_identity"],
                "historical_outcome": historical,
                "current_outcome": current,
                "changed": historical != current,
            }
        )
    if set(current_controls) != {str(case["case_id"]) for case in cases}:
        raise ValueError("current proof outcomes do not match reviewed case identities")
    historical_counts = Counter(str(case["historical_outcome"]) for case in cases)
    current_counts = Counter(str(case["current_outcome"]) for case in cases)
    return {
        "schema_version": REVIEWED_PROOF_DECISION_SCHEMA_VERSION,
        "case_count": len(cases),
        "changed_count": sum(bool(case["changed"]) for case in cases),
        "historical_outcomes": dict(sorted(historical_counts.items())),
        "current_outcomes": dict(sorted(current_counts.items())),
        "no_tex_recall_loss_count": sum(
            case["tex_available"] is False
            and case["historical_outcome"] == "attached"
            and case["current_outcome"] == "abstained"
            for case in cases
        ),
        "controls": dict(
            sorted(Counter(str(case["control"]) for case in cases).items())
        ),
        "examples": cases if include_details else [],
    }


@dataclass(frozen=True, slots=True)
class _EvaluationJob:
    paper_id: str
    data_root: Path
    processed_data_root: Path
    processed_output_root: Path
    model: str
    compile_aux: bool
    aux_timeout_seconds: float
    paper_timeout_seconds: float
    include_details: bool


def _label_relation(tex_label: object, llm_label: object) -> LabelRelation:
    normalized_tex = normalize_label_canonical(tex_label)
    normalized_llm = normalize_label_canonical(llm_label)
    if normalized_tex is None or normalized_llm is None:
        return "unavailable"
    if not _CANONICAL_AUTHOR_LABEL_RE.fullmatch(
        normalized_tex
    ) or not _CANONICAL_AUTHOR_LABEL_RE.fullmatch(normalized_llm):
        return "noncanonical"
    return "equal" if normalized_tex == normalized_llm else "unequal"


def _bounded_rejection_example(
    *,
    paper_id: str,
    tex_index: int,
    tex_id: str,
    llm_stable_id: str,
    tex_label: str,
    llm_label: str,
    tex_type: str | None,
    llm_type: str | None,
    exact_safe: bool,
    recall: float,
    precision: float,
    ordered_similarity: float,
    body_repair_action: str,
) -> dict[str, object]:
    return {
        "paper_id": paper_id,
        "tex_index": tex_index,
        "tex_id": tex_id,
        "llm_stable_id": llm_stable_id,
        "tex_label": tex_label,
        "llm_label": llm_label,
        "tex_type": tex_type,
        "llm_type": llm_type,
        "exact_safe": exact_safe,
        "tex_recall": round(recall, 9),
        "llm_precision": round(precision, 9),
        "ordered_similarity": round(ordered_similarity, 9),
        "body_repair_action": body_repair_action,
        "evidence": "canonical_unequal_display_labels",
    }


def _mapping_classifications(result: ReconciliationResult) -> Counter[str]:
    reference_actions = {
        row.target_tex_index: row.action
        for row in result.reference_recovery_decisions
        if row.action in {"aliased", "admitted"}
    }
    merged_roles = {
        segment.tex_id: segment.role
        for decision in result.merged_row_recovery_decisions
        if decision.action == "split_recovered"
        for segment in decision.segments
        if segment.role in {"owner", "recovered"}
    }
    counts: Counter[str] = Counter()
    for tex_index, _ in result.tex_to_final_index:
        link = result.link_decisions[tex_index]
        if reference_actions.get(tex_index) == "aliased":
            category = "reference_alias"
        elif reference_actions.get(tex_index) == "admitted":
            category = "reference_admitted"
        elif merged_roles.get(link.tex_id) == "owner":
            category = "merged_row_owner"
        elif merged_roles.get(link.tex_id) == "recovered":
            category = "merged_row_recovered"
        elif link.outcome == "linked" and link.link_method == "definitive_alignment":
            category = "definitive_link"
        elif link.outcome == "linked":
            raise ValueError(f"mapped link lacks typed provenance: {link.tex_id}")
        else:
            category = "ordinary_statement_recovery"
        counts[category] += 1
    return counts


def _statement_recoveries(counts: Mapping[str, int]) -> int:
    return sum(
        counts.get(name, 0)
        for name in (
            "ordinary_statement_recovery",
            "reference_admitted",
            "merged_row_recovered",
        )
    )


def _authority_cohort(
    *,
    tex_index: int,
    tex_result: TexExtractionResult,
    result: ReconciliationResult,
) -> AuthorityCohort:
    """Classify one source row from typed production authority evidence."""

    statement = tex_result.statements[tex_index]
    authority = statement.number_authority
    link = result.link_decisions[tex_index]
    if (
        link.outcome == "unlinked"
        and link.reason == "admissible_pair_assigned_elsewhere"
    ):
        return "ambiguous_match"
    final_index = dict(result.tex_to_final_index).get(tex_index)
    if final_index is not None and result.statement_identity_decisions:
        identity = result.statement_identity_decisions[final_index]
        if identity.reason == "ocr_contradiction":
            return "ocr_contradiction"
        if identity.reason == "ambiguous_conflict":
            return "ambiguous_aux_identity"
    if authority.authoritative:
        return "clean_unique"
    if authority.reason == "duplicate_or_colliding_label":
        label = authority.source_label
        cross_object = any(
            label is not None
            and target.target_kind != "statement"
            and normalize_source_label_key(target.latex_label) == label
            for target in tex_result.reference_targets
        )
        if cross_object:
            return "cross_object_label_collision"
        return "duplicate_label"
    return {
        "retained_source": "retained_source",
        "degraded_compile": "degraded_compile",
        "non_primary_label": "non_primary_nested_label",
        "missing_mapping": "missing_mapping",
        "noncanonical_number": "noncanonical_number",
        "ambiguous_primary_labels": "ambiguous_aux_identity",
        "inconsistent_mapping": "ambiguous_aux_identity",
        "unlabeled": "missing_mapping",
    }[authority.reason]


def _mapping_digest(result: ReconciliationResult) -> str:
    encoded = json.dumps(result.tex_to_final_index, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _policy_counts(
    *,
    tex_result: TexExtractionResult,
    result: ReconciliationResult,
    projection: TexReferenceProjectionResult | None,
) -> dict[str, object]:
    """Project bounded policy outcomes from final typed production decisions."""

    cohorts = Counter(
        _authority_cohort(tex_index=index, tex_result=tex_result, result=result)
        for index in range(len(tex_result.statements))
    )
    authority_reasons = Counter(
        row.number_authority.reason for row in tex_result.statements
    )
    qualified = sum(row.number_authority.authoritative for row in tex_result.statements)
    identities = result.statement_identity_decisions
    mapping = dict(result.tex_to_final_index)
    statement_outcomes: Counter[str] = Counter()
    for tex_index, link in enumerate(result.link_decisions):
        final_index = mapping.get(tex_index)
        if final_index is None:
            outcome = (
                "ambiguous"
                if link.reason == "admissible_pair_assigned_elsewhere"
                else "rejected"
            )
        else:
            identity = identities[final_index]
            if identity.reason in {"ocr_contradiction", "ambiguous_conflict"}:
                outcome = "ambiguous"
            elif identity.action.startswith("corrected_"):
                outcome = "corrected"
            else:
                outcome = "retained"
        statement_outcomes[outcome] += 1

    identity_actions = Counter(row.action for row in identities)
    identity_reasons = Counter(row.reason for row in identities)
    preserved_ocr_aliases = sum(
        row.original_llm_author_label is not None
        and row.canonical_author_label != row.original_llm_author_label
        for row in identities
    )
    proofs = result.proof_decisions
    safe_projection_ids = {
        proof_id
        for proof_id, projection in tex_result.proof_display_projections.items()
        if projection.status == "rendered" and projection.markdown is not None
    }
    proof_counts = Counter()
    for proof in proofs:
        proof_counts[f"decision:{proof.decision}"] += 1
        proof_counts[f"ownership:{proof.ownership.status}"] += 1
        if proof.ownership_method is not None:
            proof_counts[f"owner_method:{proof.ownership_method}"] += 1
        if proof.proof_text_origin is not None:
            proof_counts[f"text_origin:{proof.proof_text_origin}"] += 1
        if (
            proof.markdown_start_offset is not None
            and proof.markdown_end_offset is not None
        ):
            proof_counts["content_only_ocr_location"] += 1
        if (
            proof.proof_text_origin == "tex"
            and proof.markdown_start_offset is None
            and proof.markdown_end_offset is None
        ):
            proof_counts["tex_only_null_geometry"] += 1
    proof_counts["safe_tex_display_projection"] = len(safe_projection_ids)
    proof_counts["without_safe_tex_display_projection"] = sum(
        proof.proof_id not in safe_projection_ids for proof in proofs
    )
    recovery_actions = Counter(
        row.action for row in result.reference_recovery_decisions
    )
    type_mappings = Counter(
        row.tex_type_mapping for row in identities if row.tex_type_mapping is not None
    )
    projection_totals = projection.totals.to_payload() if projection is not None else {}
    return {
        "aux_identity": {
            "qualified": qualified,
            "rejected": len(tex_result.statements) - qualified,
            "by_reason": dict(sorted(authority_reasons.items())),
            "by_cohort": dict(sorted(cohorts.items())),
        },
        "statements": {
            "outcomes": dict(sorted(statement_outcomes.items())),
            "identity_actions": dict(sorted(identity_actions.items())),
            "identity_reasons": dict(sorted(identity_reasons.items())),
            "canonical_type_corrections": identity_actions["corrected_type"]
            + identity_actions["corrected_type_and_label"],
            "canonical_label_corrections": identity_actions["corrected_label"]
            + identity_actions["corrected_type_and_label"],
            "preserved_original_ocr_aliases": preserved_ocr_aliases,
        },
        "proofs": dict(sorted(proof_counts.items())),
        "references": {
            "recovery_actions": dict(sorted(recovery_actions.items())),
            "projection_totals": projection_totals,
        },
        "source_types": dict(sorted(type_mappings.items())),
        "final_union": {
            "statement_count": len(result.statements),
            "mapped_tex_statement_count": len(result.tex_to_final_index),
            "duplicate_final_mapping_count": (
                len(result.tex_to_final_index)
                - len({final for _, final in result.tex_to_final_index})
            ),
            "tex_to_final_mapping_sha256": _mapping_digest(result),
        },
        "coverage": {
            "statements_without_labels": sum(
                row.number_authority.source_label is None
                for row in tex_result.statements
            ),
            "mappings_without_fresh_provenance": sum(
                row.number_authority.mapping_origin not in {None, "fresh_success"}
                for row in tex_result.statements
            ),
            "proofs_without_safe_display_projection": proof_counts[
                "without_safe_tex_display_projection"
            ],
        },
    }


def _policy_examples(
    *, paper_id: str, result: ReconciliationResult
) -> list[dict[str, object]]:
    examples: list[dict[str, object]] = []
    for row in result.statement_identity_decisions:
        if row.action == "unchanged" and row.reason not in {
            "ocr_contradiction",
            "ambiguous_conflict",
            "duplicate_label",
            "non_primary_label",
        }:
            continue
        examples.append(
            {
                "paper_id": paper_id,
                "tex_id": row.tex_id,
                "llm_stable_id": row.llm_stable_id,
                "action": row.action,
                "reason": row.reason,
                "original_type": normalize_type(row.original_llm_type),
                "canonical_type": row.canonical_type,
                "original_author_label": row.original_llm_author_label,
                "canonical_author_label": row.canonical_author_label,
                "tex_number_reason": row.tex_number_reason,
                "tex_type_mapping": row.tex_type_mapping,
            }
        )
        if len(examples) == MAX_POLICY_EXAMPLES:
            break
    return examples


def evaluate_current_paper(
    *,
    paper_id: str,
    tex_result: TexExtractionResult,
    llm_rows: Sequence[FlattenedStatement],
    current_reconciliation: ReconciliationResult,
    current_projection: TexReferenceProjectionResult | None = None,
    include_details: bool = True,
) -> dict[str, object]:
    """Summarize one current-production reconciliation without a false baseline."""

    llm_by_id = {f"{row.part_file}#{row.part_statement_index}": row for row in llm_rows}
    current_mapping = _mapping_classifications(current_reconciliation)
    current_repairs = Counter(
        row.action for row in current_reconciliation.body_repair_decisions
    )
    counts: Counter[str] = Counter()
    counts["tex_rows"] = len(tex_result.statements)
    counts["current_policy_rejections"] = len(
        current_reconciliation.statement_link_identity_conflicts
    )
    counts["current_definitive_links"] = 0
    counts["current_policy_rejections_exact"] = 0
    counts["current_policy_rejections_fuzzy"] = 0
    examples: list[dict[str, object]] = []
    for tex_index, decision in enumerate(current_reconciliation.link_decisions):
        if (
            decision.outcome != "linked"
            or decision.link_method != "definitive_alignment"
        ):
            continue
        assert decision.llm_stable_id is not None and decision.scores is not None
        llm = llm_by_id[decision.llm_stable_id]
        tex = tex_result.statements[tex_index]
        counts["current_definitive_links"] += 1
        relation = _label_relation(tex.display_number, llm.author_label)
        counts[f"label_relation:{relation}"] += 1
        if relation == "equal" and normalize_type(tex.canonical_type) != normalize_type(
            llm.type
        ):
            counts["retained_equal_label_type_mismatches"] += 1
    tex_index_by_id = {
        statement.tex_id: index for index, statement in enumerate(tex_result.statements)
    }
    for conflict in current_reconciliation.statement_link_identity_conflicts:
        counts[
            "current_policy_rejections_exact"
            if conflict.exact_safe
            else "current_policy_rejections_fuzzy"
        ] += 1
        if len(examples) < MAX_REJECTION_EXAMPLES:
            tex_index = tex_index_by_id[conflict.tex_id]
            tex = tex_result.statements[tex_index]
            llm = llm_by_id[conflict.llm_stable_id]
            repair = next(
                (
                    row.action
                    for row in current_reconciliation.body_repair_decisions
                    if row.tex_id == conflict.tex_id
                    and row.llm_stable_id == conflict.llm_stable_id
                ),
                "not_applicable",
            )
            examples.append(
                _bounded_rejection_example(
                    paper_id=paper_id,
                    tex_index=tex_index,
                    tex_id=conflict.tex_id,
                    llm_stable_id=conflict.llm_stable_id,
                    tex_label=conflict.tex_label,
                    llm_label=conflict.llm_label,
                    tex_type=normalize_type(tex.canonical_type),
                    llm_type=normalize_type(llm.type),
                    exact_safe=conflict.exact_safe,
                    recall=conflict.scores.multiset_recall,
                    precision=conflict.scores.multiset_precision,
                    ordered_similarity=conflict.scores.ordered_similarity,
                    body_repair_action=repair,
                )
            )
    label_available = counts["label_relation:equal"] + counts["label_relation:unequal"]
    current_recoveries = _statement_recoveries(current_mapping)
    current_policy = _policy_counts(
        tex_result=tex_result,
        result=current_reconciliation,
        projection=current_projection,
    )
    return {
        "schema_version": CURRENT_EVALUATION_SCHEMA_VERSION,
        "paper_id": paper_id,
        "aux_status": tex_result.aux.status,
        "aux_mapping_count": len(tex_result.aux.label_to_display_number),
        "counts": dict(sorted(counts.items())),
        "coverage": {
            "selected_links_with_both_labels": label_available,
            "selected_link_label_coverage": (
                label_available / counts["current_definitive_links"]
                if counts["current_definitive_links"]
                else None
            ),
            "equal_labels": counts["label_relation:equal"],
            "unequal_labels": counts["label_relation:unequal"],
            "unavailable_labels": counts["label_relation:unavailable"],
            "noncanonical_labels": counts["label_relation:noncanonical"],
        },
        "current": {
            "mapping_classifications": dict(sorted(current_mapping.items())),
            "body_repair_actions": dict(sorted(current_repairs.items())),
            "statement_recoveries": current_recoveries,
            "final_statement_count": len(current_reconciliation.statements),
            "rejected_links": counts["current_policy_rejections"],
            "rejected_exact_links": counts["current_policy_rejections_exact"],
            "rejected_fuzzy_links": counts["current_policy_rejections_fuzzy"],
        },
        "authority_policy": {"current_production": current_policy},
        "policy_examples": (
            _policy_examples(paper_id=paper_id, result=current_reconciliation)
            if include_details
            else []
        ),
        "rejection_examples": examples if include_details else [],
    }


def _evaluate_job(job: _EvaluationJob) -> dict[str, object]:
    try:
        with _paper_evaluation_timeout(job.paper_timeout_seconds):
            replay = _replay_paper(
                paper_id=job.paper_id,
                data_root=job.data_root,
                processed_data_root=job.processed_data_root,
                processed_output_root=job.processed_output_root,
                model=job.model,
                compile_aux_enabled=job.compile_aux,
                aux_timeout_seconds=job.aux_timeout_seconds,
            )
            current_projection = project_reconciled_tex_statement_reference_edges(
                replay.result.statements,
                tex_result=replay.tex_result,
                reconciliation=replay.result,
            )
        return {
            "status": "evaluated",
            "paper": evaluate_current_paper(
                paper_id=job.paper_id,
                tex_result=replay.tex_result,
                llm_rows=replay.llm_rows,
                current_reconciliation=replay.result,
                current_projection=current_projection,
                include_details=job.include_details,
            ),
        }
    except (FileNotFoundError, TimeoutError, ValueError, OSError) as exc:
        return {
            "status": "skipped",
            "paper_id": job.paper_id,
            "reason_type": type(exc).__name__,
            "reason_code": "paper_replay_unavailable",
        }


def _sum_nested_counts(
    papers: Sequence[Mapping[str, object]], key: str
) -> Counter[str]:
    total: Counter[str] = Counter()
    for paper in papers:
        values = paper.get(key)
        if not isinstance(values, Mapping):
            raise ValueError(f"current paper field {key!r} must be an object")
        for name, value in values.items():
            if isinstance(value, int) and not isinstance(value, bool):
                total[str(name)] += value
    return total


def _sum_required_count(papers: Sequence[Mapping[str, object]], key: str) -> int:
    total = 0
    for paper in papers:
        values = paper.get("counts")
        if not isinstance(values, Mapping):
            raise ValueError("current paper counts must be an object")
        value = values.get(key)
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(f"current v2 evaluation count {key!r} must be an integer")
        total += value
    return total


def _require_current_v2_paper(paper: Mapping[str, object]) -> None:
    if paper.get("schema_version") != CURRENT_EVALUATION_SCHEMA_VERSION:
        raise ValueError(
            "paper schema_version must identify the current v2 evaluation shape"
        )
    misleading = {"baseline", "counterfactual"} & set(paper)
    if misleading:
        raise ValueError(
            "current v2 paper cannot contain baseline/counterfactual fields"
        )
    if not isinstance(paper.get("current"), Mapping):
        raise ValueError("current v2 paper.current must be an object")
    policy = paper.get("authority_policy")
    if not isinstance(policy, Mapping):
        raise ValueError("current v2 authority_policy must be an object")
    if {"previous_strict_veto", "qualified_production", "deltas"} & set(policy):
        raise ValueError("current v2 authority_policy contains a misleading old shape")
    if not isinstance(policy.get("current_production"), Mapping):
        raise ValueError(
            "current v2 authority_policy.current_production must be an object"
        )


def _sum_section_counts(
    papers: Sequence[Mapping[str, object]], section: str, key: str
) -> Counter[str]:
    total: Counter[str] = Counter()
    for paper in papers:
        section_value = paper.get(section)
        if not isinstance(section_value, Mapping):
            raise ValueError(f"current paper field {section!r} must be an object")
        values = section_value.get(key)
        if not isinstance(values, Mapping):
            raise ValueError(f"current paper field {section}.{key} must be an object")
        for name, value in values.items():
            if isinstance(value, int) and not isinstance(value, bool):
                total[str(name)] += value
    return total


def _add_numeric_tree(
    destination: dict[str, object], values: Mapping[str, object]
) -> None:
    for key, value in values.items():
        name = str(key)
        if isinstance(value, int) and not isinstance(value, bool):
            destination[name] = int(destination.get(name, 0)) + value
        elif isinstance(value, Mapping):
            child = destination.setdefault(name, {})
            if not isinstance(child, dict):
                raise ValueError("authority policy aggregation shape changed")
            _add_numeric_tree(child, value)


def _aggregate_current_policy(
    papers: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    aggregated: dict[str, object] = {}
    for paper in papers:
        policy = paper.get("authority_policy")
        if not isinstance(policy, Mapping) or not isinstance(
            policy.get("current_production"), Mapping
        ):
            raise ValueError(
                "current v2 authority_policy.current_production must be an object"
            )
        _add_numeric_tree(aggregated, policy["current_production"])  # type: ignore[arg-type]
    return aggregated


def _paper_has_duplicate_final_mapping(paper: Mapping[str, object]) -> bool:
    policy = paper.get("authority_policy")
    if not isinstance(policy, Mapping):
        return False
    current = policy.get("current_production")
    if not isinstance(current, Mapping):
        return False
    final_union = current.get("final_union")
    return isinstance(final_union, Mapping) and bool(
        final_union.get("duplicate_final_mapping_count")
    )


def aggregate_current_evaluation(
    results: Sequence[Mapping[str, object]],
    *,
    compile_aux: bool,
    requested_paper_count: int,
    include_details: bool = True,
) -> dict[str, object]:
    papers: list[Mapping[str, object]] = []
    for result in results:
        if result.get("status") != "evaluated":
            continue
        paper = result.get("paper")
        if not isinstance(paper, Mapping):
            raise ValueError("evaluated result requires a current paper object")
        _require_current_v2_paper(paper)
        papers.append(paper)
    skipped = [dict(result) for result in results if result.get("status") == "skipped"]
    counts = _sum_nested_counts(papers, "counts")
    current_mapping = _sum_section_counts(papers, "current", "mapping_classifications")
    current_repairs = _sum_section_counts(papers, "current", "body_repair_actions")
    current_links = _sum_required_count(papers, "current_definitive_links")
    label_available = counts["label_relation:equal"] + counts["label_relation:unequal"]
    rejected = _sum_required_count(papers, "current_policy_rejections")
    rejected_exact = _sum_required_count(papers, "current_policy_rejections_exact")
    rejected_fuzzy = _sum_required_count(papers, "current_policy_rejections_fuzzy")
    examples = sorted(
        (
            example
            for paper in papers
            for example in paper.get("rejection_examples", [])
            if isinstance(example, Mapping)
        ),
        key=lambda row: (
            str(row.get("paper_id")),
            int(row.get("tex_index", 0)),
            str(row.get("tex_id")),
        ),
    )[:MAX_REJECTION_EXAMPLES]
    aux_status_counts = Counter(str(paper["aux_status"]) for paper in papers)
    current_recoveries = _statement_recoveries(current_mapping)
    current_mapped = sum(current_mapping.values())
    current_final_count = sum(
        int(paper["current"]["final_statement_count"])  # type: ignore[index]
        for paper in papers
    )
    current_policy = _aggregate_current_policy(papers)
    policy_examples = sorted(
        (
            example
            for paper in papers
            for example in paper.get("policy_examples", [])
            if isinstance(example, Mapping)
        ),
        key=lambda row: (
            str(row.get("paper_id")),
            str(row.get("tex_id")),
            str(row.get("llm_stable_id")),
        ),
    )[:MAX_POLICY_EXAMPLES]
    aux_failure_papers = sum(paper.get("aux_status") != "available" for paper in papers)
    papers_with_duplicate_mapping = sum(
        _paper_has_duplicate_final_mapping(paper) for paper in papers
    )
    proof_policy_comparison = reviewed_proof_policy_comparison(
        include_details=include_details
    )
    return {
        "schema_version": CURRENT_EVALUATION_SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "policy": {
            "corpus_result": "current production replay",
            "reviewed_comparison_scope": "bounded reviewed proof-policy controls",
            "historical_proof_heading_implementation_replayed": False,
            "reviewed_historical_proof_decisions_compared": True,
            "current_statement_reconciliation_evaluated": bool(papers),
        },
        "scope": {
            "requested_paper_count": requested_paper_count,
            "evaluated_paper_count": len(papers),
            "skipped_paper_count": len(skipped),
            "compile_aux": compile_aux,
            "aux_status_counts": dict(sorted(aux_status_counts.items())),
            "papers_with_aux_mappings": sum(
                int(paper.get("aux_mapping_count", 0)) > 0 for paper in papers
            ),
            "aux_mapping_count": sum(
                int(paper.get("aux_mapping_count", 0)) for paper in papers
            ),
            "papers_with_duplicate_final_mapping": papers_with_duplicate_mapping,
            "coverage_limitations": {
                "papers_skipped": len(skipped),
                "aux_failures": aux_failure_papers,
                "statements_without_labels": int(
                    current_policy.get("coverage", {}).get(  # type: ignore[union-attr]
                        "statements_without_labels", 0
                    )
                ),
                "mappings_without_fresh_provenance": int(
                    current_policy.get("coverage", {}).get(  # type: ignore[union-attr]
                        "mappings_without_fresh_provenance", 0
                    )
                ),
                "proofs_without_safe_display_projection": int(
                    current_policy.get("coverage", {}).get(  # type: ignore[union-attr]
                        "proofs_without_safe_display_projection", 0
                    )
                ),
                "historical_proof_heading_implementation_unavailable": True,
            },
        },
        "reviewed_proof_policy": proof_policy_comparison,
        "coverage": {
            "current_definitive_links": current_links,
            "selected_links_with_both_labels": label_available,
            "selected_link_label_coverage": (
                label_available / current_links if current_links else None
            ),
            "equal_labels": counts["label_relation:equal"],
            "unequal_labels": counts["label_relation:unequal"],
            "unavailable_labels": counts["label_relation:unavailable"],
            "noncanonical_labels": counts["label_relation:noncanonical"],
            "retained_equal_label_type_mismatches": counts[
                "retained_equal_label_type_mismatches"
            ],
        },
        "current": {
            "mapping_classifications": dict(sorted(current_mapping.items())),
            "body_repair_actions": dict(sorted(current_repairs.items())),
            "statement_recoveries": current_recoveries,
            "mapped_tex_statements": current_mapped,
            "unmapped_tex_statements": counts["tex_rows"] - current_mapped,
            "final_statement_count": current_final_count,
            "rejected_links": rejected,
            "rejected_exact_links": rejected_exact,
            "rejected_fuzzy_links": rejected_fuzzy,
        },
        "authority_policy": {"current_production": current_policy},
        "policy_examples": policy_examples if include_details else [],
        "rejection_examples": examples if include_details else [],
        "skipped": (
            skipped
            if include_details
            else [
                {
                    "status": "skipped",
                    "paper_id": row.get("paper_id"),
                    "reason_type": row.get("reason_type"),
                }
                for row in skipped
            ]
        ),
        "papers": (
            sorted(papers, key=lambda paper: str(paper["paper_id"]))
            if include_details
            else []
        ),
    }


def evaluate_corpus(
    *,
    data_root: Path,
    processed_data_root: Path,
    processed_output_root: Path,
    model: str = "GLM-5",
    paper_ids: Sequence[str] = (),
    limit: int | None = None,
    workers: int = 1,
    compile_aux: bool = False,
    aux_timeout_seconds: float = 45.0,
    paper_timeout_seconds: float = 300.0,
    include_details: bool = True,
) -> dict[str, object]:
    if workers < 1:
        raise ValueError("evaluation workers must be positive")
    discovered = sorted(
        {
            _paper_id(path)
            for path in processed_output_root.glob(
                f"**/llm_output/{model}/resolved_statements.json"
            )
        }
    )
    requested = set(paper_ids)
    if requested:
        discovered = [paper_id for paper_id in discovered if paper_id in requested]
    if limit is not None:
        if limit < 1:
            raise ValueError("evaluation limit must be positive")
        discovered = discovered[:limit]
    jobs = tuple(
        _EvaluationJob(
            paper_id,
            data_root,
            processed_data_root,
            processed_output_root,
            model,
            compile_aux,
            aux_timeout_seconds,
            paper_timeout_seconds,
            include_details,
        )
        for paper_id in discovered
    )
    if workers == 1:
        results = tuple(_evaluate_job(job) for job in jobs)
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            results = tuple(executor.map(_evaluate_job, jobs))
    return aggregate_current_evaluation(
        results,
        compile_aux=compile_aux,
        requested_paper_count=len(jobs),
        include_details=include_details,
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--processed-data-root", type=Path, required=True)
    parser.add_argument("--processed-output-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="GLM-5")
    parser.add_argument("--paper-id", action="append", default=[])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--compile-aux", action="store_true")
    parser.add_argument("--aux-timeout-seconds", type=float, default=45.0)
    parser.add_argument("--paper-timeout-seconds", type=float, default=300.0)
    parser.add_argument("--compact", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    report = evaluate_corpus(
        data_root=args.data_root,
        processed_data_root=args.processed_data_root,
        processed_output_root=args.processed_output_root,
        model=args.model,
        paper_ids=args.paper_id,
        limit=args.limit,
        workers=args.workers,
        compile_aux=args.compile_aux,
        aux_timeout_seconds=args.aux_timeout_seconds,
        paper_timeout_seconds=args.paper_timeout_seconds,
        include_details=not args.compact,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "scope": report["scope"],
                "coverage": report["coverage"],
                "current": report["current"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
