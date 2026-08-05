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
from doc_processing.tex_source.contracts import TexExtractionResult

from .evaluate_reconciliation_corpus import _paper_id
from .run_statement_repair_evaluation import (
    _paper_evaluation_timeout,
    _replay_paper,
)


COUNTERFACTUAL_SCHEMA_VERSION = "statement-authority-counterfactual-v2"
MAX_REJECTION_EXAMPLES = 24
MAX_POLICY_EXAMPLES = 12
REVIEWED_PROOF_DECISION_SCHEMA_VERSION = "reviewed-proof-heading-decisions-v1"
_PROOF_CONTROL_NAMES = {"numbered", "bare", "contradictory", "no_tex"}
_PROOF_OUTCOMES = {"attached", "retained", "rejected", "abstained"}
_REVIEWED_PROOF_DECISIONS_PATH = Path(__file__).with_name(
    "reviewed_pre_removal_proof_decisions.json"
)
_REQUIRED_PROOF_CASES = {
    "numbered-heading-no-tex": ("numbered", False, "attached"),
    "bare-heading-no-tex": ("bare", False, "attached"),
    "contradictory-heading-existing-proof": (
        "contradictory",
        False,
        "rejected",
    ),
    "no-tex-unowned-proof": ("no_tex", False, "attached"),
}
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
    if len(raw_cases) != len(_REQUIRED_PROOF_CASES):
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
        if control not in _PROOF_CONTROL_NAMES or historical not in _PROOF_OUTCOMES:
            raise ValueError("reviewed proof decision has an invalid bounded outcome")
        if type(tex_available) is not bool:
            raise ValueError("reviewed proof tex_available must be boolean")
        required = _REQUIRED_PROOF_CASES.get(case_id)
        if required is None or (control, tex_available, historical) != required:
            raise ValueError("reviewed proof decision does not match required coverage")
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
    if seen_ids != set(_REQUIRED_PROOF_CASES) or seen_controls != _PROOF_CONTROL_NAMES:
        raise ValueError("reviewed proof decisions require exact case/control coverage")
    return tuple(cases)


def load_reviewed_proof_policy_decisions() -> dict[str, object]:
    """Load and validate the checked-in, body-free reviewed decisions."""

    reviewed = json.loads(_REVIEWED_PROOF_DECISIONS_PATH.read_text(encoding="utf-8"))
    if not isinstance(reviewed, dict):
        raise ValueError("reviewed proof decision fixture must be an object")
    _reviewed_proof_cases(reviewed)
    return reviewed


def evaluate_current_proof_policy_controls(
    reviewed: Mapping[str, object],
) -> dict[str, str]:
    """Derive bounded control outcomes through the production reconciliation API."""

    outcomes: dict[str, str] = {}
    for index, case in enumerate(_reviewed_proof_cases(reviewed)):
        case_id = str(case["case_id"])
        control = str(case["control"])
        identity = case["statement_identity"]
        if not isinstance(identity, dict):  # Guaranteed by the reader above.
            raise AssertionError("validated statement identity was not retained")
        statement_type = str(identity["type"])
        author_label = identity["label"]
        body = f"Every bounded policy control {index + 1} has a unique stable witness."
        proof = f"The bounded production control proof {index + 1} is complete."
        if control == "numbered":
            heading = f"Proof of {statement_type.title()} {author_label}."
        elif control == "bare":
            heading = "Proof."
        elif control == "contradictory":
            heading = "Proof of Theorem 99."
        else:
            heading = "Detached explanatory text."
        existing_proof = proof if control == "contradictory" else None
        markdown = (
            f"{statement_type.title()} {author_label}. {body}\n\n{heading}\n{proof}"
        )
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
        result = reconcile_statements(
            (statement,),
            markdown_text=markdown,
            tex_result=None,
            llm_spans={0: (start, start + len(body))},
        )
        current_proof = result.statements[0]["proof"]
        if existing_proof is not None:
            outcomes[case_id] = (
                "retained" if current_proof == existing_proof else "rejected"
            )
        else:
            outcomes[case_id] = "attached" if current_proof is not None else "abstained"
    return outcomes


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
    current_outcomes: Mapping[str, str],
    *,
    include_details: bool = True,
) -> dict[str, object]:
    """Compare bounded reviewed legacy decisions with current production output."""

    cases: list[dict[str, object]] = []
    for raw in _reviewed_proof_cases(reviewed):
        case_id = str(raw["case_id"])
        control = raw["control"]
        historical = raw["historical_outcome"]
        current = current_outcomes.get(case_id)
        if current not in _PROOF_OUTCOMES:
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
    if set(current_outcomes) != {str(case["case_id"]) for case in cases}:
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


def _numeric_delta(current: object, baseline: object) -> object:
    if isinstance(current, Mapping) and isinstance(baseline, Mapping):
        return {
            str(key): _numeric_delta(current.get(key, 0), baseline.get(key, 0))
            for key in sorted(set(current) | set(baseline), key=str)
            if key != "tex_to_final_mapping_sha256"
        }
    if isinstance(current, int) and not isinstance(current, bool):
        return current - (baseline if isinstance(baseline, int) else 0)
    return current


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


def evaluate_paper_counterfactual(
    *,
    paper_id: str,
    tex_result: TexExtractionResult,
    llm_rows: Sequence[FlattenedStatement],
    baseline_reconciliation: ReconciliationResult,
    counterfactual_reconciliation: ReconciliationResult,
    baseline_projection: TexReferenceProjectionResult | None = None,
    counterfactual_projection: TexReferenceProjectionResult | None = None,
    include_details: bool = True,
) -> dict[str, object]:
    """Compare the former strict veto and complete qualified production policy."""

    llm_by_id = {f"{row.part_file}#{row.part_statement_index}": row for row in llm_rows}
    baseline_mapping = _mapping_classifications(baseline_reconciliation)
    current_mapping = _mapping_classifications(counterfactual_reconciliation)
    baseline_repairs = Counter(
        row.action for row in baseline_reconciliation.body_repair_decisions
    )
    current_repairs = Counter(
        row.action for row in counterfactual_reconciliation.body_repair_decisions
    )
    baseline_linked_pairs = {
        (decision.tex_id, decision.llm_stable_id)
        for decision in baseline_reconciliation.link_decisions
        if decision.outcome == "linked" and decision.llm_stable_id is not None
    }
    current_linked_pairs = {
        (decision.tex_id, decision.llm_stable_id)
        for decision in counterfactual_reconciliation.link_decisions
        if decision.outcome == "linked" and decision.llm_stable_id is not None
    }
    baseline_conflict_pairs = {
        (row.tex_id, row.llm_stable_id)
        for row in baseline_reconciliation.statement_link_identity_conflicts
    }
    counts: Counter[str] = Counter()
    counts["tex_rows"] = len(tex_result.statements)
    counts["strict_veto_rejections"] = len(
        baseline_reconciliation.statement_link_identity_conflicts
    )
    counts["qualified_policy_rejections"] = len(
        counterfactual_reconciliation.statement_link_identity_conflicts
    )
    counts["qualified_links_admitted"] = len(
        current_linked_pairs - baseline_linked_pairs
    )
    counts["baseline_links_lost"] = len(baseline_linked_pairs - current_linked_pairs)
    counts["strict_veto_rejections_recovered"] = len(
        current_linked_pairs & baseline_conflict_pairs
    )
    counts["baseline_definitive_links"] = sum(
        decision.outcome == "linked" and decision.link_method == "definitive_alignment"
        for decision in baseline_reconciliation.link_decisions
    )
    counts["qualified_definitive_links"] = 0
    counts["qualified_policy_rejections_exact"] = 0
    counts["qualified_policy_rejections_fuzzy"] = 0
    examples: list[dict[str, object]] = []
    for tex_index, decision in enumerate(counterfactual_reconciliation.link_decisions):
        if (
            decision.outcome != "linked"
            or decision.link_method != "definitive_alignment"
        ):
            continue
        assert decision.llm_stable_id is not None and decision.scores is not None
        llm = llm_by_id[decision.llm_stable_id]
        tex = tex_result.statements[tex_index]
        counts["qualified_definitive_links"] += 1
        relation = _label_relation(tex.display_number, llm.author_label)
        counts[f"label_relation:{relation}"] += 1
        if relation == "equal" and normalize_type(tex.canonical_type) != normalize_type(
            llm.type
        ):
            counts["retained_equal_label_type_mismatches"] += 1
        if (decision.tex_id, decision.llm_stable_id) not in baseline_linked_pairs:
            counts["qualified_definitive_links_admitted"] += 1
    tex_index_by_id = {
        statement.tex_id: index for index, statement in enumerate(tex_result.statements)
    }
    for conflict in counterfactual_reconciliation.statement_link_identity_conflicts:
        counts[
            "qualified_policy_rejections_exact"
            if conflict.exact_safe
            else "qualified_policy_rejections_fuzzy"
        ] += 1
        if len(examples) < MAX_REJECTION_EXAMPLES:
            tex_index = tex_index_by_id[conflict.tex_id]
            tex = tex_result.statements[tex_index]
            llm = llm_by_id[conflict.llm_stable_id]
            repair = next(
                (
                    row.action
                    for row in counterfactual_reconciliation.body_repair_decisions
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
    mapping_delta = {
        name: current_mapping[name] - baseline_mapping[name]
        for name in sorted(set(baseline_mapping) | set(current_mapping))
    }
    repair_delta = {
        name: current_repairs[name] - baseline_repairs[name]
        for name in sorted(set(baseline_repairs) | set(current_repairs))
    }
    baseline_recoveries = _statement_recoveries(baseline_mapping)
    current_recoveries = _statement_recoveries(current_mapping)
    previous_policy = _policy_counts(
        tex_result=tex_result,
        result=baseline_reconciliation,
        projection=baseline_projection,
    )
    qualified_policy = _policy_counts(
        tex_result=tex_result,
        result=counterfactual_reconciliation,
        projection=counterfactual_projection,
    )
    return {
        "schema_version": COUNTERFACTUAL_SCHEMA_VERSION,
        "paper_id": paper_id,
        "aux_status": tex_result.aux.status,
        "aux_mapping_count": len(tex_result.aux.label_to_display_number),
        "counts": dict(sorted(counts.items())),
        "baseline": {
            "mapping_classifications": dict(sorted(baseline_mapping.items())),
            "body_repair_actions": dict(sorted(baseline_repairs.items())),
            "statement_recoveries": baseline_recoveries,
            "final_statement_count": len(baseline_reconciliation.statements),
        },
        "coverage": {
            "selected_links_with_both_labels": label_available,
            "selected_link_label_coverage": (
                label_available / counts["qualified_definitive_links"]
                if counts["qualified_definitive_links"]
                else None
            ),
            "equal_labels": counts["label_relation:equal"],
            "unequal_labels": counts["label_relation:unequal"],
            "unavailable_labels": counts["label_relation:unavailable"],
            "noncanonical_labels": counts["label_relation:noncanonical"],
        },
        "counterfactual": {
            "mapping_classifications": dict(sorted(current_mapping.items())),
            "body_repair_actions": dict(sorted(current_repairs.items())),
            "statement_recoveries": current_recoveries,
            "final_statement_count": len(counterfactual_reconciliation.statements),
            "rejected_links": counts["qualified_policy_rejections"],
            "admitted_links": counts["qualified_links_admitted"],
            "strict_veto_rejections_recovered": counts[
                "strict_veto_rejections_recovered"
            ],
            "deltas": {
                "mapping_classifications": mapping_delta,
                "body_repair_actions": repair_delta,
                "statement_recoveries": current_recoveries - baseline_recoveries,
                "final_statements": len(counterfactual_reconciliation.statements)
                - len(baseline_reconciliation.statements),
            },
        },
        "authority_policy": {
            "previous_strict_veto": previous_policy,
            "qualified_production": qualified_policy,
            "deltas": _numeric_delta(qualified_policy, previous_policy),
        },
        "policy_examples": (
            _policy_examples(paper_id=paper_id, result=counterfactual_reconciliation)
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
            # The removed strict-veto implementation is intentionally not kept
            # executable.  Corpus evaluation uses the current production replay
            # on both sides; removed proof-heading behavior is compared only
            # through the bounded reviewed decisions below.
            baseline = replay.result
            baseline_projection = project_reconciled_tex_statement_reference_edges(
                baseline.statements,
                tex_result=replay.tex_result,
                reconciliation=baseline,
            )
            counterfactual_projection = (
                project_reconciled_tex_statement_reference_edges(
                    replay.result.statements,
                    tex_result=replay.tex_result,
                    reconciliation=replay.result,
                )
            )
        return {
            "status": "evaluated",
            "paper": evaluate_paper_counterfactual(
                paper_id=job.paper_id,
                tex_result=replay.tex_result,
                llm_rows=replay.llm_rows,
                baseline_reconciliation=baseline,
                counterfactual_reconciliation=replay.result,
                baseline_projection=baseline_projection,
                counterfactual_projection=counterfactual_projection,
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
            raise ValueError(f"counterfactual paper field {key!r} must be an object")
        for name, value in values.items():
            if isinstance(value, int) and not isinstance(value, bool):
                total[str(name)] += value
    return total


def _sum_required_count(papers: Sequence[Mapping[str, object]], key: str) -> int:
    total = 0
    for paper in papers:
        values = paper.get("counts")
        if not isinstance(values, Mapping):
            raise ValueError("counterfactual paper counts must be an object")
        value = values.get(key)
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(
                f"current v2 counterfactual count {key!r} must be an integer"
            )
        total += value
    return total


def _require_current_v2_paper(paper: Mapping[str, object]) -> None:
    if paper.get("schema_version") != COUNTERFACTUAL_SCHEMA_VERSION:
        raise ValueError(
            "counterfactual paper schema_version must identify the current v2 shape"
        )
    policy = paper.get("authority_policy")
    if not isinstance(policy, Mapping):
        raise ValueError("current v2 authority_policy must be an object")
    for section in ("previous_strict_veto", "qualified_production", "deltas"):
        if not isinstance(policy.get(section), Mapping):
            raise ValueError(f"current v2 authority_policy.{section} must be an object")


def _sum_section_counts(
    papers: Sequence[Mapping[str, object]], section: str, key: str
) -> Counter[str]:
    total: Counter[str] = Counter()
    for paper in papers:
        section_value = paper.get(section)
        if not isinstance(section_value, Mapping):
            raise ValueError(
                f"counterfactual paper field {section!r} must be an object"
            )
        values = section_value.get(key)
        if not isinstance(values, Mapping):
            raise ValueError(
                f"counterfactual paper field {section}.{key} must be an object"
            )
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


def _aggregate_policy_side(
    papers: Sequence[Mapping[str, object]], side: str
) -> dict[str, object]:
    aggregated: dict[str, object] = {}
    for paper in papers:
        policy = paper.get("authority_policy")
        if not isinstance(policy, Mapping) or not isinstance(policy.get(side), Mapping):
            raise ValueError(f"current v2 authority_policy.{side} must be an object")
        _add_numeric_tree(aggregated, policy[side])  # type: ignore[arg-type]
    return aggregated


def _has_nonzero_numeric(value: object) -> bool:
    if isinstance(value, Mapping):
        return any(_has_nonzero_numeric(child) for child in value.values())
    return isinstance(value, int) and not isinstance(value, bool) and value != 0


def _paper_policy_changed(paper: Mapping[str, object]) -> bool:
    if _paper_mapping_changed(paper):
        return True
    policy = paper.get("authority_policy")
    if isinstance(policy, Mapping) and _has_nonzero_numeric(policy.get("deltas")):
        return True
    counterfactual = paper.get("counterfactual")
    if isinstance(counterfactual, Mapping) and _has_nonzero_numeric(
        counterfactual.get("deltas")
    ):
        return True
    baseline = paper.get("baseline")
    return (
        isinstance(baseline, Mapping)
        and isinstance(counterfactual, Mapping)
        and any(
            baseline.get(name) != counterfactual.get(name)
            for name in (
                "mapping_classifications",
                "body_repair_actions",
                "statement_recoveries",
                "final_statement_count",
            )
        )
    )


def _paper_mapping_changed(paper: Mapping[str, object]) -> bool:
    counterfactual = paper.get("counterfactual")
    if isinstance(counterfactual, Mapping) and any(
        isinstance(counterfactual.get(name), int)
        and not isinstance(counterfactual.get(name), bool)
        and counterfactual.get(name) != 0
        for name in ("admitted_links", "strict_veto_rejections_recovered")
    ):
        return True
    policy = paper.get("authority_policy")
    if isinstance(policy, Mapping):
        previous = policy.get("previous_strict_veto")
        qualified = policy.get("qualified_production")
        if isinstance(previous, Mapping) and isinstance(qualified, Mapping):
            previous_union = previous.get("final_union")
            qualified_union = qualified.get("final_union")
            if isinstance(previous_union, Mapping) and isinstance(
                qualified_union, Mapping
            ):
                return previous_union.get(
                    "tex_to_final_mapping_sha256"
                ) != qualified_union.get("tex_to_final_mapping_sha256")
    if not isinstance(counterfactual, Mapping):
        return False
    deltas = counterfactual.get("deltas")
    if isinstance(deltas, Mapping) and _has_nonzero_numeric(
        deltas.get("mapping_classifications")
    ):
        return True
    baseline = paper.get("baseline")
    return isinstance(baseline, Mapping) and baseline.get(
        "mapping_classifications"
    ) != counterfactual.get("mapping_classifications")


def _paper_final_count_changed(paper: Mapping[str, object]) -> bool:
    baseline = paper.get("baseline")
    counterfactual = paper.get("counterfactual")
    return (
        isinstance(baseline, Mapping)
        and isinstance(counterfactual, Mapping)
        and baseline.get("final_statement_count")
        != counterfactual.get("final_statement_count")
    )


def _paper_has_duplicate_final_mapping(paper: Mapping[str, object]) -> bool:
    policy = paper.get("authority_policy")
    if not isinstance(policy, Mapping):
        return False
    qualified = policy.get("qualified_production")
    if not isinstance(qualified, Mapping):
        return False
    final_union = qualified.get("final_union")
    return isinstance(final_union, Mapping) and bool(
        final_union.get("duplicate_final_mapping_count")
    )


def aggregate_counterfactual(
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
            raise ValueError("evaluated counterfactual result requires a paper object")
        _require_current_v2_paper(paper)
        papers.append(paper)
    skipped = [dict(result) for result in results if result.get("status") == "skipped"]
    counts = _sum_nested_counts(papers, "counts")
    baseline_mapping = _sum_section_counts(
        papers, "baseline", "mapping_classifications"
    )
    current_mapping = _sum_section_counts(
        papers, "counterfactual", "mapping_classifications"
    )
    baseline_repairs = _sum_section_counts(papers, "baseline", "body_repair_actions")
    current_repairs = _sum_section_counts(
        papers, "counterfactual", "body_repair_actions"
    )
    baseline_links = _sum_required_count(papers, "baseline_definitive_links")
    qualified_links = _sum_required_count(papers, "qualified_definitive_links")
    label_available = counts["label_relation:equal"] + counts["label_relation:unequal"]
    rejected = _sum_required_count(papers, "qualified_policy_rejections")
    rejected_exact = _sum_required_count(papers, "qualified_policy_rejections_exact")
    rejected_fuzzy = _sum_required_count(papers, "qualified_policy_rejections_fuzzy")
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
    baseline_recoveries = _statement_recoveries(baseline_mapping)
    current_recoveries = _statement_recoveries(current_mapping)
    baseline_mapped = sum(baseline_mapping.values())
    current_mapped = sum(current_mapping.values())
    mapping_delta = {
        name: current_mapping[name] - baseline_mapping[name]
        for name in sorted(set(baseline_mapping) | set(current_mapping))
    }
    repair_delta = {
        name: current_repairs[name] - baseline_repairs[name]
        for name in sorted(set(baseline_repairs) | set(current_repairs))
    }
    baseline_final_count = sum(
        int(paper["baseline"]["final_statement_count"])  # type: ignore[index]
        for paper in papers
    )
    current_final_count = sum(
        int(paper["counterfactual"]["final_statement_count"])  # type: ignore[index]
        for paper in papers
    )
    previous_policy = _aggregate_policy_side(papers, "previous_strict_veto")
    qualified_policy = _aggregate_policy_side(papers, "qualified_production")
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
    papers_with_policy_change = sum(_paper_policy_changed(paper) for paper in papers)
    papers_with_reassignment = sum(_paper_mapping_changed(paper) for paper in papers)
    papers_with_final_count_change = sum(
        _paper_final_count_changed(paper) for paper in papers
    )
    papers_with_duplicate_mapping = sum(
        _paper_has_duplicate_final_mapping(paper) for paper in papers
    )
    proof_policy_comparison = reviewed_proof_policy_comparison(
        include_details=include_details
    )
    return {
        "schema_version": COUNTERFACTUAL_SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "policy": {
            "baseline": "current production replay",
            "counterfactual": "current production replay",
            "comparison_scope": (
                "current TeX/AUX authority plus bounded reviewed proof-policy controls"
            ),
            "historical_proof_heading_implementation_replayed": False,
            "reviewed_historical_proof_decisions_compared": True,
            "production_changed": papers_with_policy_change > 0,
            "reassignment_performed": papers_with_reassignment > 0,
            "statement_recovery_replayed": bool(papers),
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
            "papers_with_policy_change": papers_with_policy_change,
            "papers_with_reassignment": papers_with_reassignment,
            "papers_with_final_count_change": papers_with_final_count_change,
            "papers_with_duplicate_final_mapping": papers_with_duplicate_mapping,
            "coverage_limitations": {
                "papers_skipped": len(skipped),
                "aux_failures": aux_failure_papers,
                "statements_without_labels": int(
                    qualified_policy.get("coverage", {}).get(  # type: ignore[union-attr]
                        "statements_without_labels", 0
                    )
                ),
                "mappings_without_fresh_provenance": int(
                    qualified_policy.get("coverage", {}).get(  # type: ignore[union-attr]
                        "mappings_without_fresh_provenance", 0
                    )
                ),
                "proofs_without_safe_display_projection": int(
                    qualified_policy.get("coverage", {}).get(  # type: ignore[union-attr]
                        "proofs_without_safe_display_projection", 0
                    )
                ),
                "historical_proof_heading_implementation_unavailable": True,
            },
        },
        "reviewed_proof_policy": proof_policy_comparison,
        "coverage": {
            "baseline_definitive_links": baseline_links,
            "qualified_definitive_links": qualified_links,
            "selected_links_with_both_labels": label_available,
            "selected_link_label_coverage": (
                label_available / qualified_links if qualified_links else None
            ),
            "equal_labels": counts["label_relation:equal"],
            "unequal_labels": counts["label_relation:unequal"],
            "unavailable_labels": counts["label_relation:unavailable"],
            "noncanonical_labels": counts["label_relation:noncanonical"],
            "retained_equal_label_type_mismatches": counts[
                "retained_equal_label_type_mismatches"
            ],
        },
        "baseline": {
            "mapping_classifications": dict(sorted(baseline_mapping.items())),
            "body_repair_actions": dict(sorted(baseline_repairs.items())),
            "statement_recoveries": baseline_recoveries,
            "mapped_tex_statements": baseline_mapped,
            "unmapped_tex_statements": counts["tex_rows"] - baseline_mapped,
            "final_statement_count": baseline_final_count,
        },
        "counterfactual": {
            "mapping_classifications": dict(sorted(current_mapping.items())),
            "body_repair_actions": dict(sorted(current_repairs.items())),
            "statement_recoveries": current_recoveries,
            "mapped_tex_statements": current_mapped,
            "unmapped_tex_statements": counts["tex_rows"] - current_mapped,
            "final_statement_count": current_final_count,
            "rejected_links": rejected,
            "rejected_exact_links": rejected_exact,
            "rejected_fuzzy_links": rejected_fuzzy,
            "admitted_links": counts["qualified_links_admitted"],
            "strict_veto_rejections_recovered": counts[
                "strict_veto_rejections_recovered"
            ],
            "deltas": {
                "mapping_classifications": mapping_delta,
                "body_repair_actions": repair_delta,
                "statement_recoveries": current_recoveries - baseline_recoveries,
                "mapped_tex_statements": current_mapped - baseline_mapped,
                "unmapped_tex_statements": baseline_mapped - current_mapped,
                "final_statements": current_final_count - baseline_final_count,
            },
        },
        "authority_policy": {
            "previous_strict_veto": previous_policy,
            "qualified_production": qualified_policy,
            "deltas": _numeric_delta(qualified_policy, previous_policy),
        },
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
        raise ValueError("counterfactual workers must be positive")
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
            raise ValueError("counterfactual limit must be positive")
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
    return aggregate_counterfactual(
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
                "counterfactual": report["counterfactual"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
