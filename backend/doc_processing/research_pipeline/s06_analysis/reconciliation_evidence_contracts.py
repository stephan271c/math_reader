"""Typed contracts for reconciliation review manifests and bound human labels."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

from core.digests import canonical_json_sha256
from doc_processing.evidence_identity import (
    build_decision_identity,
    build_manifest_identity,
    build_review_row_identity,
    build_source_identity,
)


EVALUATION_SCHEMA_VERSION = 2
LABEL_SCHEMA_VERSION = 1

EvidenceState = Literal["actual", "unknown", "not_evaluated"]
ReviewKind = Literal["statement", "proof", "reference"]

REQUIRED_REVIEW_FIELDS: Mapping[ReviewKind, tuple[str, ...]] = {
    "statement": (
        "correct",
        "template_contamination",
        "truncated_or_wrong_span",
    ),
    "proof": (
        "correct",
        "ownership_correct",
        "location_correct",
        "contains_statement_text",
    ),
    "reference": (
        "correct",
        "source_identity_correct",
        "target_identity_correct",
        "correlation_correct",
    ),
}


@dataclass(frozen=True, slots=True)
class SourceGraphEvidence:
    state: EvidenceState
    result_status: str | None
    selected_root: str | None
    reachable_files: tuple[str, ...] | None
    alternative_roots: tuple[str, ...] | None
    source_tree_hash: str | None
    reason: str | None = None

    def __post_init__(self) -> None:
        if self.state not in {"actual", "unknown", "not_evaluated"}:
            raise ValueError("source evidence has an unknown state")
        if any(
            value is not None and not isinstance(value, str)
            for value in (
                self.result_status,
                self.selected_root,
                self.source_tree_hash,
                self.reason,
            )
        ):
            raise ValueError("source evidence scalar fields must be strings or null")
        if self.result_status not in {
            None,
            "available",
            "partial",
            "unavailable",
            "invalid",
        }:
            raise ValueError("source evidence has an unknown result status")
        if self.reachable_files is not None and len(set(self.reachable_files)) != len(
            self.reachable_files
        ):
            raise ValueError("source evidence reachable files must be unique")
        if self.alternative_roots is not None and len(
            set(self.alternative_roots)
        ) != len(self.alternative_roots):
            raise ValueError("source evidence alternative roots must be unique")
        if self.state == "actual":
            if self.result_status is None:
                raise ValueError("actual source evidence requires a result status")
            if self.reason is not None:
                raise ValueError(
                    "actual source evidence cannot include an unknown reason"
                )
            if self.result_status in {"available", "partial"}:
                if not self.selected_root:
                    raise ValueError(
                        "available actual source evidence requires a selected root"
                    )
                if (
                    not self.reachable_files
                    or self.selected_root not in self.reachable_files
                ):
                    raise ValueError(
                        "available actual source evidence requires its reachable root"
                    )
                if not self.source_tree_hash:
                    raise ValueError(
                        "available actual source evidence requires a source tree hash"
                    )
            return
        if any(
            value is not None
            for value in (
                self.result_status,
                self.selected_root,
                self.reachable_files,
                self.alternative_roots,
                self.source_tree_hash,
            )
        ):
            raise ValueError(
                "unknown source evidence must not contain clean graph facts"
            )
        if not self.reason:
            raise ValueError("unknown source evidence requires a reason")

    def to_payload(self) -> dict[str, object]:
        return {
            "state": self.state,
            "result_status": self.result_status,
            "selected_root": self.selected_root,
            "reachable_files": (
                list(self.reachable_files) if self.reachable_files is not None else None
            ),
            "alternative_roots": (
                list(self.alternative_roots)
                if self.alternative_roots is not None
                else None
            ),
            "source_tree_hash": self.source_tree_hash,
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class InputArtifact:
    paper_id: str
    role: str
    logical_path: str | None
    sha256: str | None
    state: Literal["available", "missing", "not_evaluated"]

    def __post_init__(self) -> None:
        if not self.paper_id or not self.role:
            raise ValueError("input artifact identity must not be empty")
        if self.state not in {"available", "missing", "not_evaluated"}:
            raise ValueError("input artifact has an unknown state")
        if self.state == "available":
            if not self.logical_path or self.sha256 is None:
                raise ValueError("available input artifact requires path and digest")
            if len(self.sha256) != 64 or any(
                character not in "0123456789abcdef" for character in self.sha256
            ):
                raise ValueError("input artifact digest must be lowercase SHA-256")
        elif self.logical_path is not None or self.sha256 is not None:
            raise ValueError("unavailable input artifact cannot claim path or digest")

    def to_payload(self) -> dict[str, object]:
        return {
            "paper_id": self.paper_id,
            "role": self.role,
            "logical_path": self.logical_path,
            "sha256": self.sha256,
            "state": self.state,
        }


@dataclass(frozen=True, slots=True)
class ReviewEvidenceRow:
    row_id: str
    kind: ReviewKind
    paper_id: str
    source_identity: str
    decision_identity: str
    categories: tuple[str, ...]
    required_review_fields: tuple[str, ...]
    decision: Mapping[str, object]
    context: Mapping[str, object]

    def __post_init__(self) -> None:
        if not all(
            value
            for value in (
                self.row_id,
                self.paper_id,
                self.source_identity,
                self.decision_identity,
            )
        ):
            raise ValueError("review evidence row identity must not be empty")
        if self.required_review_fields != REQUIRED_REVIEW_FIELDS[self.kind]:
            raise ValueError("review row fields do not match its kind")
        if tuple(sorted(set(self.categories))) != self.categories:
            raise ValueError("review row categories must be sorted and unique")

    def to_payload(self) -> dict[str, object]:
        return {
            "row_id": self.row_id,
            "kind": self.kind,
            "paper_id": self.paper_id,
            "source_identity": self.source_identity,
            "decision_identity": self.decision_identity,
            "categories": list(self.categories),
            "required_review_fields": list(self.required_review_fields),
            "decision": dict(self.decision),
            "context": dict(self.context),
        }


@dataclass(frozen=True, slots=True)
class BoundReviewLabels:
    manifest_hash: str
    reviews_by_row_id: Mapping[str, Mapping[str, bool]]


def finalize_manifest(unsigned_manifest: Mapping[str, object]) -> dict[str, object]:
    if unsigned_manifest.get("schema_version") != EVALUATION_SCHEMA_VERSION:
        raise ValueError("evaluation manifest has an unsupported schema version")
    payload = dict(unsigned_manifest)
    payload["manifest_hash"] = build_manifest_identity(unsigned_manifest)
    return payload


def validate_manifest(manifest: Mapping[str, Any]) -> tuple[Mapping[str, Any], ...]:
    if manifest.get("schema_version") != EVALUATION_SCHEMA_VERSION:
        raise ValueError("evaluation manifest schema version mismatch")
    manifest_hash = manifest.get("manifest_hash")
    if not isinstance(manifest_hash, str) or not manifest_hash:
        raise ValueError("evaluation manifest requires manifest_hash")
    if manifest.get("automatic_recovery_enabled") is not False:
        raise ValueError("evaluation manifest must keep automatic recovery disabled")
    unsigned = {key: value for key, value in manifest.items() if key != "manifest_hash"}
    if build_manifest_identity(unsigned) != manifest_hash:
        raise ValueError("evaluation manifest hash mismatch")
    papers = manifest.get("papers")
    if not isinstance(papers, list):
        raise ValueError("evaluation manifest requires papers")
    paper_ids: set[str] = set()
    plan_identity_by_paper: dict[str, str] = {}
    source_graph_by_paper: dict[str, Mapping[str, Any]] = {}
    source_mode_by_paper: dict[str, str] = {}
    for position, paper in enumerate(papers):
        if not isinstance(paper, Mapping):
            raise ValueError(f"manifest paper {position} must be an object")
        paper_id = paper.get("paper_id")
        if not isinstance(paper_id, str) or not paper_id:
            raise ValueError(f"manifest paper {position} requires paper_id")
        if paper_id in paper_ids:
            raise ValueError(f"duplicate manifest paper ID {paper_id}")
        plan_identity = paper.get("plan_identity")
        if not isinstance(plan_identity, str) or not plan_identity:
            raise ValueError(f"manifest paper {paper_id} requires plan_identity")
        source_mode = paper.get("source_mode")
        if source_mode not in {"legacy", "canonical_archive"}:
            raise ValueError(f"manifest paper {paper_id} has invalid source mode")
        source = paper.get("source_graph_evidence")
        if not isinstance(source, Mapping) or set(source) != {
            "state",
            "result_status",
            "selected_root",
            "reachable_files",
            "alternative_roots",
            "source_tree_hash",
            "reason",
        }:
            raise ValueError(f"manifest paper {paper_id} has invalid source evidence")
        reachable = source.get("reachable_files")
        alternatives = source.get("alternative_roots")
        if reachable is not None and (
            not isinstance(reachable, list)
            or not all(isinstance(item, str) and item for item in reachable)
        ):
            raise ValueError(f"manifest paper {paper_id} has invalid reachable files")
        if alternatives is not None and (
            not isinstance(alternatives, list)
            or not all(isinstance(item, str) and item for item in alternatives)
        ):
            raise ValueError(f"manifest paper {paper_id} has invalid alternative roots")
        SourceGraphEvidence(
            state=cast(EvidenceState, source.get("state")),
            result_status=cast(str | None, source.get("result_status")),
            selected_root=cast(str | None, source.get("selected_root")),
            reachable_files=(
                tuple(cast(list[str], reachable)) if reachable is not None else None
            ),
            alternative_roots=(
                tuple(cast(list[str], alternatives))
                if alternatives is not None
                else None
            ),
            source_tree_hash=cast(str | None, source.get("source_tree_hash")),
            reason=cast(str | None, source.get("reason")),
        )
        expected_graph_state = "unknown" if source_mode == "legacy" else "actual"
        if source.get("state") != expected_graph_state:
            raise ValueError(f"manifest paper {paper_id} source mode/evidence mismatch")
        proof_evidence = paper.get("proof_decision_evidence")
        expected_proof_evidence = (
            {
                "state": "not_evaluated",
                "reason": (
                    "legacy artifacts do not preserve canonical proof spans or ownership"
                ),
            }
            if source_mode == "legacy"
            else {"state": "actual", "reason": None}
        )
        if proof_evidence != expected_proof_evidence:
            raise ValueError(f"manifest paper {paper_id} has invalid proof evidence")
        paper_ids.add(paper_id)
        plan_identity_by_paper[paper_id] = plan_identity
        source_graph_by_paper[paper_id] = source
        source_mode_by_paper[paper_id] = cast(str, source_mode)
    if [paper["paper_id"] for paper in papers] != sorted(paper_ids):
        raise ValueError("evaluation manifest papers must be sorted by paper ID")
    artifacts = manifest.get("input_artifacts")
    if not isinstance(artifacts, list):
        raise ValueError("evaluation manifest requires input artifacts")
    artifact_keys: set[tuple[str, str]] = set()
    artifact_digest_by_key: dict[tuple[str, str], str | None] = {}
    validated_artifact_keys: list[tuple[str, str, str]] = []
    for position, artifact in enumerate(artifacts):
        if not isinstance(artifact, Mapping) or set(artifact) != {
            "paper_id",
            "role",
            "logical_path",
            "sha256",
            "state",
        }:
            raise ValueError(f"manifest input artifact {position} is invalid")
        paper_id = artifact.get("paper_id")
        role = artifact.get("role")
        logical_path = artifact.get("logical_path")
        digest = artifact.get("sha256")
        if not isinstance(paper_id, str) or not isinstance(role, str):
            raise ValueError(f"manifest input artifact {position} requires identity")
        if logical_path is not None and not isinstance(logical_path, str):
            raise ValueError(f"manifest input artifact {position} has invalid path")
        if digest is not None and not isinstance(digest, str):
            raise ValueError(f"manifest input artifact {position} has invalid digest")
        InputArtifact(
            paper_id=paper_id,
            role=role,
            logical_path=logical_path,
            sha256=digest,
            state=cast(Any, artifact.get("state")),
        )
        key = (paper_id, role)
        if key in artifact_keys:
            raise ValueError(f"duplicate manifest input artifact {paper_id}/{role}")
        artifact_keys.add(key)
        artifact_digest_by_key[key] = digest
        validated_artifact_keys.append((paper_id, role, logical_path or ""))
    if validated_artifact_keys != sorted(validated_artifact_keys):
        raise ValueError("evaluation manifest input artifacts must be sorted")
    rows = manifest.get("rows")
    if not isinstance(rows, list):
        raise ValueError("evaluation manifest requires rows")
    row_ids: set[str] = set()
    validated: list[Mapping[str, Any]] = []
    for position, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"manifest row {position} must be an object")
        if set(row) != {
            "row_id",
            "kind",
            "paper_id",
            "source_identity",
            "decision_identity",
            "categories",
            "required_review_fields",
            "decision",
            "context",
        }:
            raise ValueError(f"manifest row {position} has unknown or missing fields")
        row_id = row.get("row_id")
        kind = row.get("kind")
        if not isinstance(row_id, str) or not row_id:
            raise ValueError(f"manifest row {position} requires row_id")
        if row_id in row_ids:
            raise ValueError(f"duplicate manifest row ID {row_id}")
        if kind not in REQUIRED_REVIEW_FIELDS:
            raise ValueError(f"manifest row {row_id} has an unknown kind")
        paper_id = row.get("paper_id")
        source_identity = row.get("source_identity")
        decision_identity = row.get("decision_identity")
        if not all(
            isinstance(value, str) and value
            for value in (paper_id, source_identity, decision_identity)
        ):
            raise ValueError(f"manifest row {row_id} has invalid identity fields")
        if paper_id not in paper_ids:
            raise ValueError(f"manifest row {row_id} names an unknown paper")
        categories = row.get("categories")
        if not isinstance(categories, list) or not all(
            isinstance(category, str) and category for category in categories
        ):
            raise ValueError(f"manifest row {row_id} has invalid categories")
        if categories != sorted(set(categories)):
            raise ValueError(
                f"manifest row {row_id} categories must be sorted and unique"
            )
        decision = row.get("decision")
        context = row.get("context")
        if not isinstance(decision, Mapping) or not isinstance(context, Mapping):
            raise ValueError(f"manifest row {row_id} requires decision and context")
        source_evidence = context.get("source_identity_evidence")
        if not isinstance(source_evidence, Mapping):
            raise ValueError(f"manifest row {row_id} requires source identity evidence")
        expected_source_identity = build_source_identity(
            source_kind=cast(str, kind),
            source_payload=cast(Mapping[str, object], source_evidence),
        )
        if source_identity != expected_source_identity:
            raise ValueError(f"manifest row {row_id} source identity mismatch")
        source_evidence_state = source_evidence.get("evidence_state")
        expected_source_evidence_state = (
            "unknown"
            if source_mode_by_paper[cast(str, paper_id)] == "legacy"
            else "actual"
        )
        if source_evidence_state != expected_source_evidence_state:
            raise ValueError(f"manifest row {row_id} source mode/evidence mismatch")
        if source_evidence_state == "actual":
            if source_evidence.get("source_tree_hash") != source_graph_by_paper[
                cast(str, paper_id)
            ].get("source_tree_hash"):
                raise ValueError(f"manifest row {row_id} source tree linkage mismatch")
        elif source_evidence_state == "unknown":
            if source_evidence.get(
                "legacy_artifact_sha256"
            ) != artifact_digest_by_key.get((cast(str, paper_id), "legacy_tex")):
                raise ValueError(
                    f"manifest row {row_id} legacy artifact linkage mismatch"
                )
        else:
            raise ValueError(f"manifest row {row_id} has invalid source evidence state")
        if kind == "proof" and source_evidence.get("evidence_state") != "actual":
            raise ValueError(
                f"manifest proof row {row_id} lacks actual decision evidence"
            )
        expected_decision_identity = build_decision_identity(
            decision_kind=cast(str, kind),
            plan_identity=plan_identity_by_paper[cast(str, paper_id)],
            decision_payload=cast(Mapping[str, object], decision),
        )
        if decision_identity != expected_decision_identity:
            raise ValueError(f"manifest row {row_id} decision identity mismatch")
        expected_row_id = build_review_row_identity(
            paper_id=cast(str, paper_id),
            decision_kind=cast(str, kind),
            source_identity=expected_source_identity,
            decision_identity=expected_decision_identity,
        )
        if row_id != expected_row_id:
            raise ValueError(f"manifest row {row_id} identity mismatch")
        required = row.get("required_review_fields")
        if required != list(REQUIRED_REVIEW_FIELDS[cast(ReviewKind, kind)]):
            raise ValueError(f"manifest row {row_id} has invalid review fields")
        row_ids.add(row_id)
        validated.append(row)
    if [row["row_id"] for row in validated] != sorted(row_ids):
        raise ValueError("evaluation manifest rows must be sorted by row ID")
    by_kind = Counter(cast(str, row["kind"]) for row in validated)
    by_category = Counter(
        category
        for row in validated
        for category in cast(Sequence[str], row["categories"])
    )
    proposal_ids = sorted(
        cast(str, row["row_id"])
        for row in validated
        if row.get("kind") == "statement"
        and isinstance(row.get("decision"), Mapping)
        and row["decision"].get("classification") == "recovered"
        and row["decision"].get("proposed_final_index") is not None
    )
    expected_populations = {
        "row_count": len(validated),
        "by_kind": dict(sorted(by_kind.items())),
        "by_category": dict(sorted(by_category.items())),
        "proposed_recovery_count": len(proposal_ids),
        "proposed_recovery_row_ids_hash": canonical_json_sha256(proposal_ids),
    }
    if manifest.get("populations") != expected_populations:
        raise ValueError("evaluation manifest review populations mismatch")
    return tuple(validated)


def validate_bound_labels(
    manifest: Mapping[str, Any],
    label_payload: Mapping[str, Any],
) -> BoundReviewLabels:
    manifest_rows = validate_manifest(manifest)
    manifest_hash = cast(str, manifest["manifest_hash"])
    if set(label_payload) != {
        "schema_version",
        "evaluator_schema_version",
        "evaluator_policy_version",
        "manifest_hash",
        "rows",
    }:
        raise ValueError("review labels have unknown or missing top-level fields")
    if label_payload.get("schema_version") != LABEL_SCHEMA_VERSION:
        raise ValueError("review label schema version mismatch")
    if label_payload.get("manifest_hash") != manifest_hash:
        raise ValueError("review labels name a different manifest hash")
    if label_payload.get("evaluator_schema_version") != manifest.get("schema_version"):
        raise ValueError("review labels evaluator schema version mismatch")
    if label_payload.get("evaluator_policy_version") != manifest.get("policy_version"):
        raise ValueError("review labels evaluator policy version mismatch")
    rows = label_payload.get("rows")
    if not isinstance(rows, list):
        raise ValueError("review labels require rows")

    expected = {cast(str, row["row_id"]): row for row in manifest_rows}
    reviews: dict[str, Mapping[str, bool]] = {}
    for position, raw_row in enumerate(rows):
        if not isinstance(raw_row, Mapping):
            raise ValueError(f"review label row {position} must be an object")
        if set(raw_row) != {"row_id", "kind", "review"}:
            raise ValueError(
                f"review label row {position} has unknown or missing fields"
            )
        row_id = raw_row.get("row_id")
        if not isinstance(row_id, str) or not row_id:
            raise ValueError(f"review label row {position} requires row_id")
        if row_id in reviews:
            raise ValueError(f"duplicate review label row ID {row_id}")
        manifest_row = expected.get(row_id)
        if manifest_row is None:
            raise ValueError(f"unknown review label row ID {row_id}")
        if raw_row.get("kind") != manifest_row.get("kind"):
            raise ValueError(f"review label kind mismatch for {row_id}")
        review = raw_row.get("review")
        if not isinstance(review, Mapping):
            raise ValueError(f"review label row {row_id} requires a review object")
        required = tuple(cast(Sequence[str], manifest_row["required_review_fields"]))
        if set(review) != set(required):
            raise ValueError(f"review label row {row_id} has incomplete review fields")
        for field_name in required:
            if type(review[field_name]) is not bool:
                raise ValueError(
                    f"review label row {row_id} field {field_name} must be boolean"
                )
        reviews[row_id] = cast(Mapping[str, bool], dict(review))

    missing = sorted(set(expected) - set(reviews))
    if missing:
        raise ValueError(f"review labels are missing {len(missing)} manifest row IDs")
    return BoundReviewLabels(manifest_hash, reviews)


__all__ = [
    "BoundReviewLabels",
    "EVALUATION_SCHEMA_VERSION",
    "EvidenceState",
    "InputArtifact",
    "LABEL_SCHEMA_VERSION",
    "REQUIRED_REVIEW_FIELDS",
    "ReviewEvidenceRow",
    "ReviewKind",
    "SourceGraphEvidence",
    "finalize_manifest",
    "validate_bound_labels",
    "validate_manifest",
]
