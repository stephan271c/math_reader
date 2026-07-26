"""Deterministic manifests for caller-generated research reports.

The manifest records provenance and compact metrics; it does not own or copy
row-level outputs. Full reports belong in the gitignored ``reports/`` tree or CI
artifacts, while manifests and small goldens may be committed.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Literal


REPORT_MANIFEST_SCHEMA_VERSION = "research-report-manifest-v1"
CoverageKind = Literal[
    "synthetic",
    "caller_supplied_unlabeled",
    "caller_supplied_labeled_incomplete",
    "caller_supplied_labeled",
]
_COVERAGE_KINDS = frozenset(
    {
        "synthetic",
        "caller_supplied_unlabeled",
        "caller_supplied_labeled_incomplete",
        "caller_supplied_labeled",
    }
)
_TEXTUAL_SUMMARY_FIELDS = frozenset(
    {
        "recall",
        "candidate_recall_at_k",
        "confirmed_precision",
        "harmful_wrong_identity_rate",
        "retained_index_growth",
        "context_growth",
        "label_coverage",
    }
)


def _sha256_files(paths: Sequence[Path]) -> tuple[str | None, list[dict[str, str]]]:
    if not paths:
        return None, []
    records = [
        {"path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        for path in sorted(paths, key=lambda item: item.name)
    ]
    if len({record["path"] for record in records}) != len(records):
        raise ValueError("manifest inputs require unique stable file names")
    semantic_bytes = json.dumps(records, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(semantic_bytes).hexdigest(), records


@dataclass(frozen=True, slots=True)
class ResearchReportManifest:
    """Required provenance and claims for one reproducible report family."""

    report_family: str
    generator_id: str
    generator_version: str
    command: str
    corpus_id: str
    input_files: tuple[Path, ...]
    label_source: str
    label_files: tuple[Path, ...]
    policy_configuration: Mapping[str, object]
    random_seed: int | None
    shard: str | None
    ordering: str
    coverage_kind: CoverageKind
    summary_metrics: Mapping[str, object]
    coverage_gaps: tuple[str, ...]
    promotion_criteria: Mapping[str, object]
    textual_policy: bool = False

    def __post_init__(self) -> None:
        for field_name in (
            "report_family",
            "generator_id",
            "generator_version",
            "command",
            "corpus_id",
            "label_source",
            "ordering",
        ):
            if not getattr(self, field_name).strip():
                raise ValueError(f"manifest {field_name} must be non-empty")
        if self.random_seed is not None and (
            isinstance(self.random_seed, bool) or self.random_seed < 0
        ):
            raise ValueError("manifest random_seed must be non-negative or unknown")
        if self.shard is not None and not self.shard.strip():
            raise ValueError("manifest shard must be non-empty or unknown")
        if len(set(self.coverage_gaps)) != len(self.coverage_gaps) or any(
            not gap for gap in self.coverage_gaps
        ):
            raise ValueError("manifest coverage gaps must be non-empty and unique")
        labeled = self.coverage_kind in {
            "caller_supplied_labeled_incomplete",
            "caller_supplied_labeled",
        }
        if labeled != bool(self.label_files):
            raise ValueError(
                "labeled coverage requires label files; unlabeled coverage forbids them"
            )
        if self.coverage_kind not in _COVERAGE_KINDS:
            raise ValueError(
                f"manifest has unknown coverage kind {self.coverage_kind!r}"
            )
        if self.textual_policy:
            missing = _TEXTUAL_SUMMARY_FIELDS - set(self.summary_metrics)
            if missing:
                raise ValueError(f"textual policy summary is missing {sorted(missing)}")
            if self.promotion_criteria.get("recall_non_regression") is not True:
                raise ValueError(
                    "textual promotion criteria must require recall non-regression"
                )
        if not self.input_files:
            raise ValueError("manifest requires at least one hashed corpus input")
        for field_name in (
            "policy_configuration",
            "summary_metrics",
            "promotion_criteria",
        ):
            if not getattr(self, field_name):
                raise ValueError(f"manifest {field_name} must be non-empty")
        if self.coverage_kind != "caller_supplied_labeled" and not self.coverage_gaps:
            raise ValueError("non-complete coverage requires an explicit coverage gap")

    def to_payload(self) -> dict[str, Any]:
        input_sha256, input_records = _sha256_files(self.input_files)
        label_sha256, label_records = _sha256_files(self.label_files)
        payload: dict[str, Any] = {
            "schema_version": REPORT_MANIFEST_SCHEMA_VERSION,
            "report_family": self.report_family,
            "generator": {
                "id": self.generator_id,
                "version": self.generator_version,
                "command": self.command,
            },
            "corpus": {
                "id": self.corpus_id,
                "sha256": input_sha256,
                "inputs": input_records,
            },
            "labels": {
                "source": self.label_source,
                "sha256": label_sha256,
                "inputs": label_records,
            },
            "policy_configuration": dict(self.policy_configuration),
            "reproducibility": {
                "random_seed": self.random_seed,
                "shard": self.shard,
                "ordering": self.ordering,
                "timestamp_omitted_for_stability": True,
            },
            "coverage": {
                "kind": self.coverage_kind,
                "known_gaps": list(self.coverage_gaps),
            },
            "summary_metrics": dict(self.summary_metrics),
            "promotion_criteria": dict(self.promotion_criteria),
        }
        semantic_bytes = json.dumps(
            payload, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        payload["semantic_sha256"] = hashlib.sha256(semantic_bytes).hexdigest()
        return payload

    def to_json(self) -> str:
        return json.dumps(
            self.to_payload(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )


def write_report_manifest(manifest: ResearchReportManifest, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(manifest.to_json() + "\n", encoding="utf-8")


def _json_object(path: Path) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-family", required=True)
    parser.add_argument("--generator-id", required=True)
    parser.add_argument("--generator-version", required=True)
    parser.add_argument("--command", required=True)
    parser.add_argument("--corpus-id", required=True)
    parser.add_argument("--input", type=Path, action="append", default=[])
    parser.add_argument("--label-source", required=True)
    parser.add_argument("--label", type=Path, action="append", default=[])
    parser.add_argument("--policy-configuration", type=Path, required=True)
    parser.add_argument("--summary-metrics", type=Path, required=True)
    parser.add_argument("--promotion-criteria", type=Path, required=True)
    parser.add_argument(
        "--coverage-kind", choices=sorted(_COVERAGE_KINDS), required=True
    )
    parser.add_argument("--coverage-gap", action="append", default=[])
    parser.add_argument("--random-seed", type=int)
    parser.add_argument("--shard")
    parser.add_argument("--ordering", required=True)
    parser.add_argument("--textual-policy", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = ResearchReportManifest(
        report_family=args.report_family,
        generator_id=args.generator_id,
        generator_version=args.generator_version,
        command=args.command,
        corpus_id=args.corpus_id,
        input_files=tuple(args.input),
        label_source=args.label_source,
        label_files=tuple(args.label),
        policy_configuration=_json_object(args.policy_configuration),
        random_seed=args.random_seed,
        shard=args.shard,
        ordering=args.ordering,
        coverage_kind=args.coverage_kind,
        summary_metrics=_json_object(args.summary_metrics),
        coverage_gaps=tuple(args.coverage_gap),
        promotion_criteria=_json_object(args.promotion_criteria),
        textual_policy=args.textual_policy,
    )
    write_report_manifest(manifest, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "REPORT_MANIFEST_SCHEMA_VERSION",
    "ResearchReportManifest",
    "write_report_manifest",
]
