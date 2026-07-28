"""Run the direct selected-identity statement-repair shadow experiment."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
import csv
from dataclasses import dataclass
from functools import partial
import hashlib
import json
import math
import multiprocessing
from pathlib import Path
import shlex
import signal
import sys
from typing import Any, Iterator, Literal, Mapping, Sequence

from doc_processing.extraction.parts import FlattenedStatement
from doc_processing.matching.content import PreparedStatementContent
from doc_processing.reconciliation import (
    RECONCILIATION_POLICY_VERSION,
    ReconciliationPolicy,
    reconcile_statements,
)
from doc_processing.reconciliation.contracts import ReconciliationResult
from doc_processing.reconciliation.location import (
    OcrLocationDecision,
    OcrLocationIndex,
    ScoredOcrLocation,
    build_ocr_location_index,
    locate_ocr_content,
)
from doc_processing.reconciliation.statement_body_repair import (
    StatementBodyRepairLlmRow,
    related_content_contains_omission,
)
from doc_processing.references.tex_overlay import (
    project_reconciled_tex_statement_reference_edges,
)
from doc_processing.research_pipeline.s06_analysis.evaluate_reconciliation_corpus import (
    _legacy_tex_result,
    _llm_spans,
    _llm_statements,
    _load_object,
)
from doc_processing.research_pipeline.s06_analysis.statement_repair_evaluation import (
    ArtifactDigest,
    NeighborAnchor,
    OcrCandidateEvidence,
    ProductionRepairEvidence,
    RepairEvaluationManifest,
    RepairReviewLabel,
    ResearchDecision,
    SelectedStatementRepairCase,
    build_repair_case_id,
    canonical_sha256,
    evaluate_selected_statement_case,
    text_sha256,
    write_repair_evaluation,
)
from doc_processing.research_pipeline.s06_analysis.statement_repair_workflow_evaluation import (
    PaperWorkflowObservations,
    ProductionRepairObservation,
    ReferenceProjectionObservation,
    SourceOnlyOutcome,
    SourceOnlyStatementObservation,
    aggregate_workflow_observations,
    assert_production_case_parity,
    build_body_difference_observations,
)
from doc_processing.text_spans import TextSpan, spans_overlap
from doc_processing.tex_source import compile_aux, extract_tex_directory
from doc_processing.tex_source.contracts import TexExtractionResult, TexStatement
from doc_processing.tex_source.display_projection import TEX_DISPLAY_PROJECTOR_VERSION
from doc_processing.tex_source.rendered_text import (
    RenderedTexMatchingProjection,
    build_rendered_tex_matching_projection,
)


INPUT_SCHEMA_VERSION = "selected-statement-repair-input-v1"
RUNNER_VERSION = "selected-statement-repair-runner-v1"
RUNNER_MODULE = (
    "doc_processing.research_pipeline.s06_analysis.run_statement_repair_evaluation"
)


@dataclass(frozen=True, slots=True)
class _SeedRelation:
    paper_id: str
    tex_index: int
    llm_index: int
    cohort: Literal[
        "selected_identity",
        "retained_only_diagnostic",
        "different_identity_negative",
    ]
    selection_sources: tuple[str, ...] = ()
    llm_stable_id_hint: str | None = None


@dataclass(frozen=True, slots=True)
class _PaperReplay:
    tex_result: TexExtractionResult
    llm_rows: tuple[FlattenedStatement, ...]
    llm_spans: Mapping[int, tuple[int, int] | None]
    result: ReconciliationResult
    markdown: str
    proof_spans: tuple[TextSpan, ...]
    input_paths: tuple[Path, ...]

    @property
    def llm_stable_ids(self) -> tuple[str, ...]:
        return tuple(
            f"{row.part_file}#{row.part_statement_index}" for row in self.llm_rows
        )


@dataclass(frozen=True, slots=True)
class _PreparedPaper:
    replay: _PaperReplay
    matching_projection: RenderedTexMatchingProjection
    location_index: OcrLocationIndex
    repair_rows: tuple[StatementBodyRepairLlmRow, ...]
    stable_locations: Mapping[str, TextSpan]
    locators: Mapping[int, OcrLocationDecision]
    selected_locations: tuple[tuple[int, str, TextSpan], ...]
    production_repairs: Mapping[tuple[str, str], ProductionRepairEvidence]


@dataclass(frozen=True, slots=True)
class _ReplayFailure:
    reason_type: str
    detail: str


@dataclass(frozen=True, slots=True)
class _PaperEvaluationJob:
    paper_id: str
    seeds: tuple[_SeedRelation, ...]
    split: Literal["development", "confirmation"]
    data_root: Path
    processed_data_root: Path
    processed_output_root: Path
    model: str
    compile_aux: bool = False
    aux_timeout_seconds: float = 45.0
    paper_timeout_seconds: float = 300.0


@dataclass(frozen=True, slots=True)
class _PaperEvaluationResult:
    paper_id: str
    seeds: tuple[_SeedRelation, ...] = ()
    cases: tuple[SelectedStatementRepairCase, ...] = ()
    workflow: PaperWorkflowObservations | None = None
    input_paths: tuple[Path, ...] = ()
    replay_failure: _ReplayFailure | None = None

    def __post_init__(self) -> None:
        has_success = bool(self.input_paths)
        if has_success == (self.replay_failure is not None):
            raise ValueError("paper evaluation requires exactly one result")
        if self.replay_failure is not None and (
            self.seeds or self.cases or self.workflow is not None
        ):
            raise ValueError("failed paper evaluation cannot carry derived rows")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_recipe(path: Path) -> dict[str, Any]:
    payload = _load_object(path)
    required = {
        "schema_version",
        "corpus_id",
        "verifier_report_name",
        "selected_identity_expected_count",
        "prior_replay_papers",
        "positive_enriched_cases",
        "identity_disagreements_csv",
        "identity_reviews_csv",
        "review_source_paths",
        "selection_rules",
        "exclusions",
    }
    if set(payload) != required:
        raise ValueError("statement-repair input manifest has an invalid vocabulary")
    if payload["schema_version"] != INPUT_SCHEMA_VERSION:
        raise ValueError("statement-repair input manifest schema is unsupported")
    for key in (
        "prior_replay_papers",
        "positive_enriched_cases",
        "review_source_paths",
        "selection_rules",
        "exclusions",
    ):
        if not isinstance(payload[key], list):
            raise ValueError(f"statement-repair input manifest {key} must be a list")
    return payload


def _paper_ids_from_labels(path: Path) -> set[str]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or "paper_id" not in rows[0]:
        raise ValueError(f"label source {path} must contain paper_id")
    return {row["paper_id"].strip() for row in rows if row["paper_id"].strip()}


def _valid_index(value: object, *, one_based: bool = False) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    minimum = 1 if one_based else 0
    return value if value >= minimum else None


def _verifier_identity_seeds(
    processed_output_root: Path,
    *,
    report_name: str,
) -> tuple[list[_SeedRelation], list[Path]]:
    """Seed selected identities before inspecting repair-shaped evidence."""

    seeds: list[_SeedRelation] = []
    reports = sorted(processed_output_root.glob(f"**/{report_name}"))
    for report_path in reports:
        payload = _load_object(report_path)
        paper_id = payload.get("paper_id")
        matches = payload.get("matches")
        if not isinstance(paper_id, str) or not isinstance(matches, list):
            raise ValueError(f"verifier report {report_path} has invalid rows")
        for row in matches:
            if not isinstance(row, Mapping):
                continue
            selected = row.get("identity_selected") is True
            candidate = row.get("best_candidate")
            if not isinstance(candidate, Mapping):
                if selected:
                    raise ValueError(
                        f"verifier report {report_path} selected an identity without a best candidate"
                    )
                continue
            tex_index = _valid_index(row.get("gold_index"), one_based=True)
            llm_index = _valid_index(candidate.get("global_index"))
            if tex_index is None or llm_index is None:
                raise ValueError(f"verifier report {report_path} has invalid identity")
            part_file = candidate.get("part_file")
            part_index = _valid_index(candidate.get("index_in_part"))
            stable_id_hint = (
                f"{part_file}#{part_index}"
                if isinstance(part_file, str) and part_file and part_index is not None
                else f"verifier-global-index#{llm_index}"
            )
            seeds.append(
                _SeedRelation(
                    paper_id,
                    tex_index - 1,
                    llm_index,
                    "selected_identity" if selected else "retained_only_diagnostic",
                    ("verifier_identity_selected",) if selected else (),
                    stable_id_hint,
                )
            )
    return seeds, reports


def _identity_negative_seeds(
    *, disagreements_path: Path, reviews_path: Path
) -> list[_SeedRelation]:
    with disagreements_path.open(newline="", encoding="utf-8") as handle:
        disagreement_by_id = {row["case_id"]: row for row in csv.DictReader(handle)}
    with reviews_path.open(newline="", encoding="utf-8") as handle:
        reviews = list(csv.DictReader(handle))
    seeds: list[_SeedRelation] = []
    for review in reviews:
        if review.get("containment_identity") != "DIFFERENT_IDENTITY":
            continue
        source = disagreement_by_id.get(review.get("case_id", ""))
        if source is None:
            raise ValueError("identity review has no disagreement source row")
        candidate_index = source.get("containment_candidate_index", "").strip()
        gold_index = source.get("gold_index", "").strip()
        if candidate_index and gold_index:
            seeds.append(
                _SeedRelation(
                    source["paper_id"],
                    int(gold_index) - 1,
                    int(candidate_index),
                    "different_identity_negative",
                )
            )
    return seeds


def _positive_enriched_seeds(rows: Sequence[object]) -> list[_SeedRelation]:
    output: list[_SeedRelation] = []
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("positive-enriched seed must be an object")
        paper_id = row.get("paper_id")
        tex_index = _valid_index(row.get("tex_index"))
        llm_index = _valid_index(row.get("llm_index"))
        reviewed_source = row.get("reviewed_source")
        if (
            not isinstance(paper_id, str)
            or tex_index is None
            or llm_index is None
            or reviewed_source not in {"ocr", "tex"}
        ):
            raise ValueError("positive-enriched seed has invalid fields")
        output.append(
            _SeedRelation(
                paper_id,
                tex_index,
                llm_index,
                "retained_only_diagnostic",
            )
        )
    return output


def _merge_seeds(seeds: Sequence[_SeedRelation]) -> list[_SeedRelation]:
    priority = {
        "different_identity_negative": 0,
        "retained_only_diagnostic": 1,
        "selected_identity": 2,
    }
    merged: dict[tuple[str, int, int], _SeedRelation] = {}
    for seed in seeds:
        key = (seed.paper_id, seed.tex_index, seed.llm_index)
        previous = merged.get(key)
        if previous is None:
            merged[key] = seed
            continue
        selected = (
            seed if priority[seed.cohort] > priority[previous.cohort] else previous
        )
        merged[key] = _SeedRelation(
            seed.paper_id,
            seed.tex_index,
            seed.llm_index,
            selected.cohort,
            tuple(
                sorted(set(previous.selection_sources) | set(seed.selection_sources))
            ),
            previous.llm_stable_id_hint or seed.llm_stable_id_hint,
        )
    return sorted(
        merged.values(), key=lambda row: (row.paper_id, row.tex_index, row.llm_index)
    )


def _unique_path(paths: Sequence[Path], *, description: str) -> Path:
    if not paths:
        raise FileNotFoundError(f"missing {description}")
    return sorted(paths, key=lambda path: (len(path.parts), path.as_posix()))[0]


def _proof_spans(
    result: ReconciliationResult,
    llm_rows: Sequence[FlattenedStatement],
    llm_spans: Mapping[int, tuple[int, int] | None],
    markdown: str,
) -> tuple[TextSpan, ...]:
    spans: set[TextSpan] = {
        TextSpan(decision.markdown_start_offset, decision.markdown_end_offset)
        for decision in result.proof_decisions
        if decision.markdown_start_offset is not None
        and decision.markdown_end_offset is not None
    }
    index = build_ocr_location_index(markdown)
    for row in llm_rows:
        if not row.proof or not row.proof.strip():
            continue
        raw_span = llm_spans.get(row.index)
        start = raw_span[1] if raw_span is not None else 0
        located = locate_ocr_content(
            markdown, row.proof, start=start, kind="proof", location_index=index
        )
        for scored in (located.accepted, located.best, located.runner_up):
            if scored is not None:
                spans.add(TextSpan(scored.candidate.start, scored.candidate.end))
    return tuple(sorted(spans, key=lambda span: (span.start, span.end)))


def _replay_paper(
    *,
    paper_id: str,
    data_root: Path,
    processed_data_root: Path,
    processed_output_root: Path,
    model: str,
    compile_aux_enabled: bool = False,
    aux_timeout_seconds: float = 45.0,
) -> _PaperReplay:
    tex_path = _unique_path(
        list(data_root.glob(f"**/{paper_id}/statements.json")),
        description=f"TeX statements for {paper_id}",
    )
    markdown_path = _unique_path(
        list(processed_data_root.glob(f"**/{paper_id}.md")),
        description=f"OCR Markdown for {paper_id}",
    )
    resolved_path = _unique_path(
        list(
            processed_output_root.glob(
                f"**/{paper_id}/**/llm_output/{model}/resolved_statements.json"
            )
        ),
        description=f"resolved LLM statements for {paper_id}",
    )
    source_dir = tex_path.parent / f"{paper_id}_source"
    if not source_dir.is_dir():
        raise FileNotFoundError(f"missing live TeX source for {paper_id}")
    markdown = markdown_path.read_text(encoding="utf-8")
    historical_tex = _legacy_tex_result(_load_object(tex_path)).result
    tex_result = extract_tex_directory(
        source_dir,
        aux_compiler=(
            partial(compile_aux, timeout_seconds=aux_timeout_seconds)
            if compile_aux_enabled
            else None
        ),
    )
    if tex_result.status not in {"available", "partial"}:
        raise ValueError(f"live TeX extraction is {tex_result.status}")
    if len(historical_tex.statements) != len(tex_result.statements):
        raise ValueError(
            "live TeX extraction changed the historical statement count: "
            f"{len(historical_tex.statements)} != {len(tex_result.statements)}"
        )
    for index, (historical, live) in enumerate(
        zip(historical_tex.statements, tex_result.statements, strict=True)
    ):
        if (
            historical.raw_tex != live.raw_tex
            or historical.canonical_type != live.canonical_type
        ):
            raise ValueError(
                f"live TeX statement {index} does not preserve its historical identity"
            )
    llm = _llm_statements(
        _load_object(resolved_path), artifact=resolved_path, markdown=markdown
    )
    llm_rows = tuple(llm.statements)
    spans = _llm_spans(llm, markdown)
    result = reconcile_statements(
        llm_rows,
        markdown_text=markdown,
        tex_result=tex_result,
        llm_spans=spans,
        policy=ReconciliationPolicy(automatic_recovery_enabled=True),
    )
    source_inputs = tuple(
        source_dir / relative_path for relative_path in tex_result.reachable_files
    )
    return _PaperReplay(
        tex_result,
        llm_rows,
        spans,
        result,
        markdown,
        _proof_spans(result, llm_rows, spans, markdown),
        (tex_path, markdown_path, resolved_path, *source_inputs),
    )


def _validate_workers(workers: int) -> None:
    if isinstance(workers, bool) or workers < 1:
        raise ValueError("workers must be a positive integer")


def _validate_aux_timeout(timeout_seconds: float) -> None:
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not math.isfinite(timeout_seconds)
        or timeout_seconds <= 0
    ):
        raise ValueError("AUX timeout must be finite and positive")


def _validate_paper_timeout(timeout_seconds: float) -> None:
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not math.isfinite(timeout_seconds)
        or timeout_seconds <= 0
    ):
        raise ValueError("paper timeout must be finite and positive")


@contextmanager
def _paper_evaluation_timeout(timeout_seconds: float) -> Iterator[None]:
    """Bound CPU-heavy source parsing inside each spawned Unix worker."""

    if not hasattr(signal, "SIGALRM") or not hasattr(signal, "setitimer"):
        raise RuntimeError("paper evaluation timeouts require Unix interval timers")

    def raise_timeout(_signum: int, _frame: object) -> None:
        raise TimeoutError(f"paper evaluation exceeded {timeout_seconds:g} seconds")

    previous_handler = signal.signal(signal.SIGALRM, raise_timeout)
    signal.setitimer(signal.ITIMER_REAL, timeout_seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)


def _positive_int_argument(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def _replay_failure(error: Exception) -> _ReplayFailure:
    detail = str(error).strip()
    reason = type(error).__name__ + (f": {detail[:240]}" if detail else "")
    return _ReplayFailure(type(error).__name__, reason)


def _production_link_seeds(paper_id: str, replay: _PaperReplay) -> list[_SeedRelation]:
    llm_index_by_id = {
        stable_id: index for index, stable_id in enumerate(replay.llm_stable_ids)
    }
    return [
        _SeedRelation(
            paper_id,
            tex_index,
            llm_index_by_id[decision.llm_stable_id],
            "selected_identity",
            ("production_statement_link",),
        )
        for tex_index, decision in enumerate(replay.result.link_decisions)
        if decision.outcome == "linked" and decision.llm_stable_id in llm_index_by_id
    ]


def _validate_seed_bounds(
    seed: _SeedRelation, *, tex_count: int, llm_count: int
) -> None:
    if not (0 <= seed.tex_index < tex_count and 0 <= seed.llm_index < llm_count):
        raise ValueError(
            "seeded statement-repair identity is outside its replay: "
            f"{seed.paper_id}:{seed.tex_index}:{seed.llm_index}"
        )


def _record_replay_failure(
    *,
    paper_id: str,
    error: Exception,
    review_queue: list[dict[str, object]],
) -> str:
    return _record_replay_failure_payload(
        paper_id=paper_id,
        failure=_replay_failure(error),
        review_queue=review_queue,
    )


def _record_replay_failure_payload(
    *,
    paper_id: str,
    failure: _ReplayFailure,
    review_queue: list[dict[str, object]],
) -> str:
    review_queue.append(
        {
            "paper_id": paper_id,
            "reason": "paper replay unavailable",
            "reason_type": failure.reason_type,
            "detail": failure.detail,
        }
    )
    return failure.detail


def _candidate_evidence(
    scored: ScoredOcrLocation | None, markdown: str
) -> OcrCandidateEvidence | None:
    if scored is None:
        return None
    candidate = scored.candidate
    span = TextSpan(candidate.start, candidate.end)
    return OcrCandidateEvidence(
        span,
        markdown[span.start : span.end],
        candidate.method,
        scored.scores,
        candidate.heading_type,
        candidate.heading_label,
    )


def _unavailable_case_for_seed(
    seed: _SeedRelation,
    *,
    split: Literal["development", "confirmation"],
    reason: str,
) -> SelectedStatementRepairCase:
    tex_id = f"tex-statement-{seed.tex_index}"
    llm_stable_id = (
        seed.llm_stable_id_hint or f"unavailable-global-index#{seed.llm_index}"
    )
    return SelectedStatementRepairCase(
        case_id=build_repair_case_id(seed.paper_id, tex_id, llm_stable_id),
        paper_id=seed.paper_id,
        split=split,
        cohort=seed.cohort,
        tex_id=tex_id,
        canonical_type="unknown",
        llm_stable_id=llm_stable_id,
        selection_sources=seed.selection_sources,
        tex_body=None,
        raw_tex_body=None,
        llm_body=None,
        projected_tex_body=None,
        projection_status="missing",
        projection_version=None,
        projection_sha256=None,
        projection_diagnostics=(),
        locator_reason="replay_unavailable",
        accepted_ocr=None,
        best_rejected_ocr=None,
        runner_up_ocr=None,
        existing_llm_location=None,
        neighboring_anchors=(),
        protected_spans=(),
        replay_unavailable_reason=reason,
    )


def _prepare_paper(
    replay: _PaperReplay, seeds: Sequence[_SeedRelation]
) -> _PreparedPaper:
    matching_projection = build_rendered_tex_matching_projection(replay.tex_result)
    location_index = build_ocr_location_index(replay.markdown)
    repair_rows = tuple(
        StatementBodyRepairLlmRow(
            replay.llm_stable_ids[index],
            row,
            TextSpan(*span)
            if (span := replay.llm_spans.get(index)) is not None
            else None,
        )
        for index, row in enumerate(replay.llm_rows)
    )
    final_locations = dict(replay.result.statement_locations)
    stable_locations: dict[str, TextSpan] = {}
    for final_index, payload in enumerate(replay.result.statements):
        location = final_locations.get(final_index)
        if location is None:
            continue
        stable_id = f"{payload['part_file']}#{payload['part_statement_index']}"
        stable_locations[stable_id] = location.span
    locators: dict[int, OcrLocationDecision] = {}
    for tex_index in sorted({seed.tex_index for seed in seeds}):
        statement = replay.tex_result.statements[tex_index]
        locators[tex_index] = locate_ocr_content(
            replay.markdown,
            matching_projection.statement_text(statement),
            kind="statement",
            canonical_type=statement.canonical_type,
            display_number=statement.display_number,
            location_index=location_index,
        )
    selected_locations = tuple(
        sorted(
            (
                seed.tex_index,
                replay.llm_stable_ids[seed.llm_index],
                stable_locations[replay.llm_stable_ids[seed.llm_index]],
            )
            for seed in seeds
            if seed.cohort == "selected_identity"
            and replay.llm_stable_ids[seed.llm_index] in stable_locations
        )
    )
    return _PreparedPaper(
        replay,
        matching_projection,
        location_index,
        repair_rows,
        stable_locations,
        locators,
        selected_locations,
        {
            (decision.tex_id, decision.llm_stable_id): (
                ProductionRepairEvidence.from_decision(decision)
            )
            for decision in replay.result.body_repair_decisions
        },
    )


def _nearest_neighbors(
    prepared: _PreparedPaper,
    seed: _SeedRelation,
    locator: OcrLocationDecision,
) -> tuple[NeighborAnchor, ...]:
    replay = prepared.replay
    stable_id = replay.llm_stable_ids[seed.llm_index]
    neighbors: list[NeighborAnchor] = []
    selected_before = [
        row
        for row in prepared.selected_locations
        if row[0] < seed.tex_index and row[1] != stable_id
    ]
    selected_after = [
        row
        for row in prepared.selected_locations
        if row[0] > seed.tex_index and row[1] != stable_id
    ]
    if selected_before:
        _, neighbor_id, span = max(selected_before, key=lambda row: row[0])
        neighbors.append(
            NeighborAnchor(
                f"selected:{neighbor_id}",
                "selected_statement",
                "predecessor",
                span,
            )
        )
    if selected_after:
        _, neighbor_id, span = min(selected_after, key=lambda row: row[0])
        neighbors.append(
            NeighborAnchor(
                f"selected:{neighbor_id}",
                "selected_statement",
                "successor",
                span,
            )
        )
    reference = prepared.stable_locations.get(stable_id)
    if reference is None:
        scored = locator.accepted or locator.best
        if scored is not None:
            reference = TextSpan(scored.candidate.start, scored.candidate.end)
    if reference is not None:
        proof_before = [
            span for span in replay.proof_spans if span.end <= reference.start
        ]
        proof_after = [
            span for span in replay.proof_spans if span.start >= reference.end
        ]
        if proof_before:
            span = max(proof_before, key=lambda row: row.end)
            neighbors.append(
                NeighborAnchor(
                    f"proof:{span.start}:{span.end}",
                    "proof",
                    "predecessor",
                    span,
                )
            )
        if proof_after:
            span = min(proof_after, key=lambda row: row.start)
            neighbors.append(
                NeighborAnchor(
                    f"proof:{span.start}:{span.end}",
                    "proof",
                    "successor",
                    span,
                )
            )
    return tuple(
        sorted(
            neighbors,
            key=lambda row: (
                row.direction,
                row.kind,
                row.span.start,
                row.span.end,
                row.anchor_id,
            ),
        )
    )


def _case_for_seed(
    seed: _SeedRelation,
    prepared: _PreparedPaper,
    *,
    split: Literal["development", "confirmation"],
) -> SelectedStatementRepairCase:
    replay = prepared.replay
    statement: TexStatement = replay.tex_result.statements[seed.tex_index]
    llm_row = replay.llm_rows[seed.llm_index]
    stable_id = replay.llm_stable_ids[seed.llm_index]
    matching = prepared.matching_projection.statement_text(statement)
    locator = prepared.locators[seed.tex_index]
    sibling_spans = [
        span
        for _, other_id, span in prepared.selected_locations
        if other_id != stable_id
    ]
    neighbors = _nearest_neighbors(prepared, seed, locator)
    repair = prepared.production_repairs.get((statement.tex_id, stable_id))
    projection = replay.tex_result.statement_display_projections.get(statement.tex_id)
    projected_body = (
        projection.markdown
        if projection is not None
        and projection.status in {"rendered", "best_effort"}
        and projection.markdown
        else None
    )
    projection_status: Literal["rendered", "best_effort", "abstained", "missing"] = (
        projection.status if projection is not None else "missing"
    )
    related = related_content_contains_omission(
        PreparedStatementContent.from_text(matching),
        prepared.repair_rows[seed.llm_index],
        prepared.repair_rows,
    )
    return SelectedStatementRepairCase(
        build_repair_case_id(seed.paper_id, statement.tex_id, stable_id),
        seed.paper_id,
        split,
        seed.cohort,
        statement.tex_id,
        statement.canonical_type,
        stable_id,
        seed.selection_sources,
        matching,
        statement.raw_tex,
        llm_row.statement,
        projected_body,
        projection_status,
        TEX_DISPLAY_PROJECTOR_VERSION if projected_body is not None else None,
        text_sha256(projected_body) if projected_body is not None else None,
        tuple(
            f"{diagnostic.code}: {diagnostic.detail}"
            for diagnostic in projection.diagnostics
        )
        if projection is not None
        else (),
        locator.reason,
        _candidate_evidence(locator.accepted, replay.markdown),
        _candidate_evidence(locator.best, replay.markdown)
        if locator.accepted is None
        else None,
        _candidate_evidence(locator.runner_up, replay.markdown),
        prepared.stable_locations.get(stable_id),
        neighbors,
        tuple(
            sorted(
                {*sibling_spans, *replay.proof_spans},
                key=lambda span: (span.start, span.end),
            )
        ),
        repair,
        related,
        projection is not None and projection.status == "abstained",
    )


def _workflow_observations(
    paper_id: str, replay: _PaperReplay
) -> PaperWorkflowObservations:
    """Measure current statement recovery and TeX-edge projection in shadow."""

    mapping = dict(replay.result.tex_to_final_index)
    matching = build_rendered_tex_matching_projection(replay.tex_result)
    location_index = build_ocr_location_index(replay.markdown)
    llm_spans = tuple(
        TextSpan(*span) for span in replay.llm_spans.values() if span is not None
    )
    source_only: list[SourceOnlyStatementObservation] = []
    for tex_index, link in enumerate(replay.result.link_decisions):
        if link.outcome == "linked":
            continue
        statement = replay.tex_result.statements[tex_index]
        tex_body = matching.statement_text(statement)
        locator = locate_ocr_content(
            replay.markdown,
            tex_body,
            kind="statement",
            canonical_type=statement.canonical_type,
            display_number=statement.display_number,
            location_index=location_index,
        )
        accepted = locator.accepted
        candidate_span = (
            TextSpan(accepted.candidate.start, accepted.candidate.end)
            if accepted is not None
            else None
        )
        candidate_body = (
            replay.markdown[candidate_span.start : candidate_span.end]
            if candidate_span is not None
            else None
        )
        final_index = mapping.get(tex_index)
        outcome: SourceOnlyOutcome
        if final_index is not None:
            outcome = "admitted"
        elif accepted is None:
            outcome = "locator_rejected"
        elif any(spans_overlap(candidate_span, span) for span in llm_spans):
            outcome = "duplicate_overlap"
        else:
            outcome = "rejected_after_complete_ocr"
        source_only.append(
            SourceOnlyStatementObservation(
                paper_id,
                statement.tex_id,
                statement.canonical_type,
                outcome,
                "accepted" if accepted is not None else locator.reason,
                candidate_span,
                candidate_body,
                tex_body,
                final_index,
            )
        )

    mentions = {
        mention.mention_id: mention for mention in replay.tex_result.reference_mentions
    }
    references: list[ReferenceProjectionObservation] = []
    projection_error: str | None = None
    try:
        projection = project_reconciled_tex_statement_reference_edges(
            replay.result.statements,
            tex_result=replay.tex_result,
            reconciliation=replay.result,
        )
    except ValueError as exc:
        projection_error = f"{type(exc).__name__}: {str(exc)[:240]}"
    else:
        for decision in projection.decisions:
            mention = mentions[decision.mention_id]
            references.append(
                ReferenceProjectionObservation(
                    paper_id,
                    decision.mention_id,
                    mention.raw_tex,
                    decision.decision,
                    decision.source_tex_index,
                    decision.target_tex_index,
                    decision.source_final_index,
                    decision.target_final_index,
                    decision.target_kind,
                    decision.reason,
                )
            )
    return PaperWorkflowObservations(
        paper_id,
        len(replay.tex_result.statements),
        len(replay.llm_rows),
        sum(row.outcome == "linked" for row in replay.result.link_decisions),
        tuple(source_only),
        tuple(references),
        projection_error,
        body_repairs=tuple(
            sorted(
                (
                    ProductionRepairObservation(
                        paper_id,
                        row.tex_id,
                        row.llm_stable_id,
                        ProductionRepairEvidence.from_decision(row),
                    )
                    for row in replay.result.body_repair_decisions
                ),
                key=lambda row: row.pair_id,
            )
        ),
        statement_text_origins=tuple(
            sorted(Counter(replay.result.statement_text_origins).items())
        ),
        proof_ownership_methods=tuple(
            sorted(
                Counter(
                    row.ownership_method or "unresolved"
                    for row in replay.result.proof_decisions
                ).items()
            )
        ),
        approximate_geometry_count=sum(
            "approximate_tex_ocr_geometry" in location.location.anomalies
            for _, location in replay.result.statement_locations
        ),
    )


def _evaluate_paper_job(job: _PaperEvaluationJob) -> _PaperEvaluationResult:
    """Keep immutable production replay objects inside one worker process."""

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
            return _evaluate_replayed_paper(job, replay)
    except (FileNotFoundError, ValueError, OSError, json.JSONDecodeError) as exc:
        return _PaperEvaluationResult(
            job.paper_id,
            replay_failure=_replay_failure(exc),
        )


def _evaluate_replayed_paper(
    job: _PaperEvaluationJob, replay: _PaperReplay
) -> _PaperEvaluationResult:
    """Convert one process-local production replay into pickle-safe research rows."""

    seeds = tuple(
        _merge_seeds((*job.seeds, *_production_link_seeds(job.paper_id, replay)))
    )
    for seed in seeds:
        _validate_seed_bounds(
            seed,
            tex_count=len(replay.tex_result.statements),
            llm_count=len(replay.llm_rows),
        )
    prepared = _prepare_paper(replay, seeds)
    cases = tuple(_case_for_seed(seed, prepared, split=job.split) for seed in seeds)
    return _PaperEvaluationResult(
        paper_id=job.paper_id,
        seeds=seeds,
        cases=cases,
        workflow=_workflow_observations(job.paper_id, replay),
        input_paths=replay.input_paths,
    )


def _evaluate_papers(
    jobs: Sequence[_PaperEvaluationJob], *, workers: int
) -> list[_PaperEvaluationResult]:
    """Evaluate papers in bounded processes and consume in stable job order."""

    _validate_workers(workers)
    if workers == 1:
        return [_evaluate_paper_job(job) for job in jobs]
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
    ) as executor:
        job_iterator = iter(enumerate(jobs))
        pending: dict[Future[_PaperEvaluationResult], int] = {}
        for _ in range(min(workers, len(jobs))):
            index, job = next(job_iterator)
            pending[executor.submit(_evaluate_paper_job, job)] = index
        results: dict[int, _PaperEvaluationResult] = {}
        while pending:
            completed, _ = wait(tuple(pending), return_when=FIRST_COMPLETED)
            for future in sorted(completed, key=pending.__getitem__):
                results[pending.pop(future)] = future.result()
                try:
                    index, job = next(job_iterator)
                except StopIteration:
                    continue
                pending[executor.submit(_evaluate_paper_job, job)] = index
        return [results[index] for index in range(len(jobs))]


def _artifact_digest(path: Path, *, role: str, repository_root: Path) -> ArtifactDigest:
    try:
        name = path.resolve().relative_to(repository_root.resolve()).as_posix()
    except ValueError:
        name = path.resolve().as_posix()
    return ArtifactDigest(name, role, _sha256_file(path))


def _tex_review_inventory(
    cases: Sequence[SelectedStatementRepairCase],
) -> dict[str, object]:
    """Inventory canonical TeX proposals and one deterministic recall stratum."""

    rows: list[dict[str, object]] = []
    for case in cases:
        repair = case.production_repair
        if repair is None:
            continue
        reasons: list[str] = []
        if not case.identity_selected:
            reasons.append("identity_not_independently_selected")
        if case.locator_reason != "completeness_gate" or case.best_rejected_ocr is None:
            reasons.append("no_rejected_partial_ocr_anchor")
        if (
            case.projection_status not in {"rendered", "best_effort"}
            or not case.projected_tex_body
        ):
            reasons.append("complete_tex_projection_unavailable")
        eligible = not reasons
        rows.append(
            {
                "case_id": case.case_id,
                "paper_id": case.paper_id,
                "split": case.split,
                "tex_id": case.tex_id,
                "llm_stable_id": case.llm_stable_id,
                "authority_sources": list(case.selection_sources),
                "production_action": repair.action,
                "body_source": repair.body_source,
                "tex_projection_status": repair.tex_projection_status
                or case.projection_status,
                "projected_body": case.projected_tex_body,
                "projected_body_sha256": (
                    text_sha256(case.projected_tex_body)
                    if case.projected_tex_body is not None
                    else None
                ),
                "llm_body": case.llm_body,
                "partial_ocr_body": (
                    case.best_rejected_ocr.body
                    if case.best_rejected_ocr is not None
                    else None
                ),
                "eligible_tex_cohort": eligible,
                "exclusion_reasons": reasons,
            }
        )

    proposals = [row for row in rows if row["production_action"] == "replace_from_tex"]
    nonproposals = [
        row
        for row in rows
        if row["eligible_tex_cohort"] and row["production_action"] != "replace_from_tex"
    ]
    nonproposal_target = min(50, max(10, len(proposals)))
    selected_nonproposal_ids = {
        str(row["case_id"])
        for row in sorted(
            nonproposals,
            key=lambda row: canonical_sha256(
                {"case_id": row["case_id"], "stratum": "tex-nonproposal-v1"}
            ),
        )[:nonproposal_target]
    }
    for row in rows:
        proposed = row["production_action"] == "replace_from_tex"
        selected_nonproposal = str(row["case_id"]) in selected_nonproposal_ids
        row["review_stratum"] = (
            "tex_proposal"
            if proposed
            else "deterministic_nonproposal"
            if selected_nonproposal
            else None
        )
        row["selected_for_review"] = proposed or selected_nonproposal
        row["semantic_sha256"] = canonical_sha256(row)
    by_exclusion: Counter[str] = Counter()
    for row in rows:
        exclusion_reasons = row["exclusion_reasons"]
        assert isinstance(exclusion_reasons, list)
        by_exclusion.update(str(reason) for reason in exclusion_reasons)
    payload: dict[str, object] = {
        "schema_version": "tex-statement-repair-review-inventory-v1",
        "candidate_count": len(rows),
        "eligible_candidate_count": sum(
            bool(row["eligible_tex_cohort"]) for row in rows
        ),
        "production_tex_proposal_count": len(proposals),
        "qualifying_tex_proposal_count": sum(
            bool(row["eligible_tex_cohort"]) for row in proposals
        ),
        "selected_nonproposal_count": len(selected_nonproposal_ids),
        "by_exclusion_reason": dict(sorted(by_exclusion.items())),
        "nonproposal_selection_rule": (
            "SHA-256(case_id, tex-nonproposal-v1), first min(50, "
            "max(10, production_tex_proposal_count)) eligible rows"
        ),
        "rows": sorted(rows, key=lambda row: str(row["case_id"])),
    }
    payload["semantic_sha256"] = canonical_sha256(payload)
    return payload


def _write_workflow_artifacts(
    *,
    output_dir: Path,
    papers: Sequence[PaperWorkflowObservations],
    cases: Sequence[SelectedStatementRepairCase],
    decisions: Sequence[ResearchDecision],
) -> dict[str, object]:
    body_differences = build_body_difference_observations(cases, decisions)
    ordered_papers = tuple(sorted(papers, key=lambda row: row.paper_id))
    source_only = tuple(
        sorted(
            (row for paper in ordered_papers for row in paper.source_only),
            key=lambda row: (row.paper_id, row.tex_id),
        )
    )
    references = tuple(
        sorted(
            (row for paper in ordered_papers for row in paper.references),
            key=lambda row: (row.paper_id, row.mention_id),
        )
    )
    aggregate = aggregate_workflow_observations(ordered_papers, body_differences)
    tex_review_inventory = _tex_review_inventory(cases)

    def write(name: str, payload: object) -> None:
        (output_dir / name).write_text(
            json.dumps(
                payload,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            + "\n",
            encoding="utf-8",
        )

    write("workflow_papers.json", [row.to_payload() for row in ordered_papers])
    write(
        "body_difference_observations.json",
        [row.to_payload() for row in body_differences],
    )
    write(
        "source_only_statement_observations.json",
        [row.to_payload() for row in source_only],
    )
    write(
        "reference_projection_observations.json",
        [row.to_payload() for row in references],
    )
    write("workflow_aggregate.json", aggregate)
    write("tex_review_inventory.json", tex_review_inventory)
    report_path = output_dir / "report.md"
    report_path.write_text(
        report_path.read_text(encoding="utf-8")
        + "\n## Adjacent recall opportunities\n\n"
        + f"Body differences: {len(body_differences)}\n\n"
        + f"Unlinked TeX statement observations: {len(source_only)}\n\n"
        + f"TeX reference decisions: {len(references)}\n\n"
        + "Canonical TeX proposals selected for review: "
        + f"{tex_review_inventory['production_tex_proposal_count']}\n\n"
        + "Qualifying TeX proposals: "
        + f"{tex_review_inventory['qualifying_tex_proposal_count']}\n\n"
        + "See workflow_aggregate.json for outcome counts.\n",
        encoding="utf-8",
    )
    names = sorted(
        path.name
        for path in output_dir.iterdir()
        if path.is_file() and path.name != "SHA256SUMS"
    )
    (output_dir / "SHA256SUMS").write_text(
        "\n".join(f"{_sha256_file(output_dir / name)}  {name}" for name in names)
        + "\n",
        encoding="utf-8",
    )
    return aggregate


def _load_review_labels(path: Path | None) -> tuple[RepairReviewLabel, ...]:
    if path is None:
        return ()
    labels: list[RepairReviewLabel] = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number} is not valid JSON") from exc
        if not isinstance(payload, Mapping):
            raise ValueError("repair review row must be an object")
        labels.append(
            RepairReviewLabel(
                str(payload["case_id"]),
                str(payload["paper_id"]),
                payload["split"],
                payload["review_status"],
                payload.get("expected_action"),
                payload.get("expected_body_sha256"),
                str(payload.get("reviewed_notes", "")),
            )
        )
    return tuple(labels)


def run_evaluation(
    *,
    input_manifest_path: Path,
    repository_root: Path,
    data_root: Path,
    processed_data_root: Path,
    processed_output_root: Path,
    development_labels_csv: Path,
    confirmation_labels_csv: Path,
    output_dir: Path,
    run_id: str,
    code_version: str,
    model: str = "GLM-5",
    max_papers: int | None = None,
    workers: int = 1,
    compile_aux_enabled: bool = False,
    aux_timeout_seconds: float = 45.0,
    paper_timeout_seconds: float = 300.0,
    review_labels_jsonl: Path | None = None,
    reproduction_command: str,
) -> dict[str, object]:
    _validate_workers(workers)
    _validate_aux_timeout(aux_timeout_seconds)
    _validate_paper_timeout(paper_timeout_seconds)
    if not run_id or not code_version:
        raise ValueError("fixed run identity and code version are required")
    recipe = _load_recipe(input_manifest_path)
    verifier_seeds, verifier_reports = _verifier_identity_seeds(
        processed_output_root, report_name=str(recipe["verifier_report_name"])
    )
    selected_count = sum(seed.cohort == "selected_identity" for seed in verifier_seeds)
    if selected_count != recipe["selected_identity_expected_count"]:
        raise ValueError(
            "selected identity cohort drifted: "
            f"expected {recipe['selected_identity_expected_count']}, got {selected_count}"
        )
    disagreements = repository_root / str(recipe["identity_disagreements_csv"])
    reviews = repository_root / str(recipe["identity_reviews_csv"])
    seeds = [
        *verifier_seeds,
        *_identity_negative_seeds(
            disagreements_path=disagreements, reviews_path=reviews
        ),
        *_positive_enriched_seeds(recipe["positive_enriched_cases"]),
    ]
    development_papers = _paper_ids_from_labels(development_labels_csv)
    confirmation_papers = _paper_ids_from_labels(confirmation_labels_csv)
    if development_papers & confirmation_papers:
        raise ValueError("development and confirmation label sources overlap")
    paper_ids = sorted(
        {seed.paper_id for seed in seeds}
        | {str(value) for value in recipe["prior_replay_papers"]}
    )
    if max_papers is not None:
        if max_papers < 1:
            raise ValueError("max_papers must be positive")
        paper_ids = paper_ids[:max_papers]
    paper_set = set(paper_ids)
    seeds = [seed for seed in seeds if seed.paper_id in paper_set]
    initial_seeds_by_paper: dict[str, list[_SeedRelation]] = {}
    for seed in seeds:
        initial_seeds_by_paper.setdefault(seed.paper_id, []).append(seed)
    jobs = tuple(
        _PaperEvaluationJob(
            paper_id,
            tuple(initial_seeds_by_paper.get(paper_id, ())),
            "confirmation" if paper_id in confirmation_papers else "development",
            data_root,
            processed_data_root,
            processed_output_root,
            model,
            compile_aux_enabled,
            aux_timeout_seconds,
            paper_timeout_seconds,
        )
        for paper_id in paper_ids
    )
    results = _evaluate_papers(jobs, workers=workers)
    replay_failures: dict[str, str] = {}
    queue: list[dict[str, object]] = []
    for result in results:
        if result.replay_failure is not None:
            replay_failures[result.paper_id] = _record_replay_failure_payload(
                paper_id=result.paper_id,
                failure=result.replay_failure,
                review_queue=queue,
            )
    seeds = []
    cases: list[SelectedStatementRepairCase] = []
    for result in results:
        paper_id = result.paper_id
        if result.replay_failure is not None:
            paper_seeds = _merge_seeds(initial_seeds_by_paper.get(paper_id, ()))
            seeds.extend(paper_seeds)
            reason = replay_failures[paper_id]
            for seed in paper_seeds:
                case = _unavailable_case_for_seed(
                    seed,
                    split=(
                        "confirmation"
                        if seed.paper_id in confirmation_papers
                        else "development"
                    ),
                    reason=reason,
                )
                cases.append(case)
                queue.append(
                    {
                        "case_id": case.case_id,
                        "paper_id": case.paper_id,
                        "cohort": case.cohort,
                        "reason": "selected pair production replay unavailable",
                        "detail": reason,
                    }
                )
            continue
        seeds.extend(result.seeds)
        cases.extend(result.cases)
    decisions = tuple(evaluate_selected_statement_case(case) for case in cases)
    labels = _load_review_labels(review_labels_jsonl)
    if max_papers is not None:
        labels = tuple(label for label in labels if label.paper_id in paper_set)
    reviewed_case_ids = {label.case_id for label in labels}
    for case in cases:
        if case.case_id not in reviewed_case_ids:
            queue.append(
                {
                    "case_id": case.case_id,
                    "paper_id": case.paper_id,
                    "cohort": case.cohort,
                    "reason": "review label unavailable",
                }
            )
    consumed = {
        input_manifest_path,
        development_labels_csv,
        confirmation_labels_csv,
        disagreements,
        reviews,
        *(repository_root / str(path) for path in recipe["review_source_paths"]),
        *(path for result in results for path in result.input_paths),
        *(
            path
            for path in verifier_reports
            if _load_object(path).get("paper_id") in paper_set
        ),
    }
    if review_labels_jsonl is not None:
        consumed.add(review_labels_jsonl)
    artifacts = tuple(
        sorted(
            (
                _artifact_digest(
                    path, role="research_input", repository_root=repository_root
                )
                for path in consumed
            ),
            key=lambda row: row.name,
        )
    )
    included = {case.paper_id for case in cases}
    manifest = RepairEvaluationManifest(
        f"{recipe['corpus_id']}:{run_id}",
        artifacts,
        tuple(
            sorted(
                (
                    ("reconciliation", RECONCILIATION_POLICY_VERSION),
                    ("projection", TEX_DISPLAY_PROJECTOR_VERSION),
                    ("runner", RUNNER_VERSION),
                    ("code", code_version),
                )
            )
        ),
        tuple(sorted(str(value) for value in recipe["selection_rules"])),
        tuple(sorted(str(value) for value in recipe["exclusions"])),
        tuple(sorted(included - confirmation_papers)),
        tuple(sorted(included & confirmation_papers)),
        tuple(
            sorted(
                {str(row["paper_id"]) for row in recipe["positive_enriched_cases"]}
                & included
            )
        ),
    )
    workflow_papers = tuple(
        result.workflow for result in results if result.workflow is not None
    )
    # Validate the canonical pair-level decisions before creating an output
    # directory. A failed run must not publish internally contradictory files.
    assert_production_case_parity(workflow_papers, cases)
    aggregate = write_repair_evaluation(
        output_dir=output_dir,
        input_roots=(data_root, processed_data_root, processed_output_root),
        manifest=manifest,
        cases=cases,
        decisions=decisions,
        labels=labels,
        review_queue=queue,
        reproduction_command=reproduction_command,
        expected_seed_count=len(seeds),
    )
    _write_workflow_artifacts(
        output_dir=output_dir,
        papers=workflow_papers,
        cases=cases,
        decisions=decisions,
    )
    return aggregate


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-manifest", type=Path, required=True)
    parser.add_argument("--repository-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--processed-data-root", type=Path, required=True)
    parser.add_argument("--processed-output-root", type=Path, required=True)
    parser.add_argument("--development-labels-csv", type=Path, required=True)
    parser.add_argument("--confirmation-labels-csv", type=Path, required=True)
    parser.add_argument("--review-labels-jsonl", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--code-version", required=True)
    parser.add_argument("--model", default="GLM-5")
    parser.add_argument("--max-papers", type=int)
    parser.add_argument("--workers", type=_positive_int_argument, default=1)
    parser.add_argument(
        "--compile-aux",
        action="store_true",
        help="run the bounded AUX compiler during live source extraction",
    )
    parser.add_argument("--aux-timeout-seconds", type=float, default=45.0)
    parser.add_argument("--paper-timeout-seconds", type=float, default=300.0)
    parser.add_argument("--reproduction-command")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    command = args.reproduction_command or " ".join(
        shlex.quote(value)
        for value in [sys.executable, "-m", RUNNER_MODULE, *(argv or sys.argv[1:])]
    )
    run_evaluation(
        input_manifest_path=args.input_manifest,
        repository_root=args.repository_root,
        data_root=args.data_root,
        processed_data_root=args.processed_data_root,
        processed_output_root=args.processed_output_root,
        development_labels_csv=args.development_labels_csv,
        confirmation_labels_csv=args.confirmation_labels_csv,
        review_labels_jsonl=args.review_labels_jsonl,
        output_dir=args.output_dir,
        run_id=args.run_id,
        code_version=args.code_version,
        model=args.model,
        max_papers=args.max_papers,
        workers=args.workers,
        compile_aux_enabled=args.compile_aux,
        aux_timeout_seconds=args.aux_timeout_seconds,
        paper_timeout_seconds=args.paper_timeout_seconds,
        reproduction_command=command,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
