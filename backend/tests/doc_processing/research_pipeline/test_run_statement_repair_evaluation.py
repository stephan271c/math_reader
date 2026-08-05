from __future__ import annotations

import hashlib
import json
from pathlib import Path
import pickle
import time
from types import SimpleNamespace

import pytest

from doc_processing.extraction.parts import FlattenedStatement
from doc_processing.matching.content import PreparedStatementContent, score_content
from doc_processing.reconciliation.contracts import ReconciliationResult
from doc_processing.reconciliation.location import (
    OcrLocationCandidate,
    OcrLocationDecision,
    ScoredOcrLocation,
)
from doc_processing.reconciliation.statement_body_repair import (
    StatementBodyRepairDecision,
)
from doc_processing.reconciliation.statement_identity import resolve_statement_identity
from doc_processing.reconciliation.statement_linker import (
    StatementLinkLlmRow,
    StatementLinkTexRow,
    link_statements,
)
from doc_processing.research_pipeline.s06_analysis import (
    run_statement_repair_evaluation as runner,
)
from doc_processing.research_pipeline.s06_analysis.run_statement_repair_evaluation import (
    INPUT_SCHEMA_VERSION,
    _identity_negative_seeds,
    _load_recipe,
    _merge_seeds,
    _paper_ids_from_labels,
    _positive_enriched_seeds,
    _record_replay_failure,
    _unavailable_case_for_seed,
    _validate_seed_bounds,
    _verifier_identity_seeds,
)
from doc_processing.research_pipeline.s06_analysis.statement_repair_evaluation import (
    ProductionRepairEvidence,
    aggregate_research_decisions,
    evaluate_selected_statement_case,
)
from doc_processing.tex_source.contracts import (
    TexDisplayDiagnostic,
    TexSourceSpan,
    TexStatement,
    TexStatementDisplayProjection,
)


FIXTURE_MANIFEST = (
    Path(__file__).parents[3]
    / "doc_processing"
    / "research_pipeline"
    / "s06_analysis"
    / "statement_repair_evaluation_inputs.json"
)


def _report_row(
    *,
    selected: bool,
    source_count: int,
    candidate_count: int,
    containment: str,
    conflict: bool,
    gold_index: int,
    llm_index: int,
) -> dict[str, object]:
    return {
        "identity_selected": selected,
        "gold_index": gold_index,
        "best_candidate": {
            "global_index": llm_index,
            "evidence": {
                "containment_direction": containment,
                "token_evidence": {
                    "source_token_count": source_count,
                    "candidate_token_count": candidate_count,
                },
                "command_safety": {
                    "conflicting_command_evidence": conflict,
                },
            },
        },
    }


def test_selected_identity_is_seeded_before_all_repair_shaped_filters(
    tmp_path: Path,
) -> None:
    report_dir = tmp_path / "paper-a"
    report_dir.mkdir()
    rows = [
        # TeX is not longer.
        _report_row(
            selected=True,
            source_count=5,
            candidate_count=9,
            containment="neither",
            conflict=False,
            gold_index=1,
            llm_index=0,
        ),
        # Literal containment fails and command evidence conflicts.
        _report_row(
            selected=True,
            source_count=10,
            candidate_count=4,
            containment="neither",
            conflict=True,
            gold_index=2,
            llm_index=1,
        ),
        # Retained-only remains observable but has no authority.
        _report_row(
            selected=False,
            source_count=10,
            candidate_count=4,
            containment="source_contains_candidate",
            conflict=False,
            gold_index=3,
            llm_index=2,
        ),
    ]
    path = report_dir / "report.json"
    path.write_text(json.dumps({"paper_id": "paper-a", "matches": rows}))
    seeds, reports = _verifier_identity_seeds(tmp_path, report_name="report.json")
    assert reports == [path]
    assert [(row.tex_index, row.llm_index, row.cohort) for row in seeds] == [
        (0, 0, "selected_identity"),
        (1, 1, "selected_identity"),
        (2, 2, "retained_only_diagnostic"),
    ]
    assert seeds[0].selection_sources == ("verifier_identity_selected",)
    assert seeds[2].selection_sources == ()


def test_selected_identity_without_best_candidate_fails_honestly(
    tmp_path: Path,
) -> None:
    report_dir = tmp_path / "paper-missing"
    report_dir.mkdir()
    path = report_dir / "report.json"
    path.write_text(
        json.dumps(
            {
                "paper_id": "paper-missing",
                "matches": [
                    {
                        "identity_selected": True,
                        "gold_index": 1,
                        "best_candidate": None,
                    }
                ],
            }
        )
    )
    with pytest.raises(ValueError, match="selected an identity without"):
        _verifier_identity_seeds(tmp_path, report_name="report.json")


def test_selected_seed_wins_deduplication_but_negative_does_not_gain_authority() -> (
    None
):
    enriched = _positive_enriched_seeds(
        [
            {
                "paper_id": "paper-a",
                "tex_index": 2,
                "llm_index": 4,
                "reviewed_source": "tex",
            }
        ]
    )[0]
    selected = enriched.__class__(
        "paper-a", 2, 4, "selected_identity", ("production_statement_link",)
    )
    merged = _merge_seeds((enriched, selected))
    assert merged == [selected]


def test_out_of_range_selected_identity_fails_instead_of_disappearing() -> None:
    seed = _positive_enriched_seeds(
        [
            {
                "paper_id": "paper-a",
                "tex_index": 4,
                "llm_index": 8,
                "reviewed_source": "ocr",
            }
        ]
    )[0]
    with pytest.raises(ValueError, match="outside its replay"):
        _validate_seed_bounds(seed, tex_count=4, llm_count=8)


def test_missing_replay_is_recorded_for_typed_unavailable_cases() -> None:
    queue: list[dict[str, object]] = []
    reason = _record_replay_failure(
        paper_id="paper-selected",
        error=OSError("fixture"),
        review_queue=queue,
    )
    assert reason == "OSError: fixture"
    assert queue == [
        {
            "paper_id": "paper-selected",
            "reason": "paper replay unavailable",
            "reason_type": "OSError",
            "detail": "OSError: fixture",
        }
    ]


@pytest.mark.parametrize("workers", [0, -1, True])
def test_workers_must_be_a_positive_integer(workers: int) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        runner._validate_workers(workers)  # type: ignore[attr-defined]


@pytest.mark.parametrize("timeout_seconds", [0, -1, True, float("inf")])
def test_paper_timeout_must_be_finite_and_positive(timeout_seconds: float) -> None:
    with pytest.raises(ValueError, match="finite and positive"):
        runner._validate_paper_timeout(timeout_seconds)  # type: ignore[attr-defined]


def test_paper_timeout_interrupts_cpu_heavy_replay() -> None:
    with pytest.raises(TimeoutError, match="exceeded"):
        with runner._paper_evaluation_timeout(0.01):  # type: ignore[attr-defined]
            time.sleep(1)


def test_parallel_paper_replays_refill_on_completion_and_return_in_input_order(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    events: list[tuple[str, object]] = []

    class Future:
        def __init__(self, job: object) -> None:
            self.job = job

        def result(self) -> object:
            paper_id = str(getattr(self.job, "paper_id"))
            events.append(("result", paper_id))
            if paper_id == "paper-b":
                return runner._PaperEvaluationResult(  # type: ignore[attr-defined]
                    paper_id,
                    replay_failure=runner._ReplayFailure(  # type: ignore[attr-defined]
                        "ValueError", "ValueError: fixture failure"
                    ),
                )
            return runner._PaperEvaluationResult(  # type: ignore[attr-defined]
                paper_id,
                input_paths=(tmp_path / f"{paper_id}.json",),
            )

    class Executor:
        def __init__(self, *, max_workers: int, mp_context: object) -> None:
            del mp_context
            events.append(("workers", max_workers))

        def __enter__(self) -> Executor:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def submit(self, function: object, job: object) -> Future:
            del function
            paper_id = str(getattr(job, "paper_id"))
            events.append(("submit", paper_id))
            return Future(job)

    monkeypatch.setattr(runner, "ProcessPoolExecutor", Executor)

    def wait_for_latest(
        futures: tuple[Future, ...], *, return_when: object
    ) -> tuple[set[Future], set[Future]]:
        assert return_when is runner.FIRST_COMPLETED  # type: ignore[attr-defined]
        return {futures[-1]}, set(futures[:-1])

    monkeypatch.setattr(runner, "wait", wait_for_latest)
    jobs = tuple(
        runner._PaperEvaluationJob(  # type: ignore[attr-defined]
            paper_id,
            (),
            "development",
            tmp_path,
            tmp_path,
            tmp_path,
            "fixture",
        )
        for paper_id in ("paper-a", "paper-b", "paper-c", "paper-d")
    )
    outcomes = runner._evaluate_papers(  # type: ignore[attr-defined]
        jobs,
        workers=2,
    )
    assert [outcome.paper_id for outcome in outcomes] == [
        "paper-a",
        "paper-b",
        "paper-c",
        "paper-d",
    ]
    assert outcomes[0].replay_failure is None
    assert outcomes[1].replay_failure is not None
    assert outcomes[1].replay_failure.reason_type == "ValueError"
    assert outcomes[2].replay_failure is None
    assert outcomes[3].replay_failure is None
    assert events == [
        ("workers", 2),
        ("submit", "paper-a"),
        ("submit", "paper-b"),
        ("result", "paper-b"),
        ("submit", "paper-c"),
        ("result", "paper-c"),
        ("submit", "paper-d"),
        ("result", "paper-d"),
        ("result", "paper-a"),
    ]


def test_real_mappingproxy_replay_returns_pickle_safe_worker_result() -> None:
    repository_root = Path(__file__).parents[4]
    data_root = repository_root / "data"
    processed_data_root = repository_root / "processed_data"
    processed_output_root = repository_root / "processed_output"
    paper_id = "2012.40067"
    if not list(data_root.glob(f"**/{paper_id}/statements.json")):
        pytest.skip("real statement-repair replay inputs are unavailable")

    replay = runner._replay_paper(  # type: ignore[attr-defined]
        paper_id=paper_id,
        data_root=data_root,
        processed_data_root=processed_data_root,
        processed_output_root=processed_output_root,
        model="GLM-5",
    )
    with pytest.raises(TypeError, match="mappingproxy"):
        pickle.dumps(replay)

    job = runner._PaperEvaluationJob(  # type: ignore[attr-defined]
        paper_id,
        (),
        "development",
        data_root,
        processed_data_root,
        processed_output_root,
        "GLM-5",
    )
    serial = runner._evaluate_replayed_paper(job, replay)  # type: ignore[attr-defined]
    parallel = runner._evaluate_papers((job,), workers=2)[0]  # type: ignore[attr-defined]
    assert parallel.paper_id == paper_id
    assert parallel.replay_failure is None
    assert parallel.cases
    assert parallel == serial
    pickle.dumps(parallel)


def test_selected_replay_failure_emits_typed_observable_abstention() -> None:
    diagnostic = _positive_enriched_seeds(
        [
            {
                "paper_id": "paper-selected",
                "tex_index": 2,
                "llm_index": 4,
                "reviewed_source": "tex",
            }
        ]
    )[0]
    selected = diagnostic.__class__(
        diagnostic.paper_id,
        diagnostic.tex_index,
        diagnostic.llm_index,
        "selected_identity",
        ("verifier_identity_selected",),
        "part.json#4",
    )
    case = _unavailable_case_for_seed(
        selected, split="development", reason="ValueError: ownership failure"
    )
    decision = evaluate_selected_statement_case(case)
    assert case.replay_unavailable_reason == "ValueError: ownership failure"
    assert case.to_payload()["bodies"] == {
        "tex": None,
        "raw_tex": None,
        "llm": None,
        "tex_display_projection": None,
    }
    assert decision.action == "abstain_unsafe_or_ambiguous"
    assert "production replay unavailable" in decision.reason
    aggregate = aggregate_research_decisions(
        (case,), (decision,), expected_seed_count=1
    )
    assert aggregate["seed_to_decision_coverage"]["complete"] is True


def test_paper_preparation_builds_shared_projection_and_indexes_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = {"projection": 0, "index": 0, "locator": 0}

    class Projection:
        def statement_text(self, statement: object) -> str:
            return f"body {getattr(statement, 'tex_id')}"

    def projection_factory(_: object) -> Projection:
        calls["projection"] += 1
        return Projection()

    def index_factory(markdown: str) -> object:
        calls["index"] += 1
        return SimpleNamespace(markdown_text=markdown)

    def locator(*args: object, **kwargs: object) -> OcrLocationDecision:
        calls["locator"] += 1
        return OcrLocationDecision(None, None, None, None, "no_boundary_candidate")

    monkeypatch.setattr(
        runner, "build_rendered_tex_matching_projection", projection_factory
    )
    monkeypatch.setattr(runner, "build_ocr_location_index", index_factory)
    monkeypatch.setattr(runner, "locate_ocr_content", locator)
    statements = tuple(
        SimpleNamespace(
            tex_id=f"tex-{index}",
            canonical_type="theorem",
            display_number=str(index + 1),
        )
        for index in range(2)
    )
    llm_rows = tuple(
        SimpleNamespace(part_file="part.json", part_statement_index=index, index=index)
        for index in range(2)
    )
    replay = runner._PaperReplay(  # type: ignore[attr-defined]
        SimpleNamespace(statements=statements),
        llm_rows,
        {0: None, 1: None},
        SimpleNamespace(
            statement_locations=(), statements=(), body_repair_decisions=()
        ),
        "fixture markdown",
        (),
        (),
    )
    seeds = (
        runner._SeedRelation(  # type: ignore[attr-defined]
            "paper-a", 0, 0, "selected_identity", ("fixture",)
        ),
        runner._SeedRelation(  # type: ignore[attr-defined]
            "paper-a", 1, 1, "selected_identity", ("fixture",)
        ),
    )
    prepared = runner._prepare_paper(replay, seeds)  # type: ignore[arg-type,attr-defined]
    assert set(prepared.locators) == {0, 1}
    assert calls == {"projection": 1, "index": 1, "locator": 2}


def test_canonical_body_repairs_attach_exactly_to_research_cases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tex_ids = ("tex-keep", "tex-ocr", "tex-rendered", "tex-best-effort")
    llm_rows = tuple(
        FlattenedStatement.from_payload(
            {
                "type": "Theorem",
                "author_label": None,
                "system_number": str(index + 1),
                "inferred": False,
                "statement": f"original fixture statement {index} unique body",
                "proof": None,
                "equations": [],
                "references": [],
                "index": index,
                "part_file": "part.json",
                "part_statement_index": index,
            }
        )
        for index in range(4)
    )
    stable_ids = tuple(
        f"{row.part_file}#{row.part_statement_index}" for row in llm_rows
    )
    link_run = link_statements(
        tuple(
            StatementLinkTexRow(
                tex_id,
                PreparedStatementContent.from_text(row.statement),
                sequence_index=index,
            )
            for index, (tex_id, row) in enumerate(zip(tex_ids, llm_rows, strict=True))
        ),
        tuple(
            StatementLinkLlmRow(
                stable_id,
                PreparedStatementContent.from_text(row.statement),
                sequence_index=index,
            )
            for index, (stable_id, row) in enumerate(
                zip(stable_ids, llm_rows, strict=True)
            )
        ),
    ).decisions
    links_by_tex_id = {link.tex_id: link for link in link_run}
    links = tuple(links_by_tex_id[tex_id] for tex_id in tex_ids)

    ocr_body = "complete OCR replacement body with canonical evidence"
    rendered_body = "complete rendered TeX replacement body"
    best_effort_body = "complete best effort TeX replacement body"
    prefix = "document prefix\n"
    markdown = prefix + ocr_body + "\ndocument suffix"
    ocr_start = len(prefix)
    ocr_end = ocr_start + len(ocr_body)
    repairs = (
        StatementBodyRepairDecision(
            tex_ids[0], stable_ids[0], "keep", "canonical keep fixture"
        ),
        StatementBodyRepairDecision(
            tex_ids[1],
            stable_ids[1],
            "replace_from_ocr",
            "canonical OCR fixture",
            original_body=llm_rows[1].statement,
            final_ocr_body=ocr_body,
            ocr_start_offset=ocr_start,
            ocr_end_offset=ocr_end,
            accepted_ocr_span_id=hashlib.sha256(
                f"{ocr_start}:{ocr_end}:{ocr_body}".encode()
            ).hexdigest(),
        ),
        StatementBodyRepairDecision(
            tex_ids[2],
            stable_ids[2],
            "replace_from_tex",
            "canonical rendered TeX fixture",
            original_body=llm_rows[2].statement,
            final_tex_body=rendered_body,
            tex_projection_status="rendered",
        ),
        StatementBodyRepairDecision(
            tex_ids[3],
            stable_ids[3],
            "replace_from_tex",
            "canonical best-effort TeX fixture",
            original_body=llm_rows[3].statement,
            final_tex_body=best_effort_body,
            tex_projection_status="best_effort",
        ),
    )
    final_bodies = (
        llm_rows[0].statement,
        ocr_body,
        rendered_body,
        best_effort_body,
    )
    final_statements = []
    for row, final_body in zip(llm_rows, final_bodies, strict=True):
        payload = row.to_payload()
        payload["statement"] = final_body
        final_statements.append(payload)
    tex_statements = tuple(
        TexStatement(
            tex_id=tex_id,
            canonical_type="theorem",
            environment_name="theorem",
            latex_label=None,
            display_number=str(index + 1),
            raw_tex=row.statement,
            span=TexSourceSpan(
                "paper.tex", index * 100, index * 100 + 50, index + 1, index + 1
            ),
            source_order=index,
        )
        for index, (tex_id, row) in enumerate(zip(tex_ids, llm_rows, strict=True))
    )
    identities = []
    for statement, link, stable_id, row in zip(
        tex_statements, links, stable_ids, llm_rows, strict=True
    ):
        assert link.correction_eligibility is not None
        identities.append(
            resolve_statement_identity(
                statement=statement,
                correction_eligibility=link.correction_eligibility,
                llm_stable_id=stable_id,
                original_llm_type=row.type,
                original_llm_author_label=row.author_label,
            )
        )
    reconciliation = ReconciliationResult(
        statements=tuple(final_statements),
        statement_text_origins=("llm", "ocr", "tex", "tex"),
        tex_to_final_index=((0, 0), (1, 1), (2, 2), (3, 3)),
        link_decisions=links,
        body_repair_decisions=repairs,
        proof_decisions=(),
        statement_identity_decisions=tuple(identities),
    )

    projections = {
        tex_ids[0]: TexStatementDisplayProjection("rendered", llm_rows[0].statement),
        tex_ids[1]: TexStatementDisplayProjection("rendered", llm_rows[1].statement),
        tex_ids[2]: TexStatementDisplayProjection("rendered", rendered_body),
        tex_ids[3]: TexStatementDisplayProjection(
            "best_effort",
            best_effort_body,
            (TexDisplayDiagnostic("unsupported_command", "fixture fallback"),),
        ),
    }

    class Projection:
        def statement_text(self, statement: object) -> str:
            tex_id = str(getattr(statement, "tex_id"))
            return llm_rows[tex_ids.index(tex_id)].statement

    accepted_ocr = ScoredOcrLocation(
        OcrLocationCandidate(ocr_start, ocr_end, "exact_tokens"),
        score_content(
            PreparedStatementContent.from_text(ocr_body),
            PreparedStatementContent.from_text(ocr_body),
        ),
    )

    def locator(
        markdown_text: str, source_text: str, **_: object
    ) -> OcrLocationDecision:
        assert markdown_text == markdown
        if source_text == llm_rows[1].statement:
            return OcrLocationDecision(
                accepted_ocr,
                accepted_ocr,
                None,
                None,
                "accepted",
                "complete",
            )
        return OcrLocationDecision(None, None, None, None, "no_boundary_candidate")

    monkeypatch.setattr(
        runner, "build_rendered_tex_matching_projection", lambda _: Projection()
    )
    monkeypatch.setattr(
        runner,
        "build_ocr_location_index",
        lambda text: SimpleNamespace(markdown_text=text),
    )
    monkeypatch.setattr(runner, "locate_ocr_content", locator)

    replay = runner._PaperReplay(  # type: ignore[attr-defined]
        SimpleNamespace(
            statements=tex_statements,
            statement_display_projections=projections,
        ),
        llm_rows,
        {index: None for index in range(4)},
        reconciliation,
        markdown,
        (),
        (),
    )
    seeds = tuple(
        runner._SeedRelation(  # type: ignore[attr-defined]
            "paper-a",
            index,
            index,
            "selected_identity",
            ("production_statement_link",),
        )
        for index in range(4)
    )

    prepared = runner._prepare_paper(replay, seeds)  # type: ignore[attr-defined]
    cases = tuple(
        runner._case_for_seed(  # type: ignore[attr-defined]
            seed, prepared, split="development"
        )
        for seed in seeds
    )
    expected = tuple(ProductionRepairEvidence.from_decision(row) for row in repairs)

    assert tuple(case.production_repair for case in cases) == expected
    assert tuple(row.action for row in expected) == (
        "keep",
        "replace_from_ocr",
        "replace_from_tex",
        "replace_from_tex",
    )
    assert tuple(row.body_source for row in expected) == ("llm", "ocr", "tex", "tex")
    assert tuple(row.tex_projection_status for row in expected) == (
        None,
        None,
        "rendered",
        "best_effort",
    )


def test_reviewed_different_identity_is_an_explicit_negative(tmp_path: Path) -> None:
    disagreements = tmp_path / "disagreements.csv"
    disagreements.write_text(
        "case_id,paper_id,gold_index,containment_candidate_index\ncase-a,paper-a,3,5\n",
        encoding="utf-8",
    )
    reviews = tmp_path / "reviews.csv"
    reviews.write_text(
        "case_id,containment_identity\ncase-a,DIFFERENT_IDENTITY\n",
        encoding="utf-8",
    )
    assert (
        _identity_negative_seeds(
            disagreements_path=disagreements, reviews_path=reviews
        )[0].cohort
        == "different_identity_negative"
    )


def test_tex_review_inventory_never_promotes_retained_only_authority() -> None:
    def row(case_id: str, *, selected: bool, action: str) -> SimpleNamespace:
        source = "tex" if action == "replace_from_tex" else "llm"
        return SimpleNamespace(
            case_id=case_id,
            paper_id="paper-a",
            split="development",
            tex_id=f"tex-{case_id}",
            llm_stable_id=f"part.json#{case_id}",
            selection_sources=("production_statement_link",) if selected else (),
            identity_selected=selected,
            locator_reason="completeness_gate",
            best_rejected_ocr=SimpleNamespace(body="partial OCR"),
            projection_status="rendered",
            projected_tex_body="complete TeX body",
            llm_body="partial LLM body",
            production_repair=ProductionRepairEvidence(
                action,  # type: ignore[arg-type]
                "fixture",
                source,  # type: ignore[arg-type]
                "a" * 64 if source == "tex" else None,
                "rendered" if source == "tex" else None,
                "f" * 64,
            ),
        )

    payload = runner._tex_review_inventory(  # type: ignore[attr-defined]
        (
            row("selected-proposal", selected=True, action="replace_from_tex"),
            row("selected-keep", selected=True, action="keep"),
            row("retained-proposal", selected=False, action="replace_from_tex"),
        )
    )
    rows = {item["case_id"]: item for item in payload["rows"]}
    assert rows["selected-proposal"]["eligible_tex_cohort"] is True
    assert rows["retained-proposal"]["eligible_tex_cohort"] is False
    assert rows["retained-proposal"]["exclusion_reasons"] == [
        "identity_not_independently_selected"
    ]


def test_main_records_stable_module_in_default_reproduction_command(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    captured: dict[str, object] = {}
    monkeypatch.setattr(
        runner,
        "run_evaluation",
        lambda **kwargs: captured.update(kwargs),
    )
    common = tmp_path / "input"
    assert (
        runner.main(
            [
                "--input-manifest",
                str(common / "manifest.json"),
                "--repository-root",
                str(common),
                "--data-root",
                str(common / "data"),
                "--processed-data-root",
                str(common / "processed-data"),
                "--processed-output-root",
                str(common / "processed-output"),
                "--development-labels-csv",
                str(common / "development.csv"),
                "--confirmation-labels-csv",
                str(common / "confirmation.csv"),
                "--output-dir",
                str(tmp_path / "output"),
                "--run-id",
                "fixture-run",
                "--code-version",
                "fixture-version",
            ]
        )
        == 0
    )
    command = str(captured["reproduction_command"])
    assert f"-m {runner.RUNNER_MODULE}" in command
    assert "-m __main__" not in command


def test_checked_in_recipe_uses_selected_identity_vocabulary() -> None:
    recipe = _load_recipe(FIXTURE_MANIFEST)
    assert recipe["schema_version"] == INPUT_SCHEMA_VERSION
    assert recipe["selected_identity_expected_count"] == 21152
    assert "strict_rank_one_expected_count" not in recipe
    assert "positive_enriched_cases" in recipe
    assert [
        (row["paper_id"], row["tex_index"], row["llm_index"])
        for row in recipe["positive_enriched_cases"]
    ] == [
        ("2012.40083", 12, 28),
        ("2012.40087", 20, 24),
        ("2012.40067", 46, 50),
        ("2012.40016", 35, 53),
        ("2012.40070", 0, 0),
        ("2012.40061", 1, 4),
        ("2012.40025", 11, 17),
        ("2012.40024", 4, 4),
        ("2012.40065", 1, 1),
        ("2012.40065", 2, 2),
        ("2012.40065", 3, 3),
        ("2012.40063", 0, 2),
        ("2012.40063", 3, 5),
    ]


def test_recipe_rejects_unowned_vocabulary(tmp_path: Path) -> None:
    payload = json.loads(FIXTURE_MANIFEST.read_text())
    payload["legacy_profile"] = True
    path = tmp_path / "recipe.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="invalid vocabulary"):
        _load_recipe(path)


def test_label_source_requires_paper_id_and_returns_unique_papers(
    tmp_path: Path,
) -> None:
    labels = tmp_path / "labels.csv"
    labels.write_text("paper_id,label\npaper-a,yes\npaper-a,no\n", encoding="utf-8")
    assert _paper_ids_from_labels(labels) == {"paper-a"}
    invalid = tmp_path / "invalid.csv"
    invalid.write_text("id,label\npaper-a,yes\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must contain paper_id"):
        _paper_ids_from_labels(invalid)
