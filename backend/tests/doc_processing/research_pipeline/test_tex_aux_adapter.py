from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from functools import partial
import hashlib
import io
import json
from pathlib import Path
import shutil
import tarfile
from threading import Event
from typing import Any

import pytest

from app.ingestion import tex_source as app_tex_source
from doc_processing.research_pipeline.s02_tex_extract import (
    extract_statements_from_tex as research_module,
)
from doc_processing.research_pipeline.s06_analysis.evaluate_reconciliation_corpus import (
    _legacy_tex_result,
)
from doc_processing.tex_source import (
    AuxCompilationResult,
    AuxCompilationSummary,
    AuxProcessOutcome,
    TexExtractionResult,
    compile_aux,
    extract_tex_directory,
    materialize_source_archive,
)
from doc_processing.research_pipeline.s02_tex_extract.legacy_serialization import (
    legacy_payload_from_result,
)


def _typed_result(aux: AuxCompilationResult | None = None) -> TexExtractionResult:
    return TexExtractionResult(
        schema_version=1,
        status="available",
        selected_root="main.tex",
        reachable_files=("main.tex",),
        alternative_roots=(),
        source_tree_hash="source-tree-hash",
        statements=(),
        proof_candidates=(),
        reference_mentions=(),
        reference_targets=(),
        aux=aux or AuxCompilationResult(status="unavailable"),
    )


@pytest.mark.parametrize(
    ("aux", "expected"),
    [
        (
            AuxCompilationResult(
                status="unavailable", metadata={"engine": "incidental"}
            ),
            {
                "available": False,
                "engine": None,
                "attempts": 0,
                "had_errors": False,
            },
        ),
        (
            AuxCompilationResult(
                status="failed",
                attempt_count=2,
                had_errors=True,
            ),
            {
                "available": False,
                "engine": None,
                "attempts": 2,
                "had_errors": True,
            },
        ),
        (
            AuxCompilationResult(
                status="timed_out",
                attempt_count=1,
                had_errors=True,
            ),
            {
                "available": False,
                "engine": None,
                "attempts": 1,
                "had_errors": True,
            },
        ),
        (
            AuxCompilationResult(
                status="available",
                attempt_count=2,
                engine="lualatex",
                bibliography_key_to_marker={"key": "1"},
                had_errors=True,
            ),
            {
                "available": True,
                "engine": "lualatex",
                "attempts": 2,
                "had_errors": True,
            },
        ),
        (
            AuxCompilationResult(
                status="available",
                attempt_count=1,
                engine="pdflatex",
                label_to_display_number={"thm": "1"},
            ),
            {
                "available": True,
                "engine": "pdflatex",
                "attempts": 1,
                "had_errors": False,
            },
        ),
    ],
)
def test_legacy_aux_projection_uses_explicit_semantic_attempt_state(
    aux: AuxCompilationResult, expected: dict[str, object]
) -> None:
    payload = legacy_payload_from_result(_typed_result(aux), paper_id="paper")

    assert payload["aux_compile"] == expected


def test_live_aux_result_projects_through_typed_historical_summary() -> None:
    live = AuxCompilationResult(
        status="available",
        attempt_count=2,
        engine="lualatex",
        bibliography_key_to_marker={"CP": "CP"},
        had_errors=True,
    )

    summary = AuxCompilationSummary.from_result(live)
    payload = legacy_payload_from_result(
        _typed_result(live),
        paper_id="paper",
        aux_summary=summary,
    )

    assert summary == AuxCompilationSummary(
        available=True,
        engine="lualatex",
        attempts=2,
        had_errors=True,
    )
    assert payload["aux_compile"] == {
        "available": True,
        "engine": "lualatex",
        "attempts": 2,
        "had_errors": True,
    }


@pytest.mark.parametrize(
    ("summary", "expected_status"),
    [
        (AuxCompilationSummary(), "unavailable"),
        (
            AuxCompilationSummary(attempts=2, had_errors=True),
            "failed",
        ),
        (
            AuxCompilationSummary(
                available=True,
                engine="lualatex",
                attempts=2,
                had_errors=True,
            ),
            "available",
        ),
    ],
)
def test_historical_aux_summary_projects_reporting_status_without_losing_posture(
    summary: AuxCompilationSummary,
    expected_status: str,
) -> None:
    assert summary.historical_status == expected_status
    if summary.available:
        assert summary.engine == "lualatex"
        assert summary.attempts == 2
        assert summary.had_errors is True


@pytest.mark.parametrize(
    "summary",
    [
        {"available": False, "engine": None, "attempts": 0, "had_errors": False},
        {
            "available": True,
            "engine": "pdflatex",
            "attempts": 1,
            "had_errors": False,
        },
        {
            "available": True,
            "engine": "pdflatex",
            "attempts": 1,
            "had_errors": True,
        },
        {"available": False, "engine": None, "attempts": 2, "had_errors": True},
        {"available": False, "engine": None, "attempts": 6, "had_errors": True},
        {
            "available": True,
            "engine": "lualatex",
            "attempts": 2,
            "had_errors": True,
        },
        {
            "available": True,
            "engine": "pdflatex",
            "attempts": 3,
            "had_errors": True,
        },
        {"available": True, "engine": None, "attempts": 6, "had_errors": True},
    ],
)
def test_historical_aux_summary_round_trips_every_representable_posture(
    summary: dict[str, object],
) -> None:
    loaded = _legacy_tex_result(
        {
            "paper_id": "paper",
            "source_files_rel": ["main.tex"],
            "statements": [],
            "aux_compile": summary,
        }
    )

    projected = legacy_payload_from_result(
        loaded.result,
        paper_id="paper",
        aux_summary=loaded.aux_summary,
    )

    assert projected["aux_compile"] == summary
    assert loaded.result.aux == AuxCompilationResult()
    assert {
        "available": loaded.aux_summary.available,
        "engine": loaded.aux_summary.engine,
        "attempts": loaded.aux_summary.attempts,
        "had_errors": loaded.aux_summary.had_errors,
    } == summary


def test_historical_loading_does_not_infer_aux_posture_from_metadata() -> None:
    loaded = _legacy_tex_result(
        {
            "paper_id": "paper",
            "source_files_rel": ["main.tex"],
            "statements": [],
            "metadata": {
                "available": True,
                "engine": "pdflatex",
                "attempts": 6,
                "had_errors": True,
            },
        }
    )

    assert loaded.result.aux == AuxCompilationResult()
    assert loaded.aux_summary == AuxCompilationSummary()


def test_research_workflow_binds_canonical_aux_compiler_and_writes_json(
    tmp_path: Path,
    monkeypatch,
) -> None:
    paper_id = "2012.40012"
    paper_dir = tmp_path / "1-100" / paper_id
    source_dir = paper_dir / f"{paper_id}_source"
    source_dir.mkdir(parents=True)
    (source_dir / "main.tex").write_text("source", encoding="utf-8")

    monkeypatch.setattr(
        research_module,
        "extract_source",
        lambda candidate_dir, candidate_id: source_dir,
    )
    canonical_calls: list[tuple[Path, float]] = []

    def fake_canonical_compile(
        source_root: Path,
        *,
        timeout_seconds: float,
    ) -> AuxCompilationResult:
        canonical_calls.append((source_root, timeout_seconds))
        return AuxCompilationResult(status="unavailable")

    monkeypatch.setattr(research_module, "compile_aux_source", fake_canonical_compile)

    def fake_extract(source_root, *, aux_compiler, reference_policy):
        assert source_root == source_dir
        assert reference_policy is not None
        assert aux_compiler(source_root).status == "unavailable"
        return _typed_result()

    monkeypatch.setattr(research_module, "extract_tex_directory", fake_extract)
    monkeypatch.setattr(
        research_module,
        "legacy_payload_from_result",
        lambda result, *, paper_id: {"paper_id": paper_id, "statements": []},
    )

    result = research_module.process_paper(
        paper_id,
        tmp_path,
        aux_timeout_seconds=9.5,
    )

    assert result == {"paper_id": paper_id, "statements": []}
    assert canonical_calls == [(source_dir, 9.5)]
    assert json.loads((paper_dir / "statements.json").read_text()) == result


class _SyntheticEmptyNumberRunner:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def __call__(
        self,
        *,
        args: Sequence[str],
        cwd: Path,
        environment: Mapping[str, str],
        timeout_seconds: float,
        termination_grace_seconds: float,
        max_output_bytes: int,
        cancellation_event: Event | None,
    ) -> AuxProcessOutcome:
        del environment, timeout_seconds, termination_grace_seconds
        del max_output_bytes, cancellation_event
        self.calls.append((args[0], args[-1]))
        if len(self.calls) == 1:
            return AuxProcessOutcome(return_code=1, timed_out=False)
        (cwd / "synthetic-lualatex-fallback.aux").write_bytes(
            rb"\newlabel{fig:synthetic-grid}{{}{1}{}{}{}}"
            b"\n"
            rb"\bibcite{ATLAS}{ATLAS}"
            b"\n"
            rb"\bibcite{BEACON}{BEACON}"
        )
        return AuxProcessOutcome(return_code=0, timed_out=False)


class _HistoricalPostureRunner:
    def __init__(self, *, success_attempt: int | None) -> None:
        self.success_attempt = success_attempt
        self.calls: list[tuple[str, str]] = []

    def __call__(
        self,
        *,
        args: Sequence[str],
        cwd: Path,
        environment: Mapping[str, str],
        timeout_seconds: float,
        termination_grace_seconds: float,
        max_output_bytes: int,
        cancellation_event: Event | None,
    ) -> AuxProcessOutcome:
        del environment, timeout_seconds, termination_grace_seconds
        del max_output_bytes, cancellation_event
        self.calls.append((args[0], args[-1]))
        if len(self.calls) != self.success_attempt:
            return AuxProcessOutcome(return_code=1, timed_out=False)
        (cwd / "posture.aux").write_bytes(rb"\newlabel{posture}{{1}{1}}")
        return AuxProcessOutcome(return_code=0, timed_out=False)


def _tar_source(source_root: Path) -> bytes:
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w") as archive:
        for path in sorted(source_root.rglob("*")):
            if path.is_file():
                archive.add(path, arcname=path.relative_to(source_root).as_posix())
    return output.getvalue()


def _assert_critical_bibliography_linkage(
    *,
    statement: Mapping[str, Any],
    ref_objects: list[dict[str, Any]],
    expected_statement: Mapping[str, Any],
    expected_ref_objects: list[dict[str, Any]],
) -> None:
    """Assert citation key -> target index -> exact bibliography object."""

    critical_keys = ("ATLAS", "BEACON")
    expected_objects_by_key = {
        target["bib_key"]: target
        for target in expected_ref_objects
        if target.get("bib_key") in critical_keys
    }
    assert set(expected_objects_by_key) == set(critical_keys)

    for key in critical_keys:
        matching_objects = [
            target for target in ref_objects if target.get("bib_key") == key
        ]
        assert len(matching_objects) == 1, (
            f"critical bibliography object {key} must occur exactly once; "
            f"found {len(matching_objects)}"
        )

        raw_citation = rf"\cite{{{key}}}"
        matching_references = [
            reference
            for reference in statement["references"]
            if reference.get("raw") == raw_citation
        ]
        assert len(matching_references) == 1, (
            f"critical citation {key} must occur exactly once; "
            f"found {len(matching_references)}"
        )
        reference = matching_references[0]
        target_index = reference.get("target_index")
        assert isinstance(target_index, int) and not isinstance(target_index, bool), (
            f"citation {key} must have one strict target index"
        )
        assert reference.get("target_collection") == "ref_objects", (
            f"citation {key} must target ref_objects"
        )
        assert 0 <= target_index < len(ref_objects), (
            f"citation {key} target index {target_index} is outside ref_objects"
        )

        target = ref_objects[target_index]
        assert target.get("index") == target_index, (
            f"citation {key} target index disagrees with object index"
        )
        assert target.get("object_type") == "bibliography", (
            f"citation {key} targets object type {target.get('object_type')!r}"
        )
        assert target.get("bib_key") == key, (
            f"citation {key} targets bibliography key {target.get('bib_key')!r}"
        )
        assert target == expected_objects_by_key[key]

        expected_reference = next(
            item
            for item in expected_statement["references"]
            if item.get("raw") == raw_citation
        )
        assert reference == expected_reference


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("swapped", "citation ATLAS targets bibliography key"),
        ("alias_atlas", "citation BEACON targets bibliography key"),
        ("alias_beacon", "citation ATLAS targets bibliography key"),
        ("missing", "citation ATLAS must have one strict target index"),
        ("out_of_range", "citation ATLAS target index 99 is outside ref_objects"),
        ("wrong_kind", "citation ATLAS targets object type 'equation'"),
        (
            "duplicate_missing",
            "critical bibliography object ATLAS must occur exactly once",
        ),
    ],
)
def test_critical_bibliography_linkage_oracle_rejects_broken_edges(
    mutation: str,
    message: str,
) -> None:
    fixture_root = (
        Path(__file__).resolve().parents[2]
        / "fixtures"
        / "tex_aux_historical_postures"
        / "bibliography-fallback"
    )
    expected = json.loads(
        (fixture_root / "expected_legacy.json").read_text(encoding="utf-8")
    )
    actual = deepcopy(expected)
    statement = actual["statements"][0]
    references_by_raw = {
        reference["raw"]: reference for reference in statement["references"]
    }
    atlas_reference = references_by_raw[r"\cite{ATLAS}"]
    beacon_reference = references_by_raw[r"\cite{BEACON}"]

    if mutation == "swapped":
        atlas_reference["target_index"], beacon_reference["target_index"] = (
            beacon_reference["target_index"],
            atlas_reference["target_index"],
        )
    elif mutation == "alias_atlas":
        beacon_reference["target_index"] = atlas_reference["target_index"]
    elif mutation == "alias_beacon":
        atlas_reference["target_index"] = beacon_reference["target_index"]
    elif mutation == "missing":
        atlas_reference.pop("target_index")
    elif mutation == "out_of_range":
        atlas_reference["target_index"] = 99
    elif mutation == "wrong_kind":
        actual["ref_objects"][atlas_reference["target_index"]]["object_type"] = (
            "equation"
        )
    elif mutation == "duplicate_missing":
        duplicate_atlas = deepcopy(
            actual["ref_objects"][atlas_reference["target_index"]]
        )
        duplicate_atlas["index"] = beacon_reference["target_index"]
        actual["ref_objects"][beacon_reference["target_index"]] = duplicate_atlas
    else:
        raise AssertionError(f"unknown test mutation {mutation!r}")

    with pytest.raises(AssertionError, match=message):
        _assert_critical_bibliography_linkage(
            statement=statement,
            ref_objects=actual["ref_objects"],
            expected_statement=expected["statements"][0],
            expected_ref_objects=expected["ref_objects"],
        )


def test_bibliography_fallback_uses_synthetic_empty_number_aux_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture_root = (
        Path(__file__).resolve().parents[2]
        / "fixtures"
        / "tex_aux_historical_postures"
        / "bibliography-fallback"
    )
    source_root = fixture_root / "source"
    expected_legacy = json.loads(
        (fixture_root / "expected_legacy.json").read_text(encoding="utf-8")
    )
    direct_runner = _SyntheticEmptyNumberRunner()
    app_runner = _SyntheticEmptyNumberRunner()
    direct = extract_tex_directory(
        source_root,
        aux_compiler=partial(compile_aux, runner=direct_runner),
    )

    def app_compile(source: Path, **kwargs: object) -> AuxCompilationResult:
        return compile_aux(source, runner=app_runner, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(app_tex_source, "compile_aux", app_compile)
    archived = app_tex_source._extract_source_archive(
        _tar_source(source_root),
        aux_compilation_enabled=True,
        aux_timeout_seconds=45.0,
    )

    assert (
        direct_runner.calls
        == app_runner.calls
        == [
            ("pdflatex", "synthetic-lualatex-fallback.tex"),
            ("lualatex", "synthetic-lualatex-fallback.tex"),
        ]
    )
    assert direct.aux.attempt_count == archived.aux.attempt_count == 2
    assert direct.aux.engine == archived.aux.engine == "lualatex"
    assert direct.aux.had_errors is archived.aux.had_errors is True
    assert direct.aux.label_to_display_number == archived.aux.label_to_display_number
    assert direct.aux.label_to_display_number == {}
    assert (
        direct.aux.bibliography_key_to_marker
        == archived.aux.bibliography_key_to_marker
        == {"ATLAS": "ATLAS", "BEACON": "BEACON"}
    )
    direct_legacy = legacy_payload_from_result(
        direct, paper_id="synthetic-bibliography-fallback"
    )
    archived_legacy = legacy_payload_from_result(
        archived, paper_id="synthetic-bibliography-fallback"
    )
    assert direct_legacy == expected_legacy
    assert archived_legacy == expected_legacy


@pytest.mark.skipif(
    shutil.which("pdflatex") is None or shutil.which("lualatex") is None,
    reason="the supported pdflatex/lualatex fallback toolchain is not installed",
)
def test_bibliography_fallback_current_toolchain_and_final_linkage_parity(
    tmp_path: Path,
) -> None:
    fixture_root = (
        Path(__file__).resolve().parents[2]
        / "fixtures"
        / "tex_aux_historical_postures"
        / "bibliography-fallback"
    )
    archive_path = fixture_root / "synthetic-lualatex-fallback-source.tar.gz"
    assert hashlib.sha256(archive_path.read_bytes()).hexdigest() == (
        "e73b875fb636b98da09c34c0c4a92f1495e3f11ae6c4df7dd3812c102f623cb2"
    )
    materialized = materialize_source_archive(archive_path, tmp_path / "source")
    assert materialized.available
    assert materialized.source_root is not None

    result = compile_aux(materialized.source_root, timeout_seconds=45.0)

    assert result.status == "available"
    assert result.attempt_count == 2
    assert result.engine == "lualatex"
    assert result.had_errors is True
    assert result.label_to_display_number["fig:synthetic-grid"] == "1"
    assert {
        key: result.bibliography_key_to_marker[key] for key in ("ATLAS", "BEACON")
    } == {
        "ATLAS": "ATLAS",
        "BEACON": "BEACON",
    }

    extracted = extract_tex_directory(
        materialized.source_root,
        aux_compiler=lambda _source_root: result,
    )
    legacy = legacy_payload_from_result(
        extracted, paper_id="synthetic-bibliography-fallback"
    )
    expected = json.loads(
        (fixture_root / "expected_legacy.json").read_text(encoding="utf-8")
    )
    expected_statement = expected["statements"][0]
    actual_statement = next(
        statement
        for statement in legacy["statements"]
        if statement["statement"] == expected_statement["statement"]
    )
    assert actual_statement["references"] == expected_statement["references"]
    _assert_critical_bibliography_linkage(
        statement=actual_statement,
        ref_objects=legacy["ref_objects"],
        expected_statement=expected_statement,
        expected_ref_objects=expected["ref_objects"],
    )
    actual_critical_objects = [
        target
        for target in legacy["ref_objects"]
        if target.get("bib_key") in {"ATLAS", "BEACON"}
    ]
    assert actual_critical_objects == expected["ref_objects"]


@pytest.mark.parametrize(
    ("fixture_name", "expected_calls"),
    [
        (
            "all-engines-fail",
            [("pdflatex", "main.tex"), ("lualatex", "main.tex")],
        ),
        (
            "three-root-failure",
            [
                ("pdflatex", "a.tex"),
                ("lualatex", "a.tex"),
                ("pdflatex", "b.tex"),
                ("lualatex", "b.tex"),
                ("pdflatex", "c.tex"),
                ("lualatex", "c.tex"),
            ],
        ),
        (
            "second-root-success",
            [
                ("pdflatex", "main.tex"),
                ("lualatex", "main.tex"),
                ("pdflatex", "secondary.tex"),
            ],
        ),
    ],
)
def test_failure_and_second_root_postures_match_across_direct_and_app_paths(
    fixture_name: str,
    expected_calls: list[tuple[str, str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture_root = (
        Path(__file__).resolve().parents[2]
        / "fixtures"
        / "tex_aux_historical_postures"
        / fixture_name
    )
    source_root = fixture_root / "source"
    expected_aux = json.loads(
        (fixture_root / "expected.json").read_text(encoding="utf-8")
    )
    success_attempt = (
        int(expected_aux["attempts"]) if expected_aux["available"] else None
    )
    direct_runner = _HistoricalPostureRunner(success_attempt=success_attempt)
    app_runner = _HistoricalPostureRunner(success_attempt=success_attempt)
    direct = extract_tex_directory(
        source_root,
        aux_compiler=partial(compile_aux, runner=direct_runner),
    )

    def app_compile(source: Path, **kwargs: object) -> AuxCompilationResult:
        return compile_aux(source, runner=app_runner, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(app_tex_source, "compile_aux", app_compile)
    archived = app_tex_source._extract_source_archive(
        _tar_source(source_root),
        aux_compilation_enabled=True,
        aux_timeout_seconds=45.0,
    )

    assert direct_runner.calls == app_runner.calls == expected_calls
    assert direct.aux.label_to_display_number == archived.aux.label_to_display_number
    assert (
        direct.aux.bibliography_key_to_marker == archived.aux.bibliography_key_to_marker
    )
    synthetic_id = f"synthetic-{fixture_name}"
    assert legacy_payload_from_result(direct, paper_id=synthetic_id) == (
        legacy_payload_from_result(archived, paper_id=synthetic_id)
    )
    assert (
        legacy_payload_from_result(direct, paper_id=synthetic_id)["aux_compile"]
        == expected_aux
    )
