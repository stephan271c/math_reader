from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import partial
import json
from pathlib import Path
from threading import Event
from typing import Any

import app.ingestion.tex_source as app_tex_source
import pytest
from doc_processing.research_pipeline.s02_tex_extract.legacy_serialization import (
    LegacyPayload,
    legacy_payload_from_result,
)
from doc_processing.tex_source import (
    AuxCompilationResult,
    AuxCompilationSummary,
    AuxProcessOutcome,
    compile_aux,
    extract_tex_directory,
)


FIXTURE_ROOT = (
    Path(__file__).resolve().parents[2]
    / "fixtures"
    / "tex_aux_historical_postures"
    / "bibliography-fallback"
)
PAPER_ID = "synthetic-bibliography-fallback"
_FALLBACK_AUX = (
    rb"\relax"
    b"\n"
    rb"\newlabel{fig:synthetic-grid}{{}{1}}"
    b"\n"
    rb"\bibcite{ATLAS}{ATLAS}"
    b"\n"
    rb"\bibcite{BEACON}{BEACON}"
)


class _BibliographyFallbackRunner:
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
        del (
            environment,
            timeout_seconds,
            termination_grace_seconds,
            max_output_bytes,
            cancellation_event,
        )
        call = (args[0], args[-1])
        self.calls.append(call)
        if call[0] == "pdflatex" and len(self.calls) == 1:
            return AuxProcessOutcome(
                return_code=1,
                timed_out=False,
                diagnostic="synthetic pdfLaTeX incompatibility",
            )
        if call[0] == "lualatex" and len(self.calls) == 2:
            (cwd / Path(call[1]).with_suffix(".aux").name).write_bytes(_FALLBACK_AUX)
            return AuxProcessOutcome(return_code=0, timed_out=False)
        raise AssertionError(f"unexpected AUX compiler attempt: {call!r}")


def _aux_posture(summary: AuxCompilationSummary) -> dict[str, object]:
    return {
        "available": summary.available,
        "engine": summary.engine,
        "attempts": summary.attempts,
        "had_errors": summary.had_errors,
    }


def _bibliography_target(
    payload: LegacyPayload,
    key: str,
) -> dict[str, Any]:
    [statement] = payload["statements"]
    reference = next(
        item for item in statement["references"] if item["raw"] == rf"\cite{{{key}}}"
    )
    assert reference["target_collection"] == "ref_objects"
    target_index = reference["target_index"]
    assert type(target_index) is int
    target = payload["ref_objects"][target_index]
    assert target["index"] == target_index
    assert target["object_type"] == "bibliography"
    return target


def test_lualatex_fallback_survives_direct_archive_and_legacy_boundaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    direct_runner = _BibliographyFallbackRunner()
    direct = extract_tex_directory(
        FIXTURE_ROOT / "source",
        aux_compiler=partial(compile_aux, runner=direct_runner),
    )

    archive_runner = _BibliographyFallbackRunner()

    def deterministic_archive_compile(
        source_root: Path,
        *,
        timeout_seconds: float,
        cancellation_event: Event | None,
    ) -> AuxCompilationResult:
        return compile_aux(
            source_root,
            timeout_seconds=timeout_seconds,
            cancellation_event=cancellation_event,
            runner=archive_runner,
        )

    monkeypatch.setattr(
        app_tex_source,
        "compile_aux",
        deterministic_archive_compile,
    )
    archived = app_tex_source._extract_source_archive(
        (FIXTURE_ROOT / "synthetic-lualatex-fallback-source.tar.gz").read_bytes(),
        aux_compilation_enabled=True,
        aux_timeout_seconds=45.0,
    )

    expected_calls = [
        ("pdflatex", "synthetic-lualatex-fallback.tex"),
        ("lualatex", "synthetic-lualatex-fallback.tex"),
    ]
    assert direct_runner.calls == archive_runner.calls == expected_calls
    expected_posture = json.loads(
        (FIXTURE_ROOT / "expected.json").read_text(encoding="utf-8")
    )
    for result in (direct, archived):
        assert _aux_posture(AuxCompilationSummary.from_result(result.aux)) == (
            expected_posture
        )
        assert result.aux.label_to_display_number == {}
        assert result.aux.label_mapping_evidence == {}
        assert result.aux.bibliography_key_to_marker == {
            "ATLAS": "ATLAS",
            "BEACON": "BEACON",
        }
    assert direct.statements == archived.statements
    assert direct.reference_mentions == archived.reference_mentions
    assert direct.reference_targets == archived.reference_targets

    direct_legacy = legacy_payload_from_result(direct, paper_id=PAPER_ID)
    archived_legacy = legacy_payload_from_result(archived, paper_id=PAPER_ID)
    expected_legacy = json.loads(
        (FIXTURE_ROOT / "expected_legacy.json").read_text(encoding="utf-8")
    )
    assert direct_legacy == archived_legacy == expected_legacy

    for payload in (direct_legacy, archived_legacy):
        atlas = _bibliography_target(payload, "ATLAS")
        beacon = _bibliography_target(payload, "BEACON")
        assert (atlas["bib_key"], atlas["citation_marker"]) == ("ATLAS", "ATLAS")
        assert (beacon["bib_key"], beacon["citation_marker"]) == (
            "BEACON",
            "BEACON",
        )
        assert atlas is payload["ref_objects"][0]
        assert beacon is payload["ref_objects"][1]
