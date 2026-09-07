from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import partial
from pathlib import Path
from threading import Event
from typing import Any

import app.ingestion.tex_source as app_tex_source
from doc_processing.research_pipeline.s02_tex_extract.legacy_serialization import (
    LegacyPayload,
    legacy_payload_from_result,
)
from doc_processing.tex_source import (
    AuxProcessOutcome,
    compile_aux,
    extract_tex_directory,
)
from doc_processing.tex_source.compiler_execution import (
    TexEngine,
    TexExecutionQuery,
    TexSynctexArtifact,
    TexSynctexCompilationOutcome,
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
        return self._run(args[0], args[-1], cwd)

    def _run(self, engine: str, target: str, cwd: Path) -> AuxProcessOutcome:
        call = (engine, target)
        self.calls.append(call)
        if call[0] == "pdflatex" and len(self.calls) == 1:
            return AuxProcessOutcome(
                return_code=1,
                timed_out=False,
                diagnostic="synthetic pdfLaTeX incompatibility",
            )
        if call[0] == "lualatex" and len(self.calls) == 2:
            (cwd / Path(call[1]).with_suffix(".aux").name).write_bytes(_FALLBACK_AUX)
            (cwd / Path(call[1]).with_suffix(".fls").name).write_text(
                f"PWD {cwd}\nINPUT {call[1]}\n",
                encoding="utf-8",
            )
            return AuxProcessOutcome(return_code=0, timed_out=False)
        raise AssertionError(f"unexpected AUX compiler attempt: {call!r}")


class _BibliographyFallbackBackend:
    def __init__(self) -> None:
        self.runner = _BibliographyFallbackRunner()
        self.synctex_engines: list[TexEngine] = []

    def run_aux(
        self,
        *,
        source_workspace: Path,
        target_member: str,
        engine: TexEngine,
        timeout_seconds: float,
        cancellation_event: Event | None,
    ) -> AuxProcessOutcome:
        assert timeout_seconds > 0
        assert cancellation_event is None
        return self.runner._run(engine, target_member, source_workspace)

    def compile_synctex(
        self,
        *,
        source_workspace: Path,
        target_member: str,
        engine: TexEngine,
        timeout_seconds: float,
        cancellation_event: Event | None,
    ) -> TexSynctexCompilationOutcome:
        self.synctex_engines.append(engine)
        # AUX citation recovery must survive an unavailable PDF/SyncTeX pass.
        return TexSynctexCompilationOutcome(
            process=AuxProcessOutcome(return_code=1, timed_out=False),
        )

    def query_synctex(
        self,
        *,
        artifact: TexSynctexArtifact,
        queries: Sequence[TexExecutionQuery],
        timeout_seconds: float,
        cancellation_event: Event | None,
    ) -> Mapping[str, str]:
        raise AssertionError("failed SyncTeX compilation cannot be queried")

    def release_synctex(self, artifact: TexSynctexArtifact) -> None:
        raise AssertionError("failed SyncTeX compilation retained no artifact")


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


def test_lualatex_fallback_survives_direct_archive_and_legacy_boundaries() -> None:
    direct_runner = _BibliographyFallbackRunner()
    direct = extract_tex_directory(
        FIXTURE_ROOT / "source",
        aux_compiler=partial(compile_aux, runner=direct_runner),
    )

    direct_backend = _BibliographyFallbackBackend()
    typed_direct = extract_tex_directory(
        FIXTURE_ROOT / "source",
        compiler_session_enabled=True,
        execution_backend=direct_backend,
    )
    archive_backend = _BibliographyFallbackBackend()
    archived = app_tex_source._extract_source_archive(
        (FIXTURE_ROOT / "synthetic-lualatex-fallback-source.tar.gz").read_bytes(),
        aux_compilation_enabled=True,
        aux_timeout_seconds=45.0,
        execution_backend=archive_backend,
    )

    expected_calls = [
        ("pdflatex", "synthetic-lualatex-fallback.tex"),
        ("lualatex", "synthetic-lualatex-fallback.tex"),
    ]
    assert (
        direct_runner.calls
        == direct_backend.runner.calls
        == archive_backend.runner.calls
        == expected_calls
    )
    assert direct_backend.synctex_engines == archive_backend.synctex_engines
    assert direct_backend.synctex_engines
    for result in (direct, typed_direct, archived):
        assert result.compilation.label_to_display_number == {}
        assert result.compilation.bibliography_key_to_marker == {
            "ATLAS": "ATLAS",
            "BEACON": "BEACON",
        }
    assert direct.statements == typed_direct.statements == archived.statements
    assert (
        direct.reference_mentions
        == typed_direct.reference_mentions
        == archived.reference_mentions
    )
    assert (
        direct.reference_targets
        == typed_direct.reference_targets
        == archived.reference_targets
    )
    assert direct.compilation == typed_direct.compilation == archived.compilation
    assert direct.selected_root == typed_direct.selected_root == archived.selected_root
    assert (
        direct.reachable_files
        == typed_direct.reachable_files
        == archived.reachable_files
    )

    direct_legacy = legacy_payload_from_result(direct, paper_id=PAPER_ID)
    archived_legacy = legacy_payload_from_result(archived, paper_id=PAPER_ID)
    assert (
        direct_legacy
        == legacy_payload_from_result(typed_direct, paper_id=PAPER_ID)
        == archived_legacy
    )
    assert direct_legacy["aux_compile"] == {
        "available": True,
        "engine": None,
        "attempts": 1,
        "had_errors": False,
    }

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
