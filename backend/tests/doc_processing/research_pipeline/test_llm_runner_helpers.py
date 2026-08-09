from __future__ import annotations

import hashlib
import logging
import signal
from pathlib import Path

import pytest

from doc_processing.research_pipeline.s04_llm_inference import shutdown as llm_shutdown
from doc_processing.research_pipeline.s04_llm_inference import runner_helpers
from doc_processing.research_pipeline.s04_llm_inference.runner_helpers import (
    atomic_write_json,
    collect_source_part_files,
    collect_unique_paths,
    find_split_files,
    partition_existing_outputs,
    publish_resumable_json,
    print_dry_run_report,
    resumable_json_is_complete,
    setup_runner_signal_handlers,
)


def test_collect_unique_paths_dedupes_overlapping_roots(tmp_path: Path) -> None:
    split_dir = tmp_path / "paper" / "split"
    split_dir.mkdir(parents=True)
    part_2 = split_dir / "2012.34567_part_002.md"
    part_1 = split_dir / "2012.34567_part_001.md"
    part_2.write_text("two", encoding="utf-8")
    part_1.write_text("one", encoding="utf-8")

    def find_markdown(path: Path):
        if path.is_file() and path.suffix == ".md":
            yield path
            return
        yield from path.rglob("*.md")

    collected = collect_unique_paths([tmp_path, part_1, split_dir], find_markdown)

    assert collected == [part_1, part_2]


def test_setup_runner_signal_handlers_installs_handlers_and_resets_state(
    monkeypatch,
) -> None:
    installed: dict[int, object] = {}

    def fake_signal(signum: int, handler: object) -> None:
        installed[signum] = handler

    monkeypatch.setattr(signal, "signal", fake_signal)

    try:
        llm_shutdown.reset_shutdown_requested()
        assert not llm_shutdown.is_shutdown_requested()

        setup_runner_signal_handlers(logging.getLogger(__name__))

        assert set(installed) == {signal.SIGINT, signal.SIGTERM}
        assert not llm_shutdown.is_shutdown_requested()

        installed[signal.SIGINT](signal.SIGINT, None)
        assert llm_shutdown.is_shutdown_requested()

        setup_runner_signal_handlers(logging.getLogger(__name__))
        assert not llm_shutdown.is_shutdown_requested()
    finally:
        llm_shutdown.reset_shutdown_requested()


def test_collect_unique_paths_discovers_split_files_from_explicit_and_recursive_inputs(
    tmp_path: Path,
) -> None:
    split_dir = tmp_path / "paper" / "split"
    split_dir.mkdir(parents=True)
    split_file = split_dir / "2012.34567_part_001.md"
    split_file.write_text("split", encoding="utf-8")
    rejected = split_dir / "2012.34567_full.md"
    rejected.write_text("full", encoding="utf-8")

    assert collect_unique_paths([tmp_path], find_split_files) == [split_file]
    assert collect_unique_paths([split_file], find_split_files) == [split_file]
    assert collect_unique_paths([rejected], find_split_files) == []


def test_collect_source_part_files_discovers_supported_inputs(
    tmp_path: Path,
) -> None:
    model_dir = (
        tmp_path / "processed_output" / "1-100" / "2012.34567" / "llm_output" / "GLM-5"
    )
    model_dir.mkdir(parents=True)
    part_file = model_dir / "2012.34567_part_001.json"
    part_file.write_text("{}", encoding="utf-8")
    llm_output_dir = model_dir.parent
    paper_dir = llm_output_dir.parent

    expected = [part_file]
    assert collect_source_part_files([tmp_path], "GLM-5") == expected
    assert collect_source_part_files([paper_dir], "GLM-5") == expected
    assert collect_source_part_files([llm_output_dir], "GLM-5") == expected
    assert collect_source_part_files([model_dir], "GLM-5") == expected
    assert collect_source_part_files([part_file], "GLM-5") == expected


def test_collect_source_part_files_rejects_audit_and_report_json(
    tmp_path: Path,
) -> None:
    model_dir = tmp_path / "paper" / "llm_output" / "GLM-5"
    audit_dir = tmp_path / "paper" / "llm_output" / "reference-audit-GLM-5"
    model_dir.mkdir(parents=True)
    audit_dir.mkdir(parents=True)
    part_file = model_dir / "2012.34567_part_001.json"
    audit_file = audit_dir / "2012.34567_part_001.reference_audit.json"
    report_file = model_dir / "verification_report.json"
    part_file.write_text("{}", encoding="utf-8")
    audit_file.write_text("{}", encoding="utf-8")
    report_file.write_text("{}", encoding="utf-8")

    assert collect_source_part_files([tmp_path], "GLM-5") == [part_file]


def test_partition_existing_outputs_skips_only_validated_outputs_and_supports_force(
    tmp_path: Path,
) -> None:
    source_1 = tmp_path / "a.md"
    source_2 = tmp_path / "b.md"
    source_1.write_text("a", encoding="utf-8")
    source_2.write_text("b", encoding="utf-8")
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    (output_dir / "a.json").write_text("{}", encoding="utf-8")

    def output_for(source: Path) -> Path:
        return output_dir / f"{source.stem}.json"

    jobs, skipped = partition_existing_outputs(
        [source_1, source_2],
        output_for,
        skip_existing=True,
        is_complete=lambda _source, output: (
            output.is_file() and output.read_text(encoding="utf-8") == "complete"
        ),
        logger=logging.getLogger(__name__),
        skip_log_message="Skipping: %s",
    )

    assert skipped == 0
    assert jobs == [
        (1, source_1, output_dir / "a.json"),
        (2, source_2, output_dir / "b.json"),
    ]

    (output_dir / "a.json").write_text("complete", encoding="utf-8")
    jobs, skipped = partition_existing_outputs(
        [source_1, source_2],
        output_for,
        skip_existing=True,
        is_complete=lambda _source, output: (
            output.is_file() and output.read_text(encoding="utf-8") == "complete"
        ),
        logger=logging.getLogger(__name__),
        skip_log_message="Skipping: %s",
    )
    assert skipped == 1
    assert jobs == [(2, source_2, output_dir / "b.json")]

    forced_jobs, forced_skipped = partition_existing_outputs(
        [source_1, source_2],
        output_for,
        skip_existing=False,
        is_complete=lambda _source, _output: True,
        logger=logging.getLogger(__name__),
        skip_log_message="Skipping: %s",
    )

    assert forced_skipped == 0
    assert forced_jobs == [
        (1, source_1, output_dir / "a.json"),
        (2, source_2, output_dir / "b.json"),
    ]


def test_atomic_write_json_preserves_old_output_and_cleans_temp_on_interruption(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "artifact.json"
    output.write_text('{"old":true}', encoding="utf-8")

    def interrupt_replace(source: Path, destination: Path) -> None:
        assert source.parent == destination.parent == tmp_path
        raise OSError("interrupted publication")

    monkeypatch.setattr(runner_helpers.os, "replace", interrupt_replace)

    with pytest.raises(OSError, match="interrupted publication"):
        atomic_write_json(output, {"new": True})

    assert output.read_text(encoding="utf-8") == '{"old":true}'
    assert list(tmp_path.iterdir()) == [output]


def test_interrupted_manifest_publication_does_not_leave_complete_artifact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source.md"
    output = tmp_path / "artifact.json"
    source.write_text("source", encoding="utf-8")
    identity = {"model": "model-a"}
    publish_resumable_json(
        output,
        {"generation": 1},
        source_path=source,
        source_sha256=hashlib.sha256(b"source").hexdigest(),
        identity=identity,
    )

    real_replace = runner_helpers.os.replace
    replacement_count = 0

    def interrupt_manifest_replace(source_path: Path, destination: Path) -> None:
        nonlocal replacement_count
        replacement_count += 1
        if replacement_count == 2:
            raise OSError("manifest publication interrupted")
        real_replace(source_path, destination)

    monkeypatch.setattr(runner_helpers.os, "replace", interrupt_manifest_replace)

    with pytest.raises(OSError, match="manifest publication interrupted"):
        publish_resumable_json(
            output,
            {"generation": 2},
            source_path=source,
            source_sha256=hashlib.sha256(b"source").hexdigest(),
            identity=identity,
        )

    assert not resumable_json_is_complete(
        source,
        output,
        identity=identity,
        validate_payload=lambda payload: isinstance(payload, dict),
    )
    assert not list(tmp_path.glob("*.tmp"))


def test_print_dry_run_report_limits_preview_and_reports_overflow(capsys) -> None:
    print_dry_run_report(
        ["Total files found: 22", "Would process: 22"],
        list(range(22)),
        preview_formatter=lambda idx: f"  [{idx}] item-{idx}",
    )

    captured = capsys.readouterr()
    assert captured.out.startswith("\n=== DRY RUN ===\n")
    assert "Total files found: 22\n" in captured.out
    assert "  [19] item-19\n" in captured.out
    assert "  [20] item-20\n" not in captured.out
    assert "  ... and 2 more\n" in captured.out
