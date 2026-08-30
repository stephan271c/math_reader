from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from app.host_tools.spool import HostToolSpool, HostToolSpoolError, is_opaque_job_id


def _spool(tmp_path: Path) -> HostToolSpool:
    return HostToolSpool(tmp_path / "host-tool-jobs")


def test_mineru_input_and_result_are_atomically_published(tmp_path: Path) -> None:
    spool = _spool(tmp_path)
    job = spool.publish_mineru_input(b"%PDF-synthetic")

    assert is_opaque_job_id(job.job_id)
    assert (spool.root / job.job_id / "input" / "source.pdf").read_bytes() == (
        b"%PDF-synthetic"
    )
    assert not list(spool.root.glob(".incoming-*"))
    assert not (spool.root / job.job_id / "result").exists()

    spool.publish_result(
        job.job_id,
        operation="mineru",
        members={
            "source.md": b"bounded markdown",
            "source_content_list_v2.json": b"[]",
        },
    )

    result = spool.read_mineru_result(job.job_id)
    assert result.markdown == b"bounded markdown"
    assert result.content_list == []
    assert not list((spool.root / job.job_id).glob(".result-*"))


@pytest.mark.parametrize(
    ("member", "limit_name"),
    [
        ("source.md", "MAX_MINERU_MARKDOWN_BYTES"),
        ("source_content_list_v2.json", "MAX_MINERU_CONTENT_LIST_BYTES"),
    ],
)
def test_mineru_result_rejects_members_above_their_wire_limit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    member: str,
    limit_name: str,
) -> None:
    spool = _spool(tmp_path)
    job = spool.publish_mineru_input(b"pdf")
    monkeypatch.setattr(f"app.host_tools.spool.{limit_name}", 4)
    members = {
        "source.md": b"markdown",
        "source_content_list_v2.json": b"[]",
    }
    members[member] = b"12345"

    with pytest.raises(HostToolSpoolError, match="member exceeds"):
        spool.publish_result(job.job_id, operation="mineru", members=members)

    assert not (spool.root / job.job_id / "result").exists()


@pytest.mark.parametrize("member", ["../escape.tex", "/tmp/main.tex", r"x\y.tex"])
def test_tex_publication_rejects_unsafe_members(tmp_path: Path, member: str) -> None:
    with pytest.raises(HostToolSpoolError):
        _spool(tmp_path).publish_tex_input({member: b"source"})


def test_result_admission_rejects_symlinks_and_unexpected_members(
    tmp_path: Path,
) -> None:
    spool = _spool(tmp_path)
    job = spool.publish_mineru_input(b"pdf")
    spool.publish_result(
        job.job_id,
        operation="mineru",
        members={
            "source.md": b"markdown",
            "source_content_list_v2.json": b"[]",
        },
    )
    outside = tmp_path / "outside"
    outside.write_bytes(b"secret")
    unexpected = spool.root / job.job_id / "result" / "unexpected"
    unexpected.symlink_to(outside)

    with pytest.raises(HostToolSpoolError, match="symbolic link"):
        spool.read_mineru_result(job.job_id)


def test_result_admission_rejects_hard_links(tmp_path: Path) -> None:
    spool = _spool(tmp_path)
    job = spool.publish_mineru_input(b"pdf")
    spool.publish_result(
        job.job_id,
        operation="mineru",
        members={
            "source.md": b"markdown",
            "source_content_list_v2.json": b"[]",
        },
    )
    markdown = spool.root / job.job_id / "result" / "source.md"
    os.link(markdown, tmp_path / "linked-markdown")

    with pytest.raises(HostToolSpoolError, match="unlinked regular file"):
        spool.read_mineru_result(job.job_id)


def test_result_manifest_cannot_hide_an_extra_regular_file(tmp_path: Path) -> None:
    spool = _spool(tmp_path)
    job = spool.publish_mineru_input(b"pdf")
    spool.publish_result(
        job.job_id,
        operation="mineru",
        members={
            "source.md": b"markdown",
            "source_content_list_v2.json": b"[]",
        },
    )
    (spool.root / job.job_id / "result" / "extra.txt").write_text("extra")

    with pytest.raises(HostToolSpoolError, match="unexpected members"):
        spool.read_mineru_result(job.job_id)


def test_result_manifest_cannot_hide_empty_directories_or_exceed_topology_bound(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spool = _spool(tmp_path)
    job = spool.publish_mineru_input(b"pdf")
    spool.publish_result(
        job.job_id,
        operation="mineru",
        members={
            "source.md": b"markdown",
            "source_content_list_v2.json": b"[]",
        },
    )
    (spool.root / job.job_id / "result" / "empty").mkdir()

    with pytest.raises(HostToolSpoolError, match="unexpected members"):
        spool.read_mineru_result(job.job_id)

    monkeypatch.setattr("app.host_tools.spool.MAX_RESULT_MEMBERS", 4)
    (spool.root / job.job_id / "result" / "another-empty").mkdir()
    with pytest.raises(HostToolSpoolError, match="member limit"):
        spool.inspect_result_tree(job.job_id)


def test_stale_recovery_preserves_active_jobs_and_cleans_abandoned_state(
    tmp_path: Path,
) -> None:
    spool = _spool(tmp_path)
    active = spool.publish_mineru_input(b"active")
    stale = spool.publish_mineru_input(b"stale")
    recent = spool.publish_mineru_input(b"recent")
    staging = spool.root / f".incoming-{stale.job_id}-abandoned"
    staging.mkdir()
    active_work = spool.root / f".work-{active.job_id}-running"
    active_work.mkdir()
    stale_work = spool.root / f".work-{stale.job_id}-abandoned"
    stale_work.mkdir()
    nested_result = spool.root / recent.job_id / ".result-abandoned"
    nested_result.mkdir()
    old = 1_000.0
    for path in (
        spool.root / active.job_id,
        spool.root / stale.job_id,
        staging,
        active_work,
        stale_work,
        nested_result,
    ):
        os.utime(path, (old, old))

    removed = spool.recover_stale_jobs(
        stale_after_seconds=100,
        now=2_000,
        active_job_ids={active.job_id},
    )

    assert removed == (staging.name, stale_work.name, stale.job_id)
    assert (spool.root / active.job_id).is_dir()
    assert active_work.is_dir()
    assert not nested_result.exists()
    assert not (spool.root / stale.job_id).exists()


def test_mineru_manifest_contains_only_fixed_artifact_references(
    tmp_path: Path,
) -> None:
    spool = _spool(tmp_path)
    job = spool.publish_mineru_input(b"pdf")
    spool.publish_result(
        job.job_id,
        operation="mineru",
        members={
            "source.md": b"markdown",
            "source_content_list_v2.json": b"[]",
        },
    )
    manifest = json.loads(
        (spool.root / job.job_id / "result" / "manifest.json").read_bytes()
    )
    assert manifest == {
        "artifacts": [
            "result/source.md",
            "result/source_content_list_v2.json",
        ],
        "operation": "mineru",
        "status": "succeeded",
    }


def test_tex_result_admits_only_exact_typed_artifacts_and_query_ids(
    tmp_path: Path,
) -> None:
    spool = _spool(tmp_path)
    job = spool.publish_tex_input({"main.tex": b"source"})
    result = spool.root / job.job_id / "result"
    (result / "artifacts").mkdir(parents=True)
    (result / "artifacts" / "main.aux").write_bytes(b"aux")
    (result / "artifacts" / "main.fls").write_bytes(b"fls")
    (result / "artifacts" / "main.pdf").write_bytes(b"pdf")
    (result / "artifacts" / "main.synctex").write_bytes(b"synctex")
    (result / "manifest.json").write_text(
        json.dumps(
            {
                "operation": "tex",
                "status": "succeeded",
                "phase": "synctex_compile",
                "target_member": "main.tex",
                "execution_source_root": (f"/private/.work-{job.job_id}-suffix/source"),
                "artifact_id": "d" * 32,
                "return_code": 0,
                "artifacts": [
                    {
                        "kind": "aux",
                        "source_member": "main.aux",
                        "result_member": "result/artifacts/main.aux",
                    },
                    {
                        "kind": "fls",
                        "source_member": "main.fls",
                        "result_member": "result/artifacts/main.fls",
                    },
                    {
                        "kind": "pdf",
                        "source_member": "main.pdf",
                        "result_member": "result/artifacts/main.pdf",
                    },
                    {
                        "kind": "synctex",
                        "source_member": "main.synctex",
                        "result_member": "result/artifacts/main.synctex",
                    },
                ],
                "queries": [],
            }
        ),
        encoding="utf-8",
    )

    admitted = spool.read_tex_result(
        job.job_id,
        phase="synctex_compile",
        target_member="main.tex",
        expected_query_ids=(),
    )

    assert admitted.execution_source_root == (
        f"/private/.work-{job.job_id}-suffix/source"
    )
    assert [
        (item.kind, item.source_member, item.payload) for item in admitted.artifacts
    ] == [
        ("aux", "main.aux", b"aux"),
        ("fls", "main.fls", b"fls"),
        ("pdf", "main.pdf", b"pdf"),
        ("synctex", "main.synctex", b"synctex"),
    ]
    assert admitted.query_outputs == {}
    assert admitted.artifact_id == "d" * 32

    with pytest.raises(HostToolSpoolError, match="query identities"):
        spool.read_tex_result(
            job.job_id,
            phase="synctex_compile",
            target_member="main.tex",
            expected_query_ids={"different"},
        )
