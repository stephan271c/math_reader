from __future__ import annotations

import asyncio

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.types import Command

from app.chat.agent.artifact_middleware import (
    ArtifactProvenanceMiddleware,
    provenance_from_messages,
)
from app.chat.agent.project_files.provenance import (
    artifact_write_provenance,
    current_artifact_write_provenance,
    record_file_artifact,
)
from app.projects.artifact_citations import ArtifactCitationProvenance


def _pdf_artifact() -> dict:
    return {
        "kind": "project",
        "documentId": "paper-1",
        "title": "Paper",
        "requestedOffset": 4,
        "effectiveLimit": 2,
        "totalLines": 10,
        "startLine": 4,
        "endLine": 5,
        "truncatedBy": "line_limit",
        "exact_source_text": "Original source lemma.",
        "source": {
            "citationId": "paper-1:read:4-5",
            "documentId": "paper-1",
            "title": "Paper",
            "startLine": 4,
            "endLine": 5,
            "target": {
                "kind": "lines",
                "regions": [{"page_index": 1, "bbox_2d": [10, 20, 30, 40]}],
            },
        },
    }


def _external_artifact(text: str = "Original source lemma.") -> dict:
    return {
        "kind": "external",
        "entries": [
            {
                "source": "wikipedia",
                "article_id": "article-1",
                "upstream_source_key": "A/Fixture",
                "title": "Fixture",
                "canonical_url": "https://en.wikipedia.org/wiki/Synthetic_fixture_entry",
                "section_label_or_tag": None,
                "exact_model_visible_text": text,
                "canonical_text": text,
                "display_markdown": text,
                "result_kind": "fetch",
                "source_ref": "ext_001",
                "start_offset": 7,
                "end_offset": 7 + len(text),
                "canonical_source_length": 50 + len(text),
            }
        ],
    }


def _request(name: str, *, messages: list | None = None, call_id: str = "call-1"):
    return ToolCallRequest(
        tool_call={"name": name, "id": call_id, "args": {}, "type": "tool_call"},
        tool=None,
        state={"messages": messages or []},
        runtime=None,
    )


@pytest.mark.parametrize("name", ["ls", "grep", "read_file", "search_project"])
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_source_and_discovery_tools_do_not_traverse_historical_messages(
    name, asynchronous
):
    class UnvisitedHistory(list):
        def __iter__(self):
            raise AssertionError("This tool must not reconstruct historical evidence.")

    request = _request(name, messages=UnvisitedHistory([HumanMessage("Earlier turn")]))

    def handler(request):
        if name == "read_file":
            record_file_artifact(_pdf_artifact())
        return ToolMessage("Observed result", tool_call_id="call-1", name=name)

    middleware = ArtifactProvenanceMiddleware()
    if asynchronous:

        async def async_handler(request):
            return handler(request)

        result = await middleware.awrap_tool_call(request, async_handler)
    else:
        result = middleware.wrap_tool_call(request, handler)
    if name == "read_file":
        source = provenance_from_messages([result]).sources[0]
        assert source.exact_model_visible_text == "Original source lemma."
        assert source.artifact.source.document_id == "paper-1"
    assert current_artifact_write_provenance() is None


@pytest.mark.parametrize("name", ["write_file", "edit_file", "task"])
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_write_consumers_merge_parent_and_local_evidence(name, asynchronous):
    parent = provenance_from_messages(
        [
            ToolMessage(
                "Parent read",
                tool_call_id="parent",
                name="read_file",
                artifact=_pdf_artifact(),
            )
        ]
    )
    child_read = ToolMessage(
        "Child read",
        tool_call_id="child",
        name="read_file",
        artifact=_external_artifact(),
    )
    local = provenance_from_messages([child_read])

    def handler(request):
        assert current_artifact_write_provenance() == local.with_additional(parent)
        return ToolMessage("Completed", tool_call_id="call-1", name=name)

    middleware = ArtifactProvenanceMiddleware()
    with artifact_write_provenance(parent):
        request = _request(name, messages=[child_read])
        if asynchronous:

            async def async_handler(request):
                return handler(request)

            await middleware.awrap_tool_call(request, async_handler)
        else:
            middleware.wrap_tool_call(request, handler)
        assert current_artifact_write_provenance() == parent
    assert current_artifact_write_provenance() is None


@pytest.mark.parametrize("artifact", [_pdf_artifact(), _external_artifact()])
@pytest.mark.asyncio
async def test_capture_keeps_exact_read_artifact_with_no_second_read(artifact):
    request = _request("read_file")
    calls = 0

    async def read_handler(request):
        nonlocal calls
        calls += 1
        assert calls == 1, (
            "Re-reading after the source changes would corrupt provenance."
        )
        record_file_artifact(artifact)
        return ToolMessage(
            content="4\tOriginal source lemma.",
            tool_call_id=request.tool_call["id"],
            name="read_file",
        )

    result = await ArtifactProvenanceMiddleware().awrap_tool_call(request, read_handler)
    assert result.artifact == artifact
    assert "Citation references: [source:" in result.content
    saved = provenance_from_messages([result])
    public = saved.public_parts()[0].model_dump(mode="json", by_alias=True)
    if artifact["kind"] == "project":
        assert saved.sources[0].exact_model_visible_text == "Original source lemma."
        assert saved.sources[0].exact_model_visible_text != result.content
        assert public["data"]["source"]["regions"] == [
            {"page_index": 1, "rect": {"x0": 10, "y0": 20, "x1": 30, "y1": 40}}
        ]
    else:
        assert saved.sources[0].entry.start_offset == 7
        assert public["data"]["entries"][0]["content"] == "Original source lemma."
        assert "canonical_text" not in public["data"]["entries"][0]


@pytest.mark.asyncio
async def test_write_passes_only_observed_evidence_and_preserves_receipt_command():
    evidence_message = ToolMessage(
        content="Original source lemma.",
        tool_call_id="read-1",
        name="read_file",
        artifact=_external_artifact(),
    )
    request = _request(
        "write_file",
        messages=[HumanMessage("Make notes"), evidence_message],
    )
    receipt = {
        "kind": "saved_artifact",
        "project_id": "project-1",
        "artifact_id": "artifact-1",
        "filename": "notes.md",
        "title": "Notes",
        "updated_at": "2026-09-11T12:00:00Z",
    }

    async def write_handler(request):
        provenance = current_artifact_write_provenance()
        assert (
            provenance.sources[0].entry.exact_model_visible_text
            == evidence_message.content
        )
        record_file_artifact(receipt)
        return Command(
            update={
                "files": {"/notes/notes.md": "generated"},
                "messages": [
                    ToolMessage("saved", tool_call_id="call-1", name="write_file")
                ],
            }
        )

    result = await ArtifactProvenanceMiddleware().awrap_tool_call(
        request, write_handler
    )
    assert result.update["messages"][0].artifact == receipt
    assert result.update["files"] == {"/notes/notes.md": "generated"}
    assert current_artifact_write_provenance() is None


@pytest.mark.asyncio
async def test_parallel_file_calls_do_not_exchange_receipts_or_write_provenance():
    middleware = ArtifactProvenanceMiddleware()
    both_started = asyncio.Event()
    started = 0

    async def handler(request):
        nonlocal started
        started += 1
        if started == 2:
            both_started.set()
        await both_started.wait()
        record_file_artifact(
            {"kind": "saved_artifact", "artifact_id": request.tool_call["id"]}
        )
        return ToolMessage(
            "saved", tool_call_id=request.tool_call["id"], name="write_file"
        )

    results = await asyncio.gather(
        middleware.awrap_tool_call(_request("write_file", call_id="one"), handler),
        middleware.awrap_tool_call(_request("write_file", call_id="two"), handler),
    )
    assert [result.artifact["artifact_id"] for result in results] == ["one", "two"]


def test_citation_provenance_survives_note_reload_but_generated_text_is_not_evidence():
    original = provenance_from_messages(
        [
            ToolMessage(
                "original",
                name="read_file",
                tool_call_id="r",
                artifact=_external_artifact(),
            )
        ]
    )
    saved = original.referenced_by("Generated explanation [source:ext_001].")
    serialized = saved.model_dump(mode="json", by_alias=True)
    note = ToolMessage(
        "Invented theorem [source:made_up].",
        name="read_file",
        tool_call_id="read-note",
        artifact={"kind": "saved_artifact_read", "citation_provenance": serialized},
    )
    restored = provenance_from_messages([HumanMessage("Summarize notes"), note])
    assert restored == original
    assert (
        restored.sources[0].entry.exact_model_visible_text == "Original source lemma."
    )
    assert restored.referenced_by("[source:made_up]").sources == ()


def test_edits_omit_ambiguous_reference_when_new_turn_reuses_compact_ref():
    original = provenance_from_messages(
        [
            ToolMessage(
                "first",
                name="read_file",
                tool_call_id="r1",
                artifact=_external_artifact(),
            )
        ]
    )
    replacement = provenance_from_messages(
        [
            ToolMessage(
                "second",
                name="read_file",
                tool_call_id="r2",
                artifact=_external_artifact("Different lemma."),
            )
        ]
    )
    merged = original.with_additional(replacement)
    assert merged.sources == (*original.sources, *replacement.sources)
    assert merged.unambiguous_sources() == ()
    assert merged.public_parts()[0].type == "data-citation-exclusions"
    assert merged.citation_exclusions().aliases == (
        "ext_001",
        "https://en.wikipedia.org/wiki/Synthetic_fixture_entry",
    )
    assert merged.with_additional(original).public_parts() == merged.public_parts()
    assert original.referenced_by("Removed every citation.").sources == ()
    assert original.referenced_by("[citation:ext_001] [ext\\_001]") == original


def test_prior_turn_evidence_survives_but_failed_and_generated_messages_cannot_add_it():
    messages = [
        ToolMessage(
            "old", name="read_file", tool_call_id="old", artifact=_external_artifact()
        ),
        HumanMessage("Create another artifact"),
        ToolMessage(
            "failed",
            name="read_file",
            tool_call_id="failed",
            status="error",
            artifact=_external_artifact(),
        ),
        AIMessage("Generated text [source:ext_001]"),
        ToolMessage("Generated note", name="read_file", tool_call_id="note"),
    ]
    saved = provenance_from_messages(messages)
    assert len(saved.sources) == 1
    assert saved.sources[0].entry.exact_model_visible_text == "Original source lemma."
    assert provenance_from_messages(messages[1:]) == ArtifactCitationProvenance()


def test_synchronous_tool_capture_attaches_the_same_pdf_geometry():
    request = _request("read_file")

    def handler(request):
        record_file_artifact(_pdf_artifact())
        return ToolMessage("exact text", tool_call_id="call-1", name="read_file")

    result = ArtifactProvenanceMiddleware().wrap_tool_call(request, handler)
    assert result.artifact["source"]["startLine"] == 4


def test_arxiv_link_preserves_the_observed_unlocated_external_snapshot():
    artifact = _external_artifact()
    entry = artifact["entries"][0]
    entry.update(
        source="arxiv",
        canonical_url="https://arxiv.org/abs/1234.56789v1",
        renderer="official",
    )
    for field in (
        "source_ref",
        "start_offset",
        "end_offset",
        "canonical_source_length",
    ):
        del entry[field]
    abstract = {
        **entry,
        "exact_model_visible_text": "Observed abstract.",
        "canonical_text": "Observed abstract.",
        "display_markdown": "Observed abstract.",
        "result_kind": "search",
    }
    evidence = provenance_from_messages(
        [
            ToolMessage(
                "Observed abstract.",
                tool_call_id="search-arxiv",
                name="search_arxiv",
                artifact={"entries": [abstract]},
            ),
            ToolMessage(
                "original", tool_call_id="arxiv", name="read_file", artifact=artifact
            ),
        ]
    ).referenced_by("Generated explanation. [Paper](https://arxiv.org/abs/1234.56789v1)")
    assert len(evidence.sources) == len(evidence.public_parts()) == 2
    public = evidence.public_parts()[1].model_dump(mode="json", by_alias=True)
    assert public["data"]["entries"][0]["content"] == "Original source lemma."
    assert "sourceRef" not in public["data"]["entries"][0]


def test_repeated_pdf_reads_with_different_limits_keep_the_same_source_citable():
    artifact = _pdf_artifact()
    longer_request = {**artifact, "requestedOffset": 3, "effectiveLimit": 10}
    provenance = provenance_from_messages(
        [
            ToolMessage(
                "first presentation",
                tool_call_id="r1",
                name="read_file",
                artifact=artifact,
            ),
            ToolMessage(
                "second presentation",
                tool_call_id="r2",
                name="read_file",
                artifact=longer_request,
            ),
        ]
    )
    assert len(provenance.sources) == 1
    assert len(provenance.public_parts()) == 1


def test_changed_text_under_the_same_read_citation_is_an_unresolved_conflict():
    original = _pdf_artifact()
    changed = {**original, "exact_source_text": "A later changed source lemma."}
    provenance = provenance_from_messages(
        [
            ToolMessage(
                "Read", tool_call_id=str(index), name="read_file", artifact=artifact
            )
            for index, artifact in enumerate((original, changed, original))
        ]
    ).referenced_by("Generated explanation [source:paper-1:read:4-5].")
    assert [source.exact_model_visible_text for source in provenance.sources] == [
        "Original source lemma.",
        "A later changed source lemma.",
    ]
    assert provenance.unambiguous_sources() == ()
    assert provenance.public_parts()[0].data.canonical_ids == ["paper-1:read:4-5"]


def test_retrieval_rank_and_score_changes_do_not_make_original_evidence_ambiguous():
    source = {
        "citationId": "paper-1:chunk:chunk_001",
        "sourceRef": "chunk_001",
        "documentId": "paper-1",
        "title": "Paper",
        "chunkId": "chunk_001",
        "rank": 1,
        "score": 0.9,
        "markdownLocation": {
            "start_line": 4,
            "end_line": 5,
            "start_offset": 12,
            "end_offset": 30,
        },
        "target": _pdf_artifact()["source"]["target"],
        "snippet": "Original source lemma.",
    }
    messages = [
        ToolMessage(
            "first retrieval",
            tool_call_id="r1",
            name="search_project",
            artifact={"sources": [source]},
        ),
        ToolMessage(
            "second retrieval",
            tool_call_id="r2",
            name="search_project",
            artifact={"sources": [{**source, "rank": 3, "score": 0.7}]},
        ),
    ]
    same = provenance_from_messages(messages).referenced_by("[source:chunk_001]")
    assert len(same.sources) == len(same.public_parts()) == 1
    changed = ToolMessage(
        "changed source",
        tool_call_id="r3",
        name="search_project",
        artifact={"sources": [{**source, "snippet": "Changed original source."}]},
    )
    conflict = provenance_from_messages([*messages, changed])
    assert len(conflict.sources) == 2
    assert conflict.unambiguous_sources() == ()
    assert conflict.public_parts()[0].data.canonical_ids == ["paper-1:chunk:chunk_001"]


@pytest.mark.parametrize("status", ["success", "error"])
@pytest.mark.asyncio
async def test_subagent_task_returns_committed_receipts_and_successful_source_evidence(
    status,
):
    middleware = ArtifactProvenanceMiddleware()
    receipt = {
        "kind": "saved_artifact",
        "project_id": "00000000-0000-0000-0000-000000000001",
        "artifact_id": "00000000-0000-0000-0000-000000000002",
        "filename": "notes.md",
        "title": "Notes",
        "updated_at": "2026-09-11T12:00:00Z",
    }

    async def child_read(request):
        record_file_artifact(_external_artifact())
        return ToolMessage(
            "Original source lemma.", tool_call_id="child-read", name="read_file"
        )

    async def child_write(request):
        assert (
            current_artifact_write_provenance().sources[0].entry.source_ref == "ext_001"
        )
        record_file_artifact(receipt)
        return ToolMessage(
            "Saved notes.", tool_call_id="child-write", name="write_file"
        )

    async def task_handler(request):
        read = await middleware.awrap_tool_call(
            _request("read_file", call_id="child-read"), child_read
        )
        await middleware.awrap_tool_call(
            _request("write_file", call_id="child-write", messages=[read]), child_write
        )
        return ToolMessage(
            "See [source:ext_001].", tool_call_id="call-1", name="task", status=status
        )

    result = await middleware.awrap_tool_call(_request("task"), task_handler)
    assert result.artifact["kind"] == "saved_artifacts"
    assert result.artifact["receipts"] == [receipt]
    if status == "success":
        sources = provenance_from_messages([result]).sources
        assert sources[0].entry.exact_model_visible_text == "Original source lemma."
        parent_write = await middleware.awrap_tool_call(
            _request("write_file", call_id="child-write", messages=[result]),
            child_write,
        )
        assert parent_write.artifact == receipt
    else:
        assert result.artifact["citation_provenance"]["sources"] == []
