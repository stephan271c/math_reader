from __future__ import annotations

import json
from uuid import uuid4

import pytest
from langchain_core.messages import ToolMessage

from app.chat.agent.tool.registration import canonicalize_pdf_chat_tool_input
from app.chat.assistant_payloads import (
    TOOL_DOCUMENT_DISPLAY_MAX_COUNT,
    TOOL_DOCUMENT_TITLE_MAX_CHARS,
    TOOL_RESULT_PREVIEW_MAX_CHARS,
)
from app.chat.context.assistant_metadata import AssistantUiPart as AssistantUiPartV4
from app.chat.message_parts import (
    assistant_message_parts,
    message_parts_from_storage,
    message_parts_to_storage,
)
from app.chat.public_metadata import project_public_message_parts
from app.chat.streaming.mapper import AssistantStreamState
from app.chat.streaming.tool_parts import (
    ChatStreamArtifactContractError,
    RagSourcesArtifact,
    ReadFileCitationArtifact,
    StatementSearchSourcesArtifact,
    ToolOutputResult,
    tool_data_chunks,
    tool_output_result,
)
from app.projects.artifact_citations import (
    ArtifactCitationProvenance,
    ArtifactRetrievalEvidence,
    ArtifactTaskResult,
)


def _statement_output() -> dict[str, object]:
    return {
        "matches": [
            {
                "source": "project",
                "reference": "Paper.pdf",
                "name": "Lemma 4.4",
                "statement": "A lemma.",
                "proof": None,
                "references": [],
                "used_by": [],
                "source_ref": "doc-1:statement:4",
            }
        ]
    }


def _retrieval_output() -> list[dict[str, object]]:
    return [
        {
            "source": "project",
            "reference": "Paper.pdf",
            "document_id": "doc-1",
            "document_title": "Doc One",
            "source_ref": "chunk_001",
            "text": "Chunk preview",
            "statements": [],
            "additional_statement_parts": [],
        }
    ]


def _dump_parts(parts: tuple[AssistantUiPartV4, ...]) -> list[dict[str, object]]:
    return [
        part.model_dump(mode="json", by_alias=True, exclude_unset=True)
        for part in parts
    ]


def _line_target(**overrides: object) -> dict[str, object]:
    target: dict[str, object] = {
        "kind": "lines",
        "regions": [{"page_index": 2, "bbox_2d": [1, 2, 3, 4]}],
    }
    return target | overrides


def _pdf_target(**overrides: object) -> dict[str, object]:
    target: dict[str, object] = {
        "kind": "pdf",
        "pageIndices": [2],
        "regions": [{"page_index": 2, "bbox_2d": [1, 2, 3, 4]}],
    }
    return target | overrides


def _rag_source(**overrides: object) -> dict[str, object]:
    source: dict[str, object] = {
        "citationId": "doc-1:chunk:chunk_001",
        "sourceRef": "chunk_001",
        "documentId": "doc-1",
        "title": "Doc One",
        "chunkId": "chunk_001",
        "rank": 1,
        "score": 0.9,
        "markdownLocation": {
            "start_line": 20,
            "end_line": 30,
            "start_offset": None,
            "end_offset": None,
        },
        "target": _line_target(),
        "companions": [],
        "snippet": "Chunk preview",
    }
    return source | overrides


def _rag_artifact(**overrides: object) -> dict[str, object]:
    artifact: dict[str, object] = {"sources": [_rag_source()]}
    return artifact | overrides


def _empty_markdown_location() -> dict[str, None]:
    return {
        "start_line": None,
        "end_line": None,
        "start_offset": None,
        "end_offset": None,
    }


@pytest.mark.parametrize("tool_name", ["read_file", "task"])
def test_restored_canonical_conflicts_keep_alias_exclusions_in_stream_and_history(
    tool_name,
):
    provenance = ArtifactCitationProvenance(
        sources=tuple(
            ArtifactRetrievalEvidence.model_validate({"source": source})
            for source in (
                _rag_source(),
                _rag_source(snippet="Different original source text."),
                _rag_source(citationId="doc-2:chunk:chunk_001", documentId="doc-2"),
            )
        )
    )
    artifact = (
        {
            "kind": "saved_artifact_read",
            "citation_provenance": provenance.model_dump(mode="json", by_alias=True),
        }
        if tool_name == "read_file"
        else ArtifactTaskResult(citation_provenance=provenance).model_dump(
            mode="json", by_alias=True
        )
    )
    output_result = tool_output_result(
        ToolMessage(
            "Generated notes.",
            name=tool_name,
            tool_call_id="call-note",
            artifact=artifact,
        )
    )
    chunks = tool_data_chunks("call-note", output_result)
    assert [chunk.type for chunk in chunks] == [
        "data-rag-sources",
        "data-citation-exclusions",
    ]
    live = chunks[0].model_dump(mode="json", by_alias=True)["data"]["sources"][0]
    assert live["citationId"] == "doc-2:chunk:chunk_001"
    assert live["regions"][0]["rect"] == {"x0": 1, "y0": 2, "x1": 3, "y1": 4}
    excluded = {"canonicalIds": ["doc-1:chunk:chunk_001"], "aliases": ["chunk_001"]}
    assert chunks[1].model_dump(mode="json", by_alias=True)["data"] == excluded

    state = AssistantStreamState()
    state.start_tool_call(
        tool_call_id="call-note",
        tool_name=tool_name,
        tool_input=canonicalize_pdf_chat_tool_input(
            tool_name=tool_name,
            tool_input=(
                {"file_path": "/notes/note.md"}
                if tool_name == "read_file"
                else {
                    "description": "Read the note",
                    "subagent_type": "general-purpose",
                }
            ),
        ),
        title="Read notes",
    )
    state.complete_tool_call(
        tool_call_id="call-note", output_result=output_result, data_chunks=chunks
    )
    completed = state.completed()
    message_id = uuid4()
    stored = assistant_message_parts(
        message_id=message_id, ui_parts=completed.persisted_ui_parts
    )
    reopened = message_parts_from_storage(
        message_parts_to_storage(stored), message_id=message_id
    )
    public = project_public_message_parts(reopened)
    assert public[-1].type == "data-citation-exclusions"
    assert public[-1].data.model_dump(mode="json", by_alias=True) == excluded
    assert public[-2].data.sources[0].citation_id == live["citationId"]


@pytest.mark.parametrize(
    "missing_key",
    ["rank", "score", "markdownLocation"],
)
def test_live_rag_artifact_rejects_missing_source_provenance(
    missing_key: str,
) -> None:
    source = _rag_source()
    del source[missing_key]

    with pytest.raises(ChatStreamArtifactContractError, match=missing_key):
        tool_output_result(_rag_message({"sources": [source]}))


@pytest.mark.parametrize(
    "null_key",
    ["rank", "score", "markdownLocation"],
)
def test_live_rag_artifact_rejects_null_source_provenance(null_key: str) -> None:
    with pytest.raises(ChatStreamArtifactContractError, match=null_key):
        tool_output_result(_rag_message({"sources": [_rag_source(**{null_key: None})]}))


@pytest.mark.parametrize("location", ["missing", None, []])
def test_live_rag_artifact_rejects_invalid_companion_markdown_location(
    location: object,
) -> None:
    companion = {
        "statementIndex": 4,
        "name": "Lemma 4.4",
        "partKind": "statement",
        "target": None,
    }
    if location != "missing":
        companion["markdownLocation"] = location

    with pytest.raises(
        ChatStreamArtifactContractError,
        match=r"sources\.0\.companions\.0\.markdownLocation",
    ):
        tool_output_result(
            _rag_message(
                _rag_artifact(
                    sources=[_rag_source(companions=[companion])],
                )
            )
        )


def test_live_rag_artifact_rejects_non_object_source_markdown_location() -> None:
    with pytest.raises(
        ChatStreamArtifactContractError, match=r"sources\.0\.markdownLocation"
    ):
        tool_output_result(
            _rag_message(_rag_artifact(sources=[_rag_source(markdownLocation=[])]))
        )


def test_live_rag_artifact_rejects_wrong_source_order_or_identity() -> None:
    second_output = _retrieval_output()[0] | {
        "document_id": "doc-2",
        "document_title": "Doc Two",
        "source_ref": "chunk_002",
    }
    second_source = _rag_source(
        citationId="doc-2:chunk:chunk_002",
        sourceRef="chunk_002",
        documentId="doc-2",
        title="Doc Two",
        chunkId="chunk_002",
        rank=1,
    )

    with pytest.raises(ChatStreamArtifactContractError, match="order or identity"):
        tool_output_result(
            _rag_message(
                {"sources": [_rag_source(rank=2), second_source]},
                output=[_retrieval_output()[0], second_output],
            )
        )


def test_live_rag_artifact_rejects_source_ref_for_a_different_chunk() -> None:
    source = _rag_source(
        citationId="doc-1:chunk:different_chunk",
        chunkId="different_chunk",
    )

    with pytest.raises(ChatStreamArtifactContractError, match="order or identity"):
        tool_output_result(_rag_message({"sources": [source]}))


def test_live_rag_artifact_accepts_canonical_multi_document_source_refs() -> None:
    first_output = _retrieval_output()[0] | {"source_ref": "D1:chunk_001"}
    second_output = _retrieval_output()[0] | {
        "document_id": "doc-2",
        "document_title": "Doc Two",
        "source_ref": "D2:chunk_002",
    }
    first_source = _rag_source(sourceRef="D1:chunk_001")
    second_source = _rag_source(
        citationId="doc-2:chunk:chunk_002",
        sourceRef="D2:chunk_002",
        documentId="doc-2",
        title="Doc Two",
        chunkId="chunk_002",
        rank=2,
    )

    result = tool_output_result(
        _rag_message(
            {"sources": [first_source, second_source]},
            output=[first_output, second_output],
        )
    )

    assert isinstance(result.artifact, RagSourcesArtifact)


def _read_source(**overrides: object) -> dict[str, object]:
    source: dict[str, object] = {
        "citationId": "doc-1:read:20-29",
        "documentId": "doc-1",
        "title": "Doc One",
        "startLine": 20,
        "endLine": 29,
        "target": _line_target(),
    }
    return source | overrides


def _read_artifact(**overrides: object) -> dict[str, object]:
    artifact: dict[str, object] = {
        "kind": "project",
        "documentId": "doc-1",
        "title": "Doc One",
        "requestedOffset": 20,
        "effectiveLimit": 10,
        "totalLines": 30,
        "startLine": 20,
        "endLine": 29,
        "truncatedBy": "line_limit",
        "source": _read_source(),
    }
    return artifact | overrides


def _statement_artifact(**overrides: object) -> dict[str, object]:
    extra = overrides.pop("extra", None)
    location = {
        "start_line": None,
        "end_line": None,
        "start_offset": 20,
        "end_offset": 22,
    }
    source: dict[str, object] = {
        "citationId": "doc-1:statement:4",
        "sourceRef": "doc-1:statement:4",
        "documentId": "doc-1",
        "title": "Doc One",
        "statementIndex": 4,
        "name": "Lemma 4.4",
        "rank": 1,
        "markdownLocation": location,
        "proofMarkdownLocation": location,
        "nameResolution": {
            "method": "exact",
            "type_match_method": None,
            "ambiguous": False,
            "candidate_count": 1,
        },
        "target": _pdf_target(),
    }
    artifact: dict[str, object] = {"sources": [source | overrides]}
    if extra is not None:
        artifact["extra"] = extra
    return artifact


def _rag_message(
    artifact: object,
    *,
    output: list[dict[str, object]] | None = None,
) -> ToolMessage:
    return ToolMessage(
        content=json.dumps(_retrieval_output() if output is None else output),
        name="search_project",
        tool_call_id="call-rag",
        artifact=artifact,
    )


def _statement_message(artifact: object) -> ToolMessage:
    return ToolMessage(
        content=json.dumps(_statement_output()),
        name="search_statements",
        tool_call_id="call-statement",
        artifact=artifact,
    )


def _read_file_message(artifact: object) -> ToolMessage:
    return ToolMessage(
        content=json.dumps(
            {
                "source": "project",
                "title": "Doc One",
                "next_offset": 30,
                "text": "\n".join(
                    f"Chunk preview {line_number}" for line_number in range(20, 30)
                ),
            }
        ),
        name="read_source",
        tool_call_id="call-read",
        artifact=artifact,
    )


def _reference_message(
    *, tool_name: str, content: object, artifact: object
) -> ToolMessage:
    return ToolMessage(
        content=json.dumps(content),
        name=tool_name,
        tool_call_id=f"call-{tool_name}",
        artifact=artifact,
    )


def test_reference_model_content_and_durable_artifact_remain_separate() -> None:
    content = {
        "sources": [
            {
                "source": "stacks",
                "status": "success",
                "results": [
                    {
                        "title": "Descent",
                        "text": "Lemma. Exact source text.",
                        "source": "stacks",
                        "reference": "descent",
                        "source_ref": "ext_001",
                        "linked_articles": [],
                    }
                ],
            },
            {
                "source": "nlab",
                "status": "error",
                "results": [],
            },
            {
                "source": "wikipedia",
                "status": "success",
                "results": [
                    {
                        "title": "Fixture Group (mathematics)",
                        "text": "A model has an identity $e$.",
                        "source": "wikipedia",
                        "reference": "Fixture Group (mathematics)",
                        "source_ref": "ext_002",
                        "linked_articles": [],
                    }
                ],
            },
        ]
    }
    artifact = {
        "entries": [
            {
                "source": "stacks",
                "article_id": "stacks:Z0HT",
                "upstream_source_key": "descent.tex",
                "title": "Descent",
                "canonical_url": "https://stacks.math.columbia.edu/tag/Z0HT",
                "section_label_or_tag": "Z0HT",
                "exact_model_visible_text": "Lemma. Exact source text.",
                "canonical_text": "Lemma. [[Exact source|Exact source text]].",
                "display_markdown": "**Lemma.** Exact source text.",
                "result_kind": "search",
                "source_ref": "ext_001",
                "start_offset": 12,
                "end_offset": 54,
                "canonical_source_length": 57,
            },
            {
                "source": "wikipedia",
                "article_id": "wikipedia:signed-article",
                "upstream_source_key": "A/Fixture_Group_(mathematics)",
                "title": "Fixture Group (mathematics)",
                "canonical_url": "https://en.wikipedia.org/wiki/Fixture_Group_(mathematics)",
                "section_label_or_tag": None,
                "exact_model_visible_text": "A model has an identity $e$.",
                "canonical_text": "A model has an identity $e$.",
                "display_markdown": "A model has an identity $e$.",
                "result_kind": "search",
                "source_ref": "ext_002",
                "start_offset": 0,
                "end_offset": len("A model has an identity $e$."),
                "canonical_source_length": len("A model has an identity $e$."),
            },
        ]
    }
    message = _reference_message(
        tool_name="search_external_sources", content=content, artifact=artifact
    )
    assert "canonical_url" not in message.content
    assert "upstream_source_key" not in message.content
    assert "score" not in message.content

    result = tool_output_result(message)
    chunks = tool_data_chunks("call-search_external_sources", result)

    assert len(chunks) == 1
    assert chunks[0].type == "data-external-source-tool-result"
    assert chunks[0].data.entries[0].canonical_url.endswith("/Z0HT")
    assert chunks[0].data.entries[0].exact_model_visible_text == (
        "Lemma. Exact source text."
    )
    assert chunks[0].data.entries[0].canonical_text == (
        "Lemma. [[Exact source|Exact source text]]."
    )
    assert chunks[0].data.entries[0].source_ref == "ext_001"
    assert chunks[0].data.entries[0].start_offset == 12
    assert chunks[0].data.entries[0].end_offset == 54
    assert chunks[0].data.entries[1].upstream_source_key == (
        "A/Fixture_Group_(mathematics)"
    )
    assert [(item.source, item.status) for item in chunks[0].data.source_statuses] == [
        ("stacks", "success"),
        ("nlab", "error"),
        ("wikipedia", "success"),
    ]
    public_data = chunks[0].model_dump(mode="json", by_alias=True)["data"]
    assert public_data == {
        "entries": [
            {
                "source": "stacks",
                "source_key": "descent.tex",
                "title": "Descent",
                "canonical_url": "https://stacks.math.columbia.edu/tag/Z0HT",
                "section": "Z0HT",
                "content": "Lemma. Exact source text.",
                "previewMarkdown": "**Lemma.** Exact source text.",
                "sourceRef": "ext_001",
            },
            {
                "source": "wikipedia",
                "source_key": "A/Fixture_Group_(mathematics)",
                "title": "Fixture Group (mathematics)",
                "canonical_url": "https://en.wikipedia.org/wiki/Fixture_Group_(mathematics)",
                "content": "A model has an identity $e$.",
                "previewMarkdown": "A model has an identity $e$.",
                "sourceRef": "ext_002",
            },
        ],
        "source_statuses": [
            {"source": "stacks", "status": "success"},
            {"source": "nlab", "status": "error"},
            {"source": "wikipedia", "status": "success"},
        ],
    }


@pytest.mark.parametrize(
    "source,canonical_url",
    [
        ("nlab", "https://ncatlab.org/nlab/show/Fixture+Topic"),
        ("wikipedia", "https://en.wikipedia.org/wiki/Fixture_Topic"),
    ],
)
def test_live_local_artifact_cannot_omit_citation_locator(
    source: str, canonical_url: str
) -> None:
    content = {
        "sources": [
            {
                "source": source,
                "status": "success",
                "results": [
                    {
                        "title": "Fixture Topic",
                        "text": "Exact text.",
                        "source": source,
                        "reference": "fixture-topic",
                        "source_ref": "ext_001",
                        "linked_articles": [],
                    }
                ],
            }
        ]
    }
    artifact = {
        "entries": [
            {
                "source": source,
                "article_id": "nlab:pages%2Ffixture-topic.md",
                "upstream_source_key": "pages/fixture-topic.md",
                "title": "Fixture Topic",
                "canonical_url": canonical_url,
                "section_label_or_tag": None,
                "exact_model_visible_text": "Exact text.",
                "canonical_text": "Exact text.",
                "display_markdown": "Exact text.",
                "result_kind": "search",
            }
        ]
    }

    with pytest.raises(ChatStreamArtifactContractError, match="missing.*locator"):
        tool_output_result(
            _reference_message(
                tool_name="search_external_sources",
                content=content,
                artifact=artifact,
            )
        )


@pytest.mark.parametrize("display_markdown", [None, "", " \n\t"])
def test_live_external_source_artifact_rejects_missing_or_blank_display_markdown(
    display_markdown: str | None,
) -> None:
    entry = {
        "source": "wikipedia",
        "article_id": "wikipedia:fixture-group",
        "upstream_source_key": "Fixture_Group_(mathematics)",
        "title": "Fixture Group",
        "canonical_url": "https://en.wikipedia.org/wiki/Fixture_Group_(mathematics)",
        "section_label_or_tag": None,
        "exact_model_visible_text": "A model has an identity.",
        "canonical_text": "A model has an identity.",
        "result_kind": "search",
    }
    if display_markdown is not None:
        entry["display_markdown"] = display_markdown

    with pytest.raises(ChatStreamArtifactContractError, match="display_markdown"):
        tool_output_result(
            _reference_message(
                tool_name="search_external_sources",
                content={
                    "sources": [
                        {
                            "source": "wikipedia",
                            "status": "success",
                            "results": [
                                {
                                    "title": "Fixture Group",
                                    "text": "A model has an identity.",
                                    "source": "wikipedia",
                                    "reference": "Fixture Group",
                                    "source_ref": "ext_001",
                                    "linked_articles": [],
                                }
                            ],
                        }
                    ]
                },
                artifact={"entries": [entry]},
            )
        )


def test_reference_artifact_rejects_internal_metadata() -> None:
    with pytest.raises(ChatStreamArtifactContractError, match="Extra inputs"):
        tool_output_result(
            _reference_message(
                tool_name="read_source",
                content={
                    "title": "Fixture nLab article",
                    "text": "Exact text",
                    "source": "nlab",
                    "next_offset": None,
                    "source_ref": "ext_001",
                },
                artifact={"kind": "external", "entries": [], "database_id": 42},
            )
        )


def test_arxiv_read_artifact_survives_stream_persistence_exactly() -> None:
    exact_text = "## Main theorem\n\nFor every $x$, exact source text."
    model_visible_text = exact_text
    message = _reference_message(
        tool_name="read_source",
        content={
            "source": "arxiv",
            "title": "Exact Paper",
            "text": model_visible_text,
            "next_offset": None,
        },
        artifact={
            "kind": "external",
            "entries": [
                {
                    "source": "arxiv",
                    "article_id": "2012.40076v2",
                    "upstream_source_key": "2012.40076v2",
                    "title": "Exact Paper",
                    "canonical_url": "https://arxiv.org/abs/2012.40076v2",
                    "section_label_or_tag": None,
                    "exact_model_visible_text": model_visible_text,
                    "canonical_text": exact_text,
                    "display_markdown": exact_text,
                    "result_kind": "fetch",
                    "renderer": "ar5iv",
                }
            ],
        },
    )
    output_result = tool_output_result(message)
    chunks = tool_data_chunks("call-read_source", output_result)
    state = AssistantStreamState()
    state.start_tool_call(
        tool_call_id="call-read_source",
        tool_name="read_source",
        tool_input=canonicalize_pdf_chat_tool_input(
            tool_name="read_source",
            tool_input={"source": "arxiv", "reference": "2012.40076v2"},
        ),
        title="Reading arXiv paper",
    )
    state.complete_tool_call(
        tool_call_id="call-read_source",
        output_result=output_result,
        data_chunks=chunks,
    )

    persisted = _dump_parts(state.completed().persisted_ui_parts)
    artifact_part = next(
        part for part in persisted if part["type"] == "data-external-source-tool-result"
    )
    entry = artifact_part["data"]["entries"][0]  # type: ignore[index]
    assert entry["exact_model_visible_text"] == model_visible_text
    assert entry["article_id"] == "2012.40076v2"
    assert entry["canonical_url"] == "https://arxiv.org/abs/2012.40076v2"
    assert entry["renderer"] == "ar5iv"
    assert entry["display_markdown"] == exact_text


def test_search_statements_data_part_persists_compact_artifact() -> None:
    artifact = _statement_artifact()
    output_result = tool_output_result(_statement_message(artifact))

    assert isinstance(output_result.artifact, StatementSearchSourcesArtifact)
    chunks = tool_data_chunks("call-statement", output_result)
    state = AssistantStreamState()
    state.append_reasoning_delta("before tool")
    state.start_tool_call(
        tool_call_id="call-statement",
        tool_name="search_statements",
        tool_input=canonicalize_pdf_chat_tool_input(
            tool_name="search_statements",
            tool_input={
                "query": "lemma",
                "document_id": "e0a5a4a8-6f71-48c8-b91d-33ac8d004733",
            },
        ),
        title="Using statement search",
    )
    state.complete_tool_call(
        tool_call_id="call-statement",
        output_result=output_result,
        data_chunks=chunks,
    )
    state.finish_active_content_parts()
    state.append_reasoning_delta("after tool")
    state.append_text_delta("answer")
    state.finish_active_content_parts()
    committed = state.completed()

    assert len(chunks) == 1
    assert chunks[0].type == "data-statement-search-source"
    assert chunks[0].id.startswith("part-")
    assert chunks[0].id != "call-statement"
    assert committed.emitted_text == "answer"
    persisted = _dump_parts(committed.persisted_ui_parts)
    assert [part["type"] for part in persisted] == [
        "reasoning",
        "tool-search_statements",
        "data-statement-search-source",
        "reasoning",
        "text",
    ]
    assert persisted[1]["toolCallId"] == "call-statement"
    assert persisted[2] == {
        "type": "data-statement-search-source",
        "id": chunks[0].id,
        "data": {
            "citationId": "doc-1:statement:4",
            "documentId": "doc-1",
            "title": "Doc One",
            "statementIndex": 4,
            "name": "Lemma 4.4",
            "sourceRef": "doc-1:statement:4",
            "target": _pdf_target(),
            "toolCallId": "call-statement",
            "snippet": "A lemma.",
            "name_resolution": {
                "method": "exact",
                "type_match_method": None,
                "ambiguous": False,
                "candidate_count": 1,
            },
        },
    }
    assert persisted[-1]["text"] == "answer"


def test_statement_artifact_rejects_split_citation_identity() -> None:
    artifact = _statement_artifact(citationId="wrong-citation-id")

    with pytest.raises(ChatStreamArtifactContractError, match="malformed"):
        tool_output_result(_statement_message(artifact))


def test_rag_sources_data_part_persists_complete_live_provenance() -> None:
    artifact = _rag_artifact(
        sources=[_rag_source(markdownLocation=_empty_markdown_location())]
    )
    output_result = tool_output_result(_rag_message(artifact))

    assert isinstance(output_result.artifact, RagSourcesArtifact)
    chunks = tool_data_chunks("call-rag", output_result)
    state = AssistantStreamState()
    state.start_tool_call(
        tool_call_id="call-rag",
        tool_name="search_project",
        tool_input=canonicalize_pdf_chat_tool_input(
            tool_name="search_project",
            tool_input={"query": "context", "scope": "project"},
        ),
        title="Retrieving context",
    )
    state.complete_tool_call(
        tool_call_id="call-rag",
        output_result=output_result,
        data_chunks=chunks,
    )
    committed = state.completed()

    assert len(chunks) == 1
    assert chunks[0].type == "data-rag-sources"
    assert chunks[0].id.startswith("part-")
    assert chunks[0].id != "call-rag"
    assert _dump_parts(committed.persisted_ui_parts) == [
        {
            "type": "tool-search_project",
            "toolCallId": "call-rag",
            "title": "Retrieving context",
            "state": "output-available",
            "input": {"summary": "Query: context"},
        },
        {
            "type": "data-rag-sources",
            "id": chunks[0].id,
            "data": {**artifact, "toolCallId": "call-rag"},
        },
    ]
    source = artifact["sources"][0]  # type: ignore[index]
    assert source["rank"] == 1
    assert source["score"] == 0.9
    assert source["markdownLocation"] == _empty_markdown_location()


def test_rag_companion_targets_survive_stream_persistence_without_merging() -> None:
    companions = [
        {
            "statementIndex": 7,
            "name": "Theorem 4.5",
            "partKind": "proof",
            "markdownLocation": _empty_markdown_location(),
            "target": _line_target(
                regions=[{"page_index": 5, "bbox_2d": [5, 6, 7, 8]}]
            ),
        },
        {
            "statementIndex": 7,
            "name": "Theorem 4.5",
            "partKind": "proof",
            "markdownLocation": _empty_markdown_location(),
            "target": _pdf_target(
                pageIndices=[6],
                regions=[{"page_index": 6, "bbox_2d": [9, 10, 11, 12]}],
            ),
        },
        {
            "statementIndex": 8,
            "name": "Lemma 4.6",
            "partKind": "statement",
            "markdownLocation": _empty_markdown_location(),
            "target": None,
        },
    ]
    artifact = _rag_artifact(sources=[_rag_source(companions=companions)])

    output_result = tool_output_result(_rag_message(artifact))
    chunks = tool_data_chunks("call-rag", output_result)
    state = AssistantStreamState()
    state.start_tool_call(
        tool_call_id="call-rag",
        tool_name="search_project",
        tool_input=canonicalize_pdf_chat_tool_input(
            tool_name="search_project",
            tool_input={"query": "context", "scope": "project"},
        ),
        title="Retrieving context",
    )
    state.complete_tool_call(
        tool_call_id="call-rag",
        output_result=output_result,
        data_chunks=chunks,
    )

    persisted = _dump_parts(state.completed().persisted_ui_parts)
    source = persisted[-1]["data"]["sources"][0]  # type: ignore[index]
    assert source["citationId"] == "doc-1:chunk:chunk_001"
    assert source["target"] == _line_target()
    assert source["companions"] == companions


def test_read_file_result_embeds_one_exact_range_citation_source() -> None:
    output_result = tool_output_result(_read_file_message(_read_artifact()))

    assert isinstance(output_result.artifact, ReadFileCitationArtifact)
    chunks = tool_data_chunks("call-read", output_result)

    assert len(chunks) == 1
    assert chunks[0].type == "data-read-file-result"
    assert chunks[0].id == "call-read"
    assert chunks[0].data.source is not None
    assert chunks[0].data.source.citation_id == "doc-1:read:20-29"
    assert chunks[0].data.source.start_line == 20
    assert chunks[0].data.source.end_line == 29
    assert chunks[0].data.source.target.kind == "lines"
    assert chunks[0].data.source.target.regions[0].page_index == 2
    assert chunks[0].data.source.target.regions[0].bbox_2d == (1.0, 2.0, 3.0, 4.0)
    noncurrent_chunks = tool_data_chunks(
        "call-read-noncurrent",
        output_result,
        current_pdf_document_id="doc-current",
    )
    assert noncurrent_chunks[0].type == "data-read-file-result"
    assert noncurrent_chunks[0].data.show_document_label is True


def test_read_file_model_output_rejects_removed_metadata() -> None:
    message = _read_file_message(_read_artifact(source=None))
    payload = json.loads(message.content)
    payload["content_type"] = "ocr_markdown"
    message.content = json.dumps(payload)

    with pytest.raises(ChatStreamArtifactContractError, match="output is malformed"):
        tool_output_result(message)


@pytest.mark.parametrize("kind", [None, "external", "unknown"])
def test_read_source_rejects_missing_or_wrong_artifact_kind(kind: str | None) -> None:
    artifact = _read_artifact()
    if kind is None:
        del artifact["kind"]
    else:
        artifact["kind"] = kind
    with pytest.raises(ChatStreamArtifactContractError, match="artifact is malformed"):
        tool_output_result(_read_file_message(artifact))


def test_read_source_rejects_project_artifact_for_external_output() -> None:
    message = _read_file_message(_read_artifact())
    output = json.loads(message.content)
    output["source"] = "wikipedia"
    message.content = json.dumps(output)
    with pytest.raises(ChatStreamArtifactContractError, match="external artifact"):
        tool_output_result(message)


def test_project_document_tool_output_admits_bounded_result() -> None:
    message = ToolMessage(
        content=json.dumps(
            {
                "documents": [
                    {
                        "source": "project",
                        "reference": "Notes.pdf",
                        "id": "doc-1",
                        "title": "Notes",
                    }
                ],
                "truncated": True,
            }
        ),
        name="list_project_documents",
        tool_call_id="call-list",
        artifact={
            "documents": [
                {
                    "source": "project",
                    "reference": "Notes.pdf",
                    "id": "doc-1",
                    "title": "Notes",
                    "status": "fully_indexed",
                }
            ],
            "truncated": True,
        },
    )
    output_result = tool_output_result(message)

    assert output_result.output.documents[0].title == "Notes"
    assert output_result.output.truncated is True

    chunks = tool_data_chunks("call-list", output_result)
    assert len(chunks) == 1
    assert chunks[0].type == "data-project-documents-result"
    assert chunks[0].data.model_dump(mode="json", exclude_unset=True) == {
        "document_count": 1,
        "documents": [{"title": "Notes", "status": "fully_indexed"}],
        "omitted_count": 0,
        "truncated": True,
    }
    assert "doc-1" not in chunks[0].model_dump_json()


def test_display_projections_bound_labels_but_keep_source_markdown() -> None:
    artifact_documents = [
        {
            "source": "project",
            "reference": f"document-{index}.pdf",
            "id": f"private-doc-{index}",
            "title": f"Document {index} " + ("x" * 300),
            "status": "fully_indexed",
        }
        for index in range(7)
    ]
    list_result = tool_output_result(
        ToolMessage(
            content=json.dumps(
                {
                    "documents": [
                        {
                            key: item[key]
                            for key in ("source", "reference", "id", "title")
                        }
                        for item in artifact_documents
                    ],
                    "truncated": False,
                }
            ),
            name="list_project_documents",
            tool_call_id="call-list-bounded",
            artifact={"documents": artifact_documents, "truncated": False},
        )
    )
    list_chunk = tool_data_chunks("call-list-bounded", list_result)[0]

    assert list_chunk.type == "data-project-documents-result"
    assert list_chunk.data.document_count == 7
    assert len(list_chunk.data.documents) == TOOL_DOCUMENT_DISPLAY_MAX_COUNT
    assert list_chunk.data.omitted_count == 2
    assert all(
        len(document.title) <= TOOL_DOCUMENT_TITLE_MAX_CHARS
        for document in list_chunk.data.documents
    )
    assert "private-doc" not in list_chunk.model_dump_json()

    statement_output = _statement_output()
    statement_output["matches"][0]["statement"] = "s" * 2_000  # type: ignore[index]
    statement_output["matches"][0]["name"] = "n" * 300  # type: ignore[index]
    statement_result = tool_output_result(
        ToolMessage(
            content=json.dumps(statement_output),
            name="search_statements",
            tool_call_id="call-statement-bounded",
            artifact=_statement_artifact(
                title="t" * 300,
                name="n" * 300,
            ),
        )
    )
    statement_chunk = tool_data_chunks("call-statement-bounded", statement_result)[0]

    assert statement_chunk.type == "data-statement-search-source"
    assert statement_chunk.data.snippet == "s" * 2_000
    assert len(statement_chunk.data.title) == TOOL_DOCUMENT_TITLE_MAX_CHARS
    assert len(statement_chunk.data.name) == TOOL_DOCUMENT_TITLE_MAX_CHARS

    rag_output = _retrieval_output()
    rag_output[0]["document_title"] = "r" * 300
    rag_output[0]["text"] = "p" * 1_000
    rag_result = tool_output_result(
        _rag_message(
            _rag_artifact(
                sources=[
                    _rag_source(
                        title="r" * 300,
                        snippet="p" * 1_000,
                    )
                ]
            ),
            output=rag_output,
        )
    )
    rag_chunk = tool_data_chunks("call-rag-bounded", rag_result)[0]
    assert rag_chunk.type == "data-rag-sources"
    assert len(rag_chunk.data.sources[0].title) == TOOL_DOCUMENT_TITLE_MAX_CHARS
    assert rag_chunk.data.sources[0].snippet == "p" * 1_000


def test_display_projection_bounds_count_non_bmp_code_points() -> None:
    symbol = "𝛑"
    exact_title = symbol * TOOL_DOCUMENT_TITLE_MAX_CHARS
    exact_rag_preview = symbol * 1_000
    exact_rag_output = _retrieval_output()
    exact_rag_output[0]["document_title"] = exact_title
    exact_rag_output[0]["text"] = exact_rag_preview
    rag_result = tool_output_result(
        _rag_message(
            _rag_artifact(
                sources=[
                    _rag_source(title=exact_title, snippet=exact_rag_preview),
                ]
            ),
            output=exact_rag_output,
        )
    )
    rag_chunk = tool_data_chunks("call-rag-unicode", rag_result)[0]
    assert rag_chunk.data.sources[0].title == exact_title
    assert rag_chunk.data.sources[0].snippet == exact_rag_preview

    long_rag_output = _retrieval_output()
    long_rag_output[0]["text"] = symbol * 2_000
    long_rag = tool_data_chunks(
        "call-rag-unicode-over",
        tool_output_result(
            _rag_message(
                _rag_artifact(
                    sources=[_rag_source(snippet=symbol * 2_000)],
                ),
                output=long_rag_output,
            )
        ),
    )[0]
    assert long_rag.data.sources[0].snippet == symbol * 2_000

    statement_output = _statement_output()
    statement_output["matches"][0]["statement"] = symbol * 2_000  # type: ignore[index]
    statement_output["matches"][0]["name"] = exact_title  # type: ignore[index]
    statement_chunk = tool_data_chunks(
        "call-statement-unicode",
        tool_output_result(
            ToolMessage(
                content=json.dumps(statement_output),
                name="search_statements",
                tool_call_id="call-statement-unicode",
                artifact=_statement_artifact(title=exact_title, name=exact_title),
            )
        ),
    )[0]
    assert statement_chunk.data.title == exact_title
    assert statement_chunk.data.name == exact_title
    assert statement_chunk.data.snippet == symbol * 2_000

    read_output = {
        "source": "project",
        "title": exact_title,
        "next_offset": None,
        "text": symbol * (TOOL_RESULT_PREVIEW_MAX_CHARS + 1),
    }
    read_chunk = tool_data_chunks(
        "call-read-unicode",
        tool_output_result(
            ToolMessage(
                content=json.dumps(read_output),
                name="read_source",
                tool_call_id="call-read-unicode",
                artifact=_read_artifact(
                    title=exact_title,
                    requestedOffset=1,
                    effectiveLimit=1,
                    totalLines=1,
                    startLine=1,
                    endLine=1,
                    truncatedBy=None,
                    source=None,
                ),
            )
        ),
    )[0]
    assert len(read_chunk.data.preview) == TOOL_RESULT_PREVIEW_MAX_CHARS
    assert read_chunk.data.preview.endswith("…")


@pytest.mark.parametrize(
    ("message", "artifact_type", "tool_call_id"),
    [
        pytest.param(
            _rag_message(_rag_artifact()),
            RagSourcesArtifact,
            "call-rag",
            id="rag",
        ),
        pytest.param(
            _statement_message(_statement_artifact()),
            StatementSearchSourcesArtifact,
            "call-statement",
            id="statement-search",
        ),
    ],
)
def test_known_source_artifact_uses_only_outer_consumer_id(
    message: ToolMessage,
    artifact_type: type[RagSourcesArtifact | StatementSearchSourcesArtifact],
    tool_call_id: str,
) -> None:
    output_result = tool_output_result(message)

    assert isinstance(output_result.artifact, artifact_type)
    chunks = tool_data_chunks(tool_call_id, output_result)

    assert len(chunks) == 1
    dumped = chunks[0].model_dump(mode="json", by_alias=True)
    assert dumped["id"] == tool_call_id
    assert "toolCallId" not in dumped["data"]


@pytest.mark.parametrize(
    "message",
    [
        pytest.param(
            _rag_message(
                _rag_artifact(
                    sources=[_rag_source(target=_pdf_target(pageIndices=[True]))]
                )
            ),
            id="rag-page-indices",
        ),
        pytest.param(
            _statement_message(_statement_artifact(statementIndex=True)),
            id="statement-index",
        ),
        pytest.param(
            _statement_message(
                _statement_artifact(target=_pdf_target(pageIndices=["2"]))
            ),
            id="statement-page-indices",
        ),
    ],
)
def test_known_source_artifact_rejects_numeric_coercion(
    message: ToolMessage,
) -> None:
    with pytest.raises(ChatStreamArtifactContractError, match="malformed"):
        tool_output_result(message)


@pytest.mark.parametrize(
    ("message", "error_match"),
    [
        pytest.param(
            _rag_message(_rag_artifact(sources="bad")),
            "artifact.sources must be a list",
            id="rag",
        ),
        pytest.param(
            _rag_message(_rag_artifact(extra=True)),
            "unexpected fields",
            id="rag-extra",
        ),
        pytest.param(
            _rag_message({}),
            "missing required",
            id="rag-missing",
        ),
        pytest.param(
            _statement_message(_statement_artifact(extra=True)),
            "unexpected fields",
            id="statement-search-extra",
        ),
        pytest.param(
            _statement_message(
                {
                    "sources": [
                        {
                            key: value
                            for key, value in _statement_artifact()["sources"][
                                0
                            ].items()  # type: ignore[index,union-attr]
                            if key != "target"
                        }
                    ]
                }
            ),
            "malformed",
            id="statement-search-missing",
        ),
    ],
)
def test_known_source_artifact_rejects_invalid_top_level_shape(
    message: ToolMessage,
    error_match: str,
) -> None:
    with pytest.raises(ChatStreamArtifactContractError, match=error_match):
        tool_output_result(message)


@pytest.mark.parametrize(
    "message",
    [
        pytest.param(
            _rag_message(
                _rag_artifact(
                    sources=[
                        _rag_source(
                            target=_line_target(
                                regions=[
                                    {
                                        "page_index": True,
                                        "bbox_2d": [1, 2, 3, 4],
                                    }
                                ]
                            )
                        )
                    ]
                )
            ),
            id="rag",
        ),
        pytest.param(
            _statement_message(
                _statement_artifact(
                    target=_pdf_target(
                        regions=[{"page_index": 2, "bbox_2d": [1, 2, 3]}]
                    )
                )
            ),
            id="statement-search",
        ),
        pytest.param(
            _read_file_message(
                _read_artifact(
                    source=_read_source(
                        target=_line_target(
                            regions=[{"page_index": 2, "bbox_2d": [1, 2, 3]}]
                        )
                    )
                )
            ),
            id="read-file",
        ),
    ],
)
def test_known_source_artifact_rejects_malformed_preferred_target(
    message: ToolMessage,
) -> None:
    with pytest.raises(ChatStreamArtifactContractError, match="malformed"):
        tool_output_result(message)


def test_error_tool_output_has_no_data_chunks() -> None:
    output_result = ToolOutputResult(
        status="error",
        output="bad",
        tool_name="read_source",
        error_text="bad",
        artifact={"source": None},
    )

    assert tool_data_chunks("call-error", output_result) == ()


def test_known_tool_error_output_with_malformed_artifact_has_no_data_chunks() -> None:
    output_result = tool_output_result(
        ToolMessage(
            content="private provider error",
            name="search_statements",
            tool_call_id="call-error",
            status="error",
            artifact={"target": "not-an-object"},
        )
    )

    assert output_result.status == "error"
    assert tool_data_chunks("call-error", output_result) == ()


def test_non_dict_known_tool_message_artifact_raises() -> None:
    with pytest.raises(ChatStreamArtifactContractError):
        tool_output_result(
            ToolMessage(
                content="ok",
                name="search_statements",
                tool_call_id="call-bad-artifact",
                artifact=["bad"],
            )
        )


def test_search_statements_no_match_returns_empty_envelopes() -> None:
    output_result = tool_output_result(
        ToolMessage(
            content=json.dumps({"matches": []}),
            name="search_statements",
            tool_call_id="call-no-match",
            artifact={"sources": []},
        )
    )

    assert output_result.status == "success"
    assert output_result.output.matches == ()
    assert isinstance(output_result.artifact, StatementSearchSourcesArtifact)
    assert output_result.artifact.sources == ()
    assert tool_data_chunks("call-no-match", output_result) == ()


@pytest.mark.parametrize(
    ("tool_call_id", "output_result", "error_match"),
    [
        pytest.param(
            "call-rag",
            ToolOutputResult(
                status="success",
                output=[],
                tool_name="search_project",
                artifact=None,
            ),
            "parsed RAG",
            id="rag-missing",
        ),
        pytest.param(
            "call-rag",
            ToolOutputResult(
                status="success",
                output=[],
                tool_name="search_project",
                artifact={"sources": []},
            ),
            "parsed RAG",
            id="rag-unparsed",
        ),
        pytest.param(
            "call-statement",
            ToolOutputResult(
                status="success",
                output={"name": "Lemma 4.4"},
                tool_name="search_statements",
                artifact=None,
            ),
            "parsed statement-search",
            id="statement-search-missing",
        ),
        pytest.param(
            "call-statement",
            ToolOutputResult(
                status="success",
                output={"name": "Lemma 4.4"},
                tool_name="search_statements",
                artifact=_statement_artifact(),
            ),
            "parsed statement-search",
            id="statement-search-unparsed",
        ),
        pytest.param(
            "call-read",
            ToolOutputResult(
                status="success",
                output={"document_id": "doc-1"},
                tool_name="read_source",
                artifact={"source": None},
            ),
            "requires admitted output",
            id="read-file-unparsed",
        ),
    ],
)
def test_successful_known_source_output_requires_parsed_artifact_for_data_chunks(
    tool_call_id: str,
    output_result: ToolOutputResult,
    error_match: str,
) -> None:
    with pytest.raises(ChatStreamArtifactContractError, match=error_match):
        tool_data_chunks(tool_call_id, output_result)
