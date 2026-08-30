from __future__ import annotations

import json

import pytest
from langchain_core.messages import ToolMessage

from app.chat.agent.tool.registration import canonicalize_pdf_chat_tool_input
from app.chat.assistant_payloads import (
    RAG_SOURCE_PREVIEW_MAX_CHARS,
    TOOL_DOCUMENT_DISPLAY_MAX_COUNT,
    TOOL_DOCUMENT_TITLE_MAX_CHARS,
    TOOL_RESULT_PREVIEW_MAX_CHARS,
)
from app.chat.context.assistant_metadata import AssistantUiPart as AssistantUiPartV4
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


def _statement_output() -> dict[str, object]:
    location = {
        "start_line": 20,
        "end_line": 22,
        "start_offset": None,
        "end_offset": None,
    }
    return {
        "document_id": "doc-1",
        "document_title": "Doc One",
        "name": "Lemma 4.4",
        "statement": "A lemma.",
        "proof": None,
        "markdown_location": location,
        "proof_markdown_location": location,
        "equations": [],
        "references": [],
        "used_by": [],
        "name_resolution": {
            "method": "exact",
            "type_match_method": None,
            "ambiguous": False,
            "candidate_count": 1,
        },
    }


def _retrieval_output() -> list[dict[str, object]]:
    return [
        {
            "document_id": "doc-1",
            "document_title": "Doc One",
            "document_ref": "D1",
            "chunk_id": "chunk_001",
            "source_ref": "chunk_001",
            "citation_id": "doc-1:chunk:chunk_001",
            "score": 0.9,
            "text": "Chunk preview",
            "markdown_location": {
                "start_line": 20,
                "end_line": 30,
                "start_offset": None,
                "end_offset": None,
            },
            "statements": [],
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
        "target": _line_target(),
        "snippet": "Chunk preview",
    }
    return source | overrides


def _rag_artifact(**overrides: object) -> dict[str, object]:
    artifact: dict[str, object] = {"sources": []}
    return artifact | overrides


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
    artifact: dict[str, object] = {"source": _read_source()}
    return artifact | overrides


def _statement_artifact(**overrides: object) -> dict[str, object]:
    artifact: dict[str, object] = {
        "citationId": "doc-1:statement:4",
        "documentId": "doc-1",
        "title": "Doc One",
        "statementIndex": 4,
        "name": "Lemma 4.4",
        "target": _pdf_target(),
    }
    return artifact | overrides


def _rag_message(artifact: object) -> ToolMessage:
    return ToolMessage(
        content=json.dumps(_retrieval_output()),
        name="retrieve_project_context",
        tool_call_id="call-rag",
        artifact=artifact,
    )


def _statement_message(artifact: object) -> ToolMessage:
    return ToolMessage(
        content=json.dumps(_statement_output()),
        name="statement_search",
        tool_call_id="call-statement",
        artifact=artifact,
    )


def _read_file_message(artifact: object) -> ToolMessage:
    return ToolMessage(
        content=json.dumps(
            {
                "document_id": "doc-1",
                "title": "Doc One",
                "line_numbering": "1-indexed",
                "offset": 20,
                "limit": 10,
                "total_lines": 30,
                "start_line": 20,
                "end_line": 29,
                "has_more": True,
                "next_offset": 30,
                "truncated_by": "line_limit",
                "text": "00020 | Chunk preview",
            }
        ),
        name="read_file",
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
                        "reference": {
                            "source": "stacks",
                            "article": "descent.tex",
                            "offset": 12,
                        },
                        "title": "Descent",
                        "chunk": "Synthetic lemma fixture text.",
                        "source_ref": "ext_001",
                    }
                ],
            },
            {
                "source": "nlab",
                "status": "error",
                "results": [],
                "error_code": "source_temporarily_unavailable",
                "retryable": True,
            },
            {
                "source": "wikipedia",
                "status": "success",
                "results": [
                    {
                        "reference": {
                            "source": "wikipedia",
                            "article": "Zeta_widget_(fixture)",
                            "offset": 1,
                        },
                        "title": "Zeta widget (fixture)",
                        "chunk": "A model has an identity $e$.",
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
                "exact_model_visible_text": "Synthetic lemma fixture text.",
                "canonical_text": "Lemma. [[Exact source|Exact source text]].",
                "display_markdown": "**Synthetic lemma.** Fixture text.",
                "result_kind": "search",
                "source_ref": "ext_001",
                "start_offset": 12,
                "end_offset": 54,
                "canonical_source_length": 57,
            },
            {
                "source": "wikipedia",
                "article_id": "wikipedia:signed-article",
                "upstream_source_key": "A/Zeta_widget_(fixture)",
                "title": "Zeta widget (fixture)",
                "canonical_url": "https://en.wikipedia.org/wiki/Zeta_widget_(fixture)",
                "section_label_or_tag": None,
                "exact_model_visible_text": "A model has an identity $e$.",
                "canonical_text": "A model has an identity $e$.",
                "display_markdown": "A model has an identity $e$.",
                "result_kind": "search",
            },
        ]
    }
    message = _reference_message(
        tool_name="external_source_search", content=content, artifact=artifact
    )
    assert "canonical_url" not in message.content
    assert "upstream_source_key" not in message.content
    assert "score" not in message.content

    result = tool_output_result(message)
    chunks = tool_data_chunks("call-external_source_search", result)

    assert len(chunks) == 1
    assert chunks[0].type == "data-external-source-tool-result"
    assert chunks[0].data.entries[0].canonical_url.endswith("/Z0HT")
    assert chunks[0].data.entries[0].exact_model_visible_text == (
        "Synthetic lemma fixture text."
    )
    assert chunks[0].data.entries[0].canonical_text == (
        "Lemma. [[Exact source|Exact source text]]."
    )
    assert chunks[0].data.entries[0].source_ref == "ext_001"
    assert chunks[0].data.entries[0].start_offset == 12
    assert chunks[0].data.entries[0].end_offset == 54
    assert chunks[0].data.entries[1].upstream_source_key == (
        "A/Fixture_Zeta_widget_(fixture)"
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
                "content": "Synthetic lemma fixture text.",
                "previewMarkdown": "**Synthetic lemma.** Fixture text.",
                "sourceRef": "ext_001",
            },
            {
                "source": "wikipedia",
                "source_key": "A/Zeta_widget_(fixture)",
                "title": "Zeta widget (fixture)",
                "canonical_url": "https://en.wikipedia.org/wiki/Zeta_widget_(fixture)",
                "content": "A model has an identity $e$.",
                "previewMarkdown": "A model has an identity $e$.",
            },
        ],
        "source_statuses": [
            {"source": "stacks", "status": "success"},
            {"source": "nlab", "status": "error"},
            {"source": "wikipedia", "status": "success"},
        ],
    }


def test_live_local_artifact_cannot_omit_citation_locator() -> None:
    content = {
        "sources": [
            {
                "source": "nlab",
                "status": "success",
                "results": [
                    {
                        "reference": {
                            "source": "nlab",
                            "article": "pages/fixture-sheaf.md",
                            "offset": 1,
                        },
                        "title": "Sheaf",
                        "chunk": "Exact text.",
                        "source_ref": "ext_001",
                    }
                ],
            }
        ]
    }
    artifact = {
        "entries": [
            {
                "source": "nlab",
                "article_id": "nlab:pages%2Ffixture-sheaf.md",
                "upstream_source_key": "pages/fixture-sheaf.md",
                "title": "Sheaf",
                "canonical_url": "https://ncatlab.org/nlab/show/Fixture+sheaf",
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
                tool_name="external_source_search",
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
        "upstream_source_key": "Fixture_Zeta_widget_(fixture)",
        "title": "Fixture Group",
        "canonical_url": "https://en.wikipedia.org/wiki/Fixture_Zeta_widget_(fixture)",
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
                tool_name="external_source_search",
                content={"sources": []},
                artifact={"entries": [entry]},
            )
        )


def test_reference_artifact_rejects_internal_metadata() -> None:
    with pytest.raises(ChatStreamArtifactContractError, match="unexpected fields"):
        tool_output_result(
            _reference_message(
                tool_name="external_source_fetch",
                content={
                    "source": "nlab",
                    "article": "pages/sheaf/content.md",
                    "title": "Sheaf",
                    "content_type": "external_source_markdown",
                    "line_numbering": "1-indexed",
                    "offset": 1,
                    "limit": 200,
                    "total_lines": 1,
                    "start_line": 1,
                    "end_line": 1,
                    "has_more": False,
                    "next_offset": None,
                    "truncated_by": None,
                    "text": "00001 | Exact text",
                },
                artifact={"entries": [], "database_id": 42},
            )
        )


def test_arxiv_read_artifact_survives_stream_persistence_exactly() -> None:
    exact_text = "## Main theorem\n\nFor every $x$, exact source text."
    message = _reference_message(
        tool_name="arxiv_read",
        content={
            "versioned_arxiv_id": "2012.40076v2",
            "title": "Exact Paper",
            "content": exact_text,
            "section_id": "section-2",
            "section_title": "Main theorem",
            "renderer": "ar5iv",
            "canonical_abstract_url": "https://arxiv.org/abs/2012.40076v2",
            "next_cursor": None,
            "sections": [],
        },
        artifact={
            "entries": [
                {
                    "source": "arxiv",
                    "article_id": "2012.40076v2",
                    "upstream_source_key": "2012.40076v2",
                    "title": "Exact Paper",
                    "canonical_url": "https://arxiv.org/abs/2012.40076v2",
                    "section_label_or_tag": "Main theorem",
                    "exact_model_visible_text": exact_text,
                    "canonical_text": exact_text,
                    "display_markdown": exact_text,
                    "result_kind": "fetch",
                    "renderer": "ar5iv",
                }
            ]
        },
    )
    output_result = tool_output_result(message)
    chunks = tool_data_chunks("call-arxiv_read", output_result)
    state = AssistantStreamState()
    state.start_tool_call(
        tool_call_id="call-arxiv_read",
        tool_name="arxiv_read",
        tool_input=canonicalize_pdf_chat_tool_input(
            tool_name="arxiv_read",
            tool_input={"versioned_arxiv_id": "2012.40076v2"},
        ),
        title="Reading arXiv paper",
    )
    state.complete_tool_call(
        tool_call_id="call-arxiv_read",
        output_result=output_result,
        data_chunks=chunks,
    )

    persisted = _dump_parts(state.completed().persisted_ui_parts)
    artifact_part = next(
        part for part in persisted if part["type"] == "data-external-source-tool-result"
    )
    entry = artifact_part["data"]["entries"][0]  # type: ignore[index]
    assert entry["exact_model_visible_text"] == exact_text
    assert entry["article_id"] == "2012.40076v2"
    assert entry["canonical_url"] == "https://arxiv.org/abs/2012.40076v2"
    assert entry["renderer"] == "ar5iv"
    assert entry["display_markdown"] == exact_text


def test_statement_search_data_part_persists_compact_artifact() -> None:
    artifact = _statement_artifact()
    output_result = tool_output_result(_statement_message(artifact))

    assert isinstance(output_result.artifact, StatementSearchSourcesArtifact)
    chunks = tool_data_chunks("call-statement", output_result)
    state = AssistantStreamState()
    state.append_reasoning_delta("before tool")
    state.start_tool_call(
        tool_call_id="call-statement",
        tool_name="statement_search",
        tool_input=canonicalize_pdf_chat_tool_input(
            tool_name="statement_search", tool_input={"query": "lemma"}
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
    assert chunks[0].id == "call-statement"
    assert committed.emitted_text == "answer"
    assert _dump_parts(committed.persisted_ui_parts) == [
        {"type": "reasoning", "text": "before tool", "state": "done"},
        {
            "type": "tool-statement_search",
            "toolCallId": "call-statement",
            "title": "Using statement search",
            "state": "output-available",
            "input": {"summary": "Query: lemma"},
        },
        {
            "type": "data-statement-search-source",
            "id": "call-statement",
            "data": {
                **artifact,
                "snippet": "A lemma.",
                "name_resolution": {
                    "method": "exact",
                    "type_match_method": None,
                    "ambiguous": False,
                    "candidate_count": 1,
                },
            },
        },
        {"type": "reasoning", "text": "after tool", "state": "done"},
        {"type": "text", "text": "answer", "state": "done"},
    ]


def test_rag_sources_data_part_persists_compact_artifact() -> None:
    artifact = _rag_artifact(sources=[_rag_source()])
    output_result = tool_output_result(_rag_message(artifact))

    assert isinstance(output_result.artifact, RagSourcesArtifact)
    chunks = tool_data_chunks("call-rag", output_result)
    state = AssistantStreamState()
    state.start_tool_call(
        tool_call_id="call-rag",
        tool_name="retrieve_project_context",
        tool_input=canonicalize_pdf_chat_tool_input(
            tool_name="retrieve_project_context", tool_input={"query": "context"}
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
    assert chunks[0].id == "call-rag"
    assert _dump_parts(committed.persisted_ui_parts) == [
        {
            "type": "tool-retrieve_project_context",
            "toolCallId": "call-rag",
            "title": "Retrieving context",
            "state": "output-available",
            "input": {"summary": "Query: context"},
        },
        {
            "type": "data-rag-sources",
            "id": "call-rag",
            "data": artifact,
        },
    ]


def test_rag_companion_targets_survive_stream_persistence_without_merging() -> None:
    companions = [
        {
            "statementIndex": 7,
            "name": "Theorem 4.5",
            "partKind": "proof",
            "target": _line_target(
                regions=[{"page_index": 5, "bbox_2d": [5, 6, 7, 8]}]
            ),
        },
        {
            "statementIndex": 7,
            "name": "Theorem 4.5",
            "partKind": "proof",
            "target": _pdf_target(
                pageIndices=[6],
                regions=[{"page_index": 6, "bbox_2d": [9, 10, 11, 12]}],
            ),
        },
        {
            "statementIndex": 8,
            "name": "Lemma 4.6",
            "partKind": "statement",
            "target": None,
        },
    ]
    artifact = _rag_artifact(sources=[_rag_source(companions=companions)])

    output_result = tool_output_result(_rag_message(artifact))
    chunks = tool_data_chunks("call-rag", output_result)
    state = AssistantStreamState()
    state.start_tool_call(
        tool_call_id="call-rag",
        tool_name="retrieve_project_context",
        tool_input=canonicalize_pdf_chat_tool_input(
            tool_name="retrieve_project_context", tool_input={"query": "context"}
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


def test_checkpointed_read_file_content_type_remains_admissible() -> None:
    message = _read_file_message({"source": None})
    payload = json.loads(message.content)
    payload["content_type"] = "ocr_markdown"
    message.content = json.dumps(payload)

    output_result = tool_output_result(message)

    assert output_result.status == "success"
    assert output_result.output.content_type == "ocr_markdown"
    assert "content_type" not in output_result.output.model_dump(mode="json")


def test_project_document_tool_output_admits_bounded_result() -> None:
    message = ToolMessage(
        content=json.dumps(
            {
                "documents": [
                    {"id": "doc-1", "title": "Notes", "status": "fully_indexed"}
                ],
                "truncated": True,
            }
        ),
        name="list_project_documents",
        tool_call_id="call-list",
    )
    output_result = tool_output_result(message)

    assert output_result.output.documents[0].title == "Notes"
    assert output_result.output.truncated is True

    chunks = tool_data_chunks("call-list", output_result)
    assert len(chunks) == 1
    assert chunks[0].type == "data-project-documents-result"
    assert chunks[0].data.model_dump(mode="json") == {
        "document_count": 1,
        "documents": [{"title": "Notes", "status": "fully_indexed"}],
        "omitted_count": 0,
        "truncated": True,
    }
    assert "doc-1" not in chunks[0].model_dump_json()


def test_display_projections_enforce_independent_preview_and_listing_bounds() -> None:
    documents = [
        {
            "id": f"private-doc-{index}",
            "title": f"Document {index} " + ("x" * 300),
            "status": "fully_indexed",
        }
        for index in range(7)
    ]
    list_result = tool_output_result(
        ToolMessage(
            content=json.dumps({"documents": documents, "truncated": False}),
            name="list_project_documents",
            tool_call_id="call-list-bounded",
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
    statement_output["statement"] = "s" * 2_000
    statement_result = tool_output_result(
        ToolMessage(
            content=json.dumps(statement_output),
            name="statement_search",
            tool_call_id="call-statement-bounded",
            artifact=_statement_artifact(
                title="t" * 300,
                name="n" * 300,
            ),
        )
    )
    statement_chunk = tool_data_chunks("call-statement-bounded", statement_result)[0]

    assert statement_chunk.type == "data-statement-search-source"
    assert statement_chunk.data.snippet is not None
    assert len(statement_chunk.data.snippet) == TOOL_RESULT_PREVIEW_MAX_CHARS
    assert statement_chunk.data.snippet.endswith("…")
    assert len(statement_chunk.data.title) == TOOL_DOCUMENT_TITLE_MAX_CHARS
    assert len(statement_chunk.data.name) == TOOL_DOCUMENT_TITLE_MAX_CHARS

    rag_result = tool_output_result(
        _rag_message(
            _rag_artifact(
                sources=[
                    _rag_source(
                        title="r" * 300,
                        snippet="p" * 1_000,
                    )
                ]
            )
        )
    )
    rag_chunk = tool_data_chunks("call-rag-bounded", rag_result)[0]
    assert rag_chunk.type == "data-rag-sources"
    assert len(rag_chunk.data.sources[0].title) == TOOL_DOCUMENT_TITLE_MAX_CHARS
    assert rag_chunk.data.sources[0].snippet is not None
    assert len(rag_chunk.data.sources[0].snippet) == RAG_SOURCE_PREVIEW_MAX_CHARS


def test_display_projection_bounds_count_non_bmp_code_points() -> None:
    symbol = "𝛑"
    exact_title = symbol * TOOL_DOCUMENT_TITLE_MAX_CHARS
    exact_rag_preview = symbol * RAG_SOURCE_PREVIEW_MAX_CHARS
    rag_result = tool_output_result(
        _rag_message(
            _rag_artifact(
                sources=[
                    _rag_source(title=exact_title, snippet=exact_rag_preview),
                ]
            )
        )
    )
    rag_chunk = tool_data_chunks("call-rag-unicode", rag_result)[0]
    assert rag_chunk.data.sources[0].title == exact_title
    assert rag_chunk.data.sources[0].snippet == exact_rag_preview

    truncated_rag = tool_data_chunks(
        "call-rag-unicode-over",
        tool_output_result(
            _rag_message(
                _rag_artifact(
                    sources=[_rag_source(snippet=symbol * 321)],
                )
            )
        ),
    )[0]
    truncated_snippet = truncated_rag.data.sources[0].snippet
    assert truncated_snippet is not None
    assert len(truncated_snippet) == RAG_SOURCE_PREVIEW_MAX_CHARS
    assert truncated_snippet.endswith("…")

    statement_output = _statement_output()
    statement_output["statement"] = symbol * TOOL_RESULT_PREVIEW_MAX_CHARS
    statement_chunk = tool_data_chunks(
        "call-statement-unicode",
        tool_output_result(
            ToolMessage(
                content=json.dumps(statement_output),
                name="statement_search",
                tool_call_id="call-statement-unicode",
                artifact=_statement_artifact(title=exact_title, name=exact_title),
            )
        ),
    )[0]
    assert statement_chunk.data.title == exact_title
    assert statement_chunk.data.name == exact_title
    assert statement_chunk.data.snippet == symbol * TOOL_RESULT_PREVIEW_MAX_CHARS

    read_output = {
        "document_id": "doc-1",
        "title": exact_title,
        "content_type": "ocr_markdown",
        "line_numbering": "1-indexed",
        "offset": 1,
        "limit": 1,
        "total_lines": 1,
        "start_line": 1,
        "end_line": 1,
        "has_more": False,
        "next_offset": None,
        "truncated_by": None,
        "text": symbol * (TOOL_RESULT_PREVIEW_MAX_CHARS + 1),
    }
    read_chunk = tool_data_chunks(
        "call-read-unicode",
        tool_output_result(
            ToolMessage(
                content=json.dumps(read_output),
                name="read_file",
                tool_call_id="call-read-unicode",
                artifact={"source": None},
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
                    key: value
                    for key, value in _statement_artifact().items()
                    if key != "target"
                }
            ),
            "missing required",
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
        tool_name="read_file",
        error_text="bad",
        artifact={"source": None},
    )

    assert tool_data_chunks("call-error", output_result) == ()


def test_known_tool_error_output_with_malformed_artifact_has_no_data_chunks() -> None:
    output_result = tool_output_result(
        ToolMessage(
            content="private provider error",
            name="statement_search",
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
                name="statement_search",
                tool_call_id="call-bad-artifact",
                artifact=["bad"],
            )
        )


def test_statement_search_no_match_allows_null_output_and_artifact() -> None:
    output_result = tool_output_result(
        ToolMessage(
            content="null",
            name="statement_search",
            tool_call_id="call-no-match",
            artifact=None,
        )
    )

    assert output_result.status == "success"
    assert output_result.output is None
    assert output_result.artifact is None
    assert tool_data_chunks("call-no-match", output_result) == ()


@pytest.mark.parametrize(
    ("tool_call_id", "output_result", "error_match"),
    [
        pytest.param(
            "call-rag",
            ToolOutputResult(
                status="success",
                output=[],
                tool_name="retrieve_project_context",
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
                tool_name="retrieve_project_context",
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
                tool_name="statement_search",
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
                tool_name="statement_search",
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
                tool_name="read_file",
                artifact={"source": None},
            ),
            "parsed read citation",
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
