from __future__ import annotations

from types import MappingProxyType
from uuid import UUID, uuid4

import pytest
from pydantic import StrictStr, TypeAdapter, ValidationError

from app.chat.assistant_payloads import (
    AssistantSearchArxivInput,
    AssistantNoToolInput,
    AssistantReadSourceInput,
    AssistantLsInput,
    AssistantReadFileInput,
    AssistantWriteFileInput,
    AssistantEditFileInput,
    AssistantGrepInput,
    AssistantTaskInput,
    AssistantWriteTodosInput,
    AssistantSearchExternalSourcesInput,
    AssistantExternalSourceArtifactEntry,
    AssistantExternalSourceToolDisplayData,
    AssistantSearchProjectInput,
    AssistantSearchStatementsInput,
    AssistantToolInput,
    PDF_CHAT_TOOL_INPUT_TYPES,
    TOOL_ERROR_TEXT_MAX_CHARS,
    TOOL_INPUT_SUMMARY_MAX_CHARS,
    compact_tool_input_summary,
)
from app.chat.context.assistant_metadata import (
    MAX_ASSISTANT_ACTIVITY_DURATION_MS,
    AssistantMessageMetadata,
    AssistantRagCitationSource,
    AssistantRagSourcesData,
    AssistantRagSourcesPart,
    AssistantTextPart,
    AssistantReasoningPart,
    assistant_tool_input_part,
    assistant_tool_output_part,
    assistant_metadata_to_storage,
)
from app.chat.enums import ChatMessageRole
from app.chat.message_parts import assistant_message_parts, message_parts_from_storage
from app.external_sources.errors import ExternalSourceInvariantError
from app.chat.public_metadata import (
    CurrentChatMessageMetadataInvalidError,
    PublicChatMessageMetadata,
    PublicStatementMentionOccurrence,
    PublicUiPart,
    project_public_assistant_metadata,
    project_public_chat_message_metadata,
    project_public_external_source_data,
    project_public_message_parts,
)


ASSISTANT_MESSAGE_ID = UUID("00000000-0000-4000-8000-000000002030")


def _checkpoint_id() -> str:
    return "private-checkpoint"


def _public_dump(
    metadata: AssistantMessageMetadata,
) -> dict[str, object]:
    projected_metadata = project_public_chat_message_metadata(
        message_id=ASSISTANT_MESSAGE_ID,
        role=ChatMessageRole.ai,
        metadata=assistant_metadata_to_storage(metadata),
    )
    dumped = (
        projected_metadata.model_dump(mode="json", by_alias=True)
        if projected_metadata is not None
        else {}
    )
    document = assistant_message_parts(
        message_id=ASSISTANT_MESSAGE_ID,
        ui_parts=metadata.ui_parts,
    )
    dumped["ui_parts"] = [
        part.model_dump(mode="json", by_alias=True)
        for part in project_public_message_parts(document)
    ]
    return dumped


def _rag_source() -> AssistantRagCitationSource:
    return AssistantRagCitationSource.model_validate(
        {
            "citationId": "doc-1:chunk:chunk-1",
            "sourceRef": "chunk-1",
            "documentId": "doc-1",
            "chunkId": "chunk-1",
            "rank": 1,
            "score": 0.9,
            "markdownLocation": {
                "start_line": 1,
                "end_line": 2,
                "start_offset": None,
                "end_offset": None,
            },
            "title": "Notes",
            "target": {
                "kind": "lines",
                "regions": [
                    {
                        "page_index": 0,
                        "bbox_2d": [1, 2, 3, 4],
                        "global_line_index": 0,
                    }
                ],
            },
            "snippet": None,
        }
    )


@pytest.mark.parametrize(
    "invalid_duration",
    [True, 1.5, -1, MAX_ASSISTANT_ACTIVITY_DURATION_MS + 1],
)
def test_assistant_reasoning_duration_is_a_strict_bounded_integer(
    invalid_duration: object,
) -> None:
    with pytest.raises(ValidationError):
        AssistantReasoningPart.model_validate(
            {
                "type": "reasoning",
                "text": "Bounded thought",
                "state": "done",
                "duration_ms": invalid_duration,
            }
        )


def test_timed_assistant_metadata_requires_complete_consistent_activity_timing() -> (
    None
):
    reasoning = AssistantReasoningPart(
        type="reasoning",
        text="Timed thought",
        state="done",
        duration_ms=18,
    )
    with pytest.raises(ValidationError, match="requires segment durations"):
        AssistantMessageMetadata(ui_parts=(reasoning,), checkpoint_id=_checkpoint_id())
    with pytest.raises(ValidationError, match="cannot exceed"):
        AssistantMessageMetadata(
            ui_parts=(reasoning,),
            checkpoint_id=_checkpoint_id(),
            activity_segment_durations_ms=(17,),
        )
    with pytest.raises(ValidationError, match="require reasoning or tool activity"):
        AssistantMessageMetadata(
            ui_parts=(AssistantTextPart(type="text", text="Answer", state="done"),),
            checkpoint_id=_checkpoint_id(),
            activity_segment_durations_ms=(17,),
        )


def test_timed_assistant_metadata_projects_segment_and_part_durations() -> None:
    metadata = AssistantMessageMetadata(
        ui_parts=(
            AssistantReasoningPart(
                type="reasoning",
                text="Timed thought",
                state="done",
                duration_ms=18,
            ),
            AssistantTextPart(type="text", text="Answer", state="done"),
        ),
        checkpoint_id=_checkpoint_id(),
        activity_segment_durations_ms=(42,),
    )

    assert _public_dump(metadata) == {
        "ui_parts": [
            {
                "type": "reasoning",
                "id": f"part-{ASSISTANT_MESSAGE_ID}-0",
                "text": "Timed thought",
                "state": "done",
                "duration_ms": 18,
            },
            {
                "type": "text",
                "id": f"part-{ASSISTANT_MESSAGE_ID}-1",
                "text": "Answer",
                "state": "done",
            },
        ],
        "activity_segment_durations_ms": [42],
    }


def test_activity_segment_duration_count_matches_text_separated_work() -> None:
    parts = (
        AssistantReasoningPart(
            type="reasoning",
            text="First thought",
            state="done",
            duration_ms=4,
        ),
        AssistantReasoningPart(
            type="reasoning",
            text="Shorter follow-up thought",
            state="done",
            duration_ms=2,
        ),
        AssistantTextPart(type="text", text="Intermediate response", state="done"),
        AssistantReasoningPart(
            type="reasoning",
            text="Second thought",
            state="done",
            duration_ms=5,
        ),
    )

    with pytest.raises(ValidationError, match="duration count must match"):
        AssistantMessageMetadata(
            ui_parts=parts,
            checkpoint_id=_checkpoint_id(),
            activity_segment_durations_ms=(9,),
        )

    for durations in ((3, 5), (4, 4)):
        with pytest.raises(ValidationError, match="cannot exceed"):
            AssistantMessageMetadata(
                ui_parts=parts,
                checkpoint_id=_checkpoint_id(),
                activity_segment_durations_ms=durations,
            )

    metadata = AssistantMessageMetadata(
        ui_parts=parts,
        checkpoint_id=_checkpoint_id(),
        activity_segment_durations_ms=(4, 5),
    )
    assert metadata.activity_segment_durations_ms == (4, 5)


def test_reasoning_without_duration_is_rejected() -> None:
    with pytest.raises(ValidationError, match="duration_ms"):
        AssistantReasoningPart.model_validate(
            {
                "type": "reasoning",
                "text": "Untimed thought",
                "state": "done",
            }
        )


def test_read_source_preserves_exact_reference_and_bounds_display_summary() -> None:
    reference = " Fixture notes on café widgets " + "x" * 300 + ".pdf "
    tool_input = AssistantReadSourceInput(source="project", reference=reference)
    assert tool_input.reference == reference
    summary = compact_tool_input_summary(tool_input)
    assert len(summary.summary) == TOOL_INPUT_SUMMARY_MAX_CHARS
    assert summary.summary.endswith("…")


def test_read_source_summary_distinguishes_continuation_windows() -> None:
    first = compact_tool_input_summary(
        AssistantReadSourceInput(source="arxiv", reference="2012.40071v1")
    )
    continued = compact_tool_input_summary(
        AssistantReadSourceInput(
            source="arxiv",
            reference="2012.40071v1",
            offset=201,
            limit=50,
        )
    )

    assert first.summary == (
        "2012.40071v1 (arxiv), starting at line 1, up to 200 lines"
    )
    assert continued.summary == (
        "2012.40071v1 (arxiv), starting at line 201, up to 50 lines"
    )


@pytest.mark.parametrize(
    "retired_type", ["tool-external_source_fetch", "tool-arxiv_read"]
)
def test_current_history_rejects_retired_reader_parts(retired_type: str) -> None:
    with pytest.raises(ValidationError):
        TypeAdapter(PublicUiPart).validate_python(
            {
                "id": "reader-part",
                "type": retired_type,
                "toolCallId": "reader-call",
                "state": "output-available",
                "input": {"summary": "Reading source"},
                "title": "Reading source",
            }
        )


def _located_external_entry(
    *, canonical_url: str = "https://ncatlab.org/nlab/show/Fixture+Topic"
) -> AssistantExternalSourceArtifactEntry:
    return AssistantExternalSourceArtifactEntry(
        source="nlab",
        article_id="nlab:pages%2Ffixture-topic.md",
        upstream_source_key="pages/fixture-topic.md",
        title="Fixture Topic",
        canonical_url=canonical_url,
        section_label_or_tag=None,
        exact_model_visible_text="A topic is local data with gluing.",
        canonical_text="A topic is local data with gluing.",
        display_markdown="A **topic** is local data with gluing.",
        result_kind="search",
        source_ref="ext_001",
        start_offset=10,
        end_offset=44,
        canonical_source_length=44,
    )


def test_public_external_source_adds_only_exact_citation_locator_fields() -> None:
    projected = project_public_external_source_data(
        AssistantExternalSourceToolDisplayData(
            result_kind="search",
            entries=(_located_external_entry(),),
        )
    )

    assert projected.model_dump(mode="json", by_alias=True) == {
        "entries": [
            {
                "source": "nlab",
                "source_key": "pages/fixture-topic.md",
                "title": "Fixture Topic",
                "canonical_url": "https://ncatlab.org/nlab/show/Fixture+Topic",
                "content": "A topic is local data with gluing.",
                "previewMarkdown": "A **topic** is local data with gluing.",
                "sourceRef": "ext_001",
            }
        ],
        "source_statuses": [],
    }


def test_public_external_source_identity_does_not_expose_canonical_renderer_input() -> (
    None
):
    canonical = "Visible <svg><path d='hidden'/></svg> source"
    artifact = _located_external_entry().model_copy(
        update={
            "exact_model_visible_text": "Visible source",
            "canonical_text": canonical,
            "start_offset": 0,
            "end_offset": len(canonical),
            "canonical_source_length": len(canonical),
        }
    )

    projected = project_public_external_source_data(
        AssistantExternalSourceToolDisplayData(
            result_kind="search",
            entries=(artifact,),
        )
    )

    entry = projected.model_dump(mode="json", by_alias=True)["entries"][0]
    assert entry["content"] == "Visible source"
    assert entry["previewMarkdown"] == "A **topic** is local data with gluing."
    assert "documentRenderRef" not in entry
    assert "chunkFocusRef" not in entry
    assert "rendererContentDigest" not in entry
    assert "startOffset" not in entry
    assert "endOffset" not in entry
    assert canonical not in entry.values()


@pytest.mark.parametrize("display_markdown", [None, "", " \n\t"])
def test_retained_external_source_rejects_missing_or_blank_display_markdown(
    display_markdown: str | None,
) -> None:
    fields = _located_external_entry().model_dump(mode="python")
    if display_markdown is None:
        fields.pop("display_markdown")
    else:
        fields["display_markdown"] = display_markdown

    with pytest.raises(ValidationError, match="display_markdown"):
        AssistantExternalSourceToolDisplayData.model_validate(
            {"result_kind": "search", "entries": [fields]}
        )


def test_public_external_source_rechecks_canonical_source_upper_bound() -> None:
    invalid = AssistantExternalSourceArtifactEntry.model_construct(
        **{
            **_located_external_entry().model_dump(mode="python"),
            "end_offset": 44,
            "canonical_source_length": 43,
        }
    )

    with pytest.raises(ExternalSourceInvariantError, match="canonical source"):
        project_public_external_source_data(
            AssistantExternalSourceToolDisplayData.model_construct(
                result_kind="search",
                entries=(invalid,),
                source_statuses=(),
            )
        )


@pytest.mark.parametrize(
    "canonical_url",
    [
        "javascript:alert(1)",
        "http://ncatlab.org/nlab/show/Fixture+Topic",
        "https://ncatlab.org.evil.test/nlab/show/Fixture+Topic",
        "https://user:secret@ncatlab.org/nlab/show/Fixture+Topic",
    ],
)
def test_public_external_source_rejects_untrusted_canonical_url(
    canonical_url: str,
) -> None:
    with pytest.raises(ExternalSourceInvariantError, match="canonical URL"):
        project_public_external_source_data(
            AssistantExternalSourceToolDisplayData(
                result_kind="search",
                entries=(_located_external_entry(canonical_url=canonical_url),),
            )
        )


def test_public_human_selections_project_only_card_and_navigation_fields() -> None:
    document_id = str(uuid4())
    stored = {
        "selections": [
            {
                "document_id": document_id,
                "document_title": "Notes",
                "pages": [
                    {
                        "page_index": 1,
                        "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
                    }
                ],
                "selected_text": "Selected theorem",
            }
        ],
    }

    projected = project_public_chat_message_metadata(
        message_id=uuid4(),
        role=ChatMessageRole.human,
        metadata=stored,
    )

    assert projected is not None
    assert projected.model_dump(mode="json") == {
        "selections": [
            {
                "document_id": document_id,
                "document_title": "Notes",
                "pages": [
                    {
                        "page_index": 1,
                        "rects": [{"x0": 1.0, "y0": 2.0, "x1": 3.0, "y1": 4.0}],
                    }
                ],
                "text": "Selected theorem",
                "selected_text": "Selected theorem",
                "comment": None,
            }
        ]
    }


@pytest.mark.parametrize(
    "metadata",
    [
        {},
        {"unowned": []},
        {"selections": []},
        {"selections": [], "unowned": True},
        MappingProxyType({"selections": []}),
    ],
)
def test_human_metadata_accepts_only_exact_dict_selection_shape(
    metadata: object,
) -> None:
    with pytest.raises(CurrentChatMessageMetadataInvalidError):
        project_public_chat_message_metadata(
            message_id=uuid4(),
            role=ChatMessageRole.human,
            metadata=metadata,
        )


def test_human_metadata_null_is_the_canonical_no_selection_shape() -> None:
    assert (
        project_public_chat_message_metadata(
            message_id=uuid4(),
            role=ChatMessageRole.human,
            metadata=None,
        )
        is None
    )


def test_compact_assistant_content_preserves_exact_whitespace() -> None:
    metadata = AssistantMessageMetadata(
        ui_parts=(
            AssistantTextPart(type="text", text="  exact answer\n", state="done"),
        ),
        checkpoint_id=_checkpoint_id(),
    )

    assert _public_dump(metadata) == {
        "ui_parts": [
            {
                "type": "text",
                "id": f"part-{ASSISTANT_MESSAGE_ID}-0",
                "text": "  exact answer\n",
                "state": "done",
            }
        ]
    }


def test_current_completed_tool_part_missing_summary_is_not_publicly_admitted() -> None:
    with pytest.raises(ValidationError):
        TypeAdapter(PublicUiPart).validate_python(
            {
                "id": "tool-part-1",
                "type": "tool-search_statements",
                "toolCallId": "statement-missing-summary",
                "state": "output-available",
                "title": "Using statement search",
            }
        )


def test_new_completed_tool_part_retains_only_bounded_input_summary() -> None:
    pending = assistant_tool_input_part(
        tool_name="search_statements",
        tool_call_id="statement-current",
        tool_input=AssistantSearchStatementsInput(
            query="Theorem 4.5",
            document_id="e0a5a4a8-6f71-48c8-b91d-33ac8d004733",
        ),
        title="Using statement search",
    )
    completed = assistant_tool_output_part(pending, error_text=None)
    metadata = AssistantMessageMetadata(
        ui_parts=(completed,),
        checkpoint_id=_checkpoint_id(),
        activity_segment_durations_ms=(1,),
    )

    dumped = _public_dump(metadata)

    assert dumped == {
        "ui_parts": [
            {
                "type": "tool-search_statements",
                "id": f"part-{ASSISTANT_MESSAGE_ID}-0",
                "toolCallId": "statement-current",
                "state": "output-available",
                "title": "Using statement search",
                "input": {"summary": "Query: Theorem 4.5"},
            }
        ],
        "activity_segment_durations_ms": [1],
    }
    assert all("output" not in part for part in dumped["ui_parts"])
    assert "document_id" not in str(dumped)


def test_new_failed_tool_part_retains_summary_and_safe_error_only() -> None:
    pending = assistant_tool_input_part(
        tool_name="search_statements",
        tool_call_id="statement-failed",
        tool_input=AssistantSearchStatementsInput(
            query="Theorem 4.5",
            document_id="e0a5a4a8-6f71-48c8-b91d-33ac8d004733",
        ),
        title="Using statement search",
    )
    completed = assistant_tool_output_part(
        pending,
        error_text="Unable to complete this tool call.",
    )
    metadata = AssistantMessageMetadata(
        ui_parts=(completed,),
        checkpoint_id=_checkpoint_id(),
        activity_segment_durations_ms=(1,),
    )

    dumped = _public_dump(metadata)

    assert dumped == {
        "ui_parts": [
            {
                "type": "tool-search_statements",
                "id": f"part-{ASSISTANT_MESSAGE_ID}-0",
                "toolCallId": "statement-failed",
                "state": "output-error",
                "title": "Using statement search",
                "input": {"summary": "Query: Theorem 4.5"},
                "errorText": "Unable to complete this tool call.",
            }
        ],
        "activity_segment_durations_ms": [1],
    }
    assert "output" not in dumped["ui_parts"][0]


def test_every_canonical_tool_lifecycle_round_trips_to_public_projection() -> None:
    samples: dict[str, AssistantToolInput] = {
        "ls": AssistantLsInput(path="/documents/"),
        "read_file": AssistantReadFileInput(file_path="/notes/plan.md"),
        "write_file": AssistantWriteFileInput(
            file_path="/notes/plan.md", content="Plan"
        ),
        "edit_file": AssistantEditFileInput(
            file_path="/notes/plan.md", old_string="Plan", new_string="Next step"
        ),
        "grep": AssistantGrepInput(pattern="lemma"),
        "task": AssistantTaskInput(
            description="Review proof", subagent_type="general-purpose"
        ),
        "write_todos": AssistantWriteTodosInput(todos=()),
        "list_project_documents": AssistantNoToolInput(),
        "search_project": AssistantSearchProjectInput(query="q", scope="project"),
        "read_source": AssistantReadSourceInput(
            source="project", reference="Paper.pdf"
        ),
        "search_statements": AssistantSearchStatementsInput(
            query="Theorem 1",
            document_id="e0a5a4a8-6f71-48c8-b91d-33ac8d004733",
        ),
        "search_external_sources": AssistantSearchExternalSourcesInput(
            query="compactness"
        ),
        "search_arxiv": AssistantSearchArxivInput(query="compactness"),
    }
    assert samples.keys() == PDF_CHAT_TOOL_INPUT_TYPES.keys()

    for tool_name, tool_input in samples.items():
        assert isinstance(tool_input, PDF_CHAT_TOOL_INPUT_TYPES[tool_name])
        pending = assistant_tool_input_part(
            tool_name=tool_name,
            tool_call_id=f"{tool_name}-call",
            tool_input=tool_input,
            title=f"Using {tool_name}",
        )
        states = (
            assistant_tool_output_part(pending, error_text=None),
            assistant_tool_output_part(pending, error_text="Tool failed safely."),
        )

        for part in states:
            metadata = AssistantMessageMetadata(
                ui_parts=(part,),
                checkpoint_id=_checkpoint_id(),
                activity_segment_durations_ms=(1,),
            )
            dumped = _public_dump(metadata)
            projected = dumped["ui_parts"][0]
            assert projected["id"] == f"part-{ASSISTANT_MESSAGE_ID}-0"
            assert projected["type"] == f"tool-{tool_name}"
            assert projected["state"] == part.state
            assert projected["input"] == {"summary": part.input.summary}
            assert ("errorText" in projected) is (part.state == "output-error")


def test_completed_tool_part_rejects_raw_input_and_output() -> None:
    with pytest.raises(ValidationError):
        TypeAdapter(PublicUiPart).validate_python(
            {
                "id": "tool-part-1",
                "type": "tool-search_statements",
                "toolCallId": "statement-call",
                "state": "output-available",
                "input": {"summary": "Query: Theorem 1"},
                "output": {"document_id": "doc-1", "statement": "private"},
                "title": "Using statement search",
            }
        )


def test_failed_tool_part_rejects_raw_input_and_output() -> None:
    with pytest.raises(ValidationError):
        TypeAdapter(PublicUiPart).validate_python(
            {
                "id": "tool-part-1",
                "type": "tool-read_source",
                "toolCallId": "read-call",
                "state": "output-error",
                "input": {"summary": "Document: Notes"},
                "output": {"traceback": "private"},
                "errorText": "Unable to complete this tool call.",
                "title": "Reading PDF text",
            }
        )


def test_public_tool_display_text_has_explicit_size_bounds() -> None:
    adapter = TypeAdapter(PublicUiPart)
    pending = {
        "id": "tool-pending",
        "type": "tool-read_source",
        "toolCallId": "read-pending",
        "state": "input-available",
        "input": {"summary": "x" * TOOL_INPUT_SUMMARY_MAX_CHARS},
        "title": "Reading PDF text",
    }
    failed = {
        "id": "tool-failed",
        "type": "tool-read_source",
        "toolCallId": "read-failed",
        "state": "output-error",
        "input": {"summary": "Starting at line 1"},
        "errorText": "x" * TOOL_ERROR_TEXT_MAX_CHARS,
        "title": "Reading PDF text",
    }

    adapter.validate_python(pending)
    adapter.validate_python(failed)
    with pytest.raises(ValidationError):
        adapter.validate_python(
            {
                **pending,
                "input": {"summary": "x" * (TOOL_INPUT_SUMMARY_MAX_CHARS + 1)},
            }
        )
    with pytest.raises(ValidationError):
        adapter.validate_python(
            {**failed, "errorText": "x" * (TOOL_ERROR_TEXT_MAX_CHARS + 1)}
        )


def test_source_geometry_projects_only_drawable_regions() -> None:
    part = AssistantRagSourcesPart(
        type="data-rag-sources",
        id="retrieve-1",
        data=AssistantRagSourcesData(sources=(_rag_source(),)),
    )
    metadata = AssistantMessageMetadata(
        ui_parts=(part,),
        checkpoint_id=_checkpoint_id(),
    )

    dumped = _public_dump(metadata)

    source = dumped["ui_parts"][0]["data"]["sources"][0]  # type: ignore[index]
    assert source["citationId"] == "doc-1:chunk:chunk-1"
    assert source["regions"] == [
        {
            "page_index": 0,
            "rect": {"x0": 1.0, "y0": 2.0, "x1": 3.0, "y1": 4.0},
        }
    ]
    assert {
        "target",
        "pageIndices",
        "bbox_2d",
        "global_line_index",
        "block_index",
        "line_index",
    }.isdisjoint(source)


def test_source_geometry_omits_zero_area_internal_rectangles() -> None:
    payload = _rag_source().model_dump(mode="json", by_alias=True)
    payload["target"]["regions"][0]["bbox_2d"] = [1, 2, 1, 4]  # type: ignore[index]
    source = AssistantRagCitationSource.model_validate(payload)
    metadata = AssistantMessageMetadata(
        ui_parts=(
            AssistantRagSourcesPart(
                type="data-rag-sources",
                id="retrieve-zero-area",
                data=AssistantRagSourcesData(sources=(source,)),
            ),
        ),
        checkpoint_id=_checkpoint_id(),
    )

    [projected] = project_public_message_parts(
        assistant_message_parts(
            message_id=ASSISTANT_MESSAGE_ID,
            ui_parts=metadata.ui_parts,
        )
    )

    assert projected.data.sources[0].regions == []


def test_rag_companions_project_as_separate_closed_public_targets() -> None:
    rag_source = AssistantRagCitationSource.model_validate(
        {
            **_rag_source().model_dump(mode="json", by_alias=True),
            "companions": [
                {
                    "statementIndex": 7,
                    "name": "Theorem 4.5",
                    "partKind": "proof",
                    "markdownLocation": {
                        "start_line": None,
                        "end_line": None,
                        "start_offset": None,
                        "end_offset": None,
                    },
                    "target": {
                        "kind": "pdf",
                        "pageIndices": [5],
                        "regions": [{"page_index": 5, "bbox_2d": [5, 6, 7, 8]}],
                    },
                },
                {
                    "statementIndex": 8,
                    "name": "Lemma 4.6",
                    "partKind": "statement",
                    "markdownLocation": {
                        "start_line": None,
                        "end_line": None,
                        "start_offset": None,
                        "end_offset": None,
                    },
                    "target": None,
                },
            ],
        }
    )
    part = AssistantRagSourcesPart(
        type="data-rag-sources",
        id="retrieve-companions",
        data=AssistantRagSourcesData(sources=(rag_source,)),
    )
    document = message_parts_from_storage(
        {
            "schema_version": 1,
            "parts": [part.model_dump(mode="json", by_alias=True, exclude_none=False)],
        },
        message_id=ASSISTANT_MESSAGE_ID,
    )

    dumped = {
        "ui_parts": [
            projected.model_dump(mode="json", by_alias=True)
            for projected in project_public_message_parts(document)
        ]
    }

    source = dumped["ui_parts"][0]["data"]["sources"][0]  # type: ignore[index]
    assert source["companions"] == [
        {
            "statementIndex": 7,
            "name": "Theorem 4.5",
            "partKind": "proof",
            "regions": [
                {
                    "page_index": 5,
                    "rect": {"x0": 5.0, "y0": 6.0, "x1": 7.0, "y1": 8.0},
                }
            ],
        },
        {
            "statementIndex": 8,
            "name": "Lemma 4.6",
            "partKind": "statement",
            "regions": [],
        },
    ]


def test_historical_long_sources_bound_labels_but_keep_complete_markdown() -> None:
    source = _rag_source().model_copy(
        update={
            "title": "t" * 200,
            "snippet": "s" * 400,
        }
    )
    metadata = AssistantMessageMetadata(
        ui_parts=(
            AssistantRagSourcesPart(
                type="data-rag-sources",
                id="retrieve-long-history",
                data=AssistantRagSourcesData(sources=(source,)),
            ),
        ),
        checkpoint_id=_checkpoint_id(),
    )

    dumped = _public_dump(metadata)
    projected = dumped["ui_parts"][0]["data"]["sources"][0]  # type: ignore[index]

    assert len(projected["title"]) == 160
    assert projected["title"].endswith("…")
    assert projected["snippet"] == "s" * 400


@pytest.mark.parametrize(
    "snippet",
    [None, "**Theorem 4.5.** Every object is compact."],
)
def test_statement_mention_annotations_project_as_closed_public_contract(
    snippet: str | None,
) -> None:
    text_part_id = f"part-{ASSISTANT_MESSAGE_ID}-0"
    annotations_part_id = f"part-{ASSISTANT_MESSAGE_ID}-1"
    document = message_parts_from_storage(
        {
            "schema_version": 1,
            "parts": [
                {
                    "id": text_part_id,
                    "type": "text",
                    "text": "😀 Theorem 4.5",
                    "state": "completed",
                },
                {
                    "id": annotations_part_id,
                    "type": "data-statement-mention-annotations",
                    "data": {
                        "occurrences": [
                            {
                                "text_part_id": text_part_id,
                                "start_utf16": 3,
                                "end_utf16": 14,
                                "overlap_group": None,
                                "statement_index": 4,
                                "statement_name": "Theorem 4.5",
                                "snippet": snippet,
                            }
                        ]
                    },
                },
            ],
        },
        message_id=ASSISTANT_MESSAGE_ID,
    )

    projected = [
        part.model_dump(mode="json", by_alias=True)
        for part in project_public_message_parts(document)
    ]
    assert projected[0]["id"] == text_part_id
    assert projected[1] == {
        "type": "data-statement-mention-annotations",
        "id": annotations_part_id,
        "data": {
            "occurrences": [
                {
                    "text_part_id": text_part_id,
                    "start_utf16": 3,
                    "end_utf16": 14,
                    "overlap_group": None,
                    "statement_index": 4,
                    "statement_name": "Theorem 4.5",
                    "snippet": snippet,
                }
            ]
        },
    }


def test_statement_mention_public_contract_requires_nullable_snippet() -> None:
    adapter = TypeAdapter(PublicStatementMentionOccurrence)
    occurrence = {
        "text_part_id": "text-part-1",
        "start_utf16": 0,
        "end_utf16": 9,
        "overlap_group": None,
        "statement_index": 4,
        "statement_name": "Lemma 4.4",
    }

    with pytest.raises(ValidationError):
        adapter.validate_python(occurrence)
    assert adapter.validate_python({**occurrence, "snippet": None}).snippet is None
    assert "snippet" in adapter.json_schema()["required"]


def test_typed_future_internal_fields_never_leak() -> None:
    class FutureRagSource(AssistantRagCitationSource):
        future_secret: StrictStr

    class FutureAssistantMetadata(AssistantMessageMetadata):
        future_checkpoint: StrictStr

    source = FutureRagSource.model_validate(
        {
            **_rag_source().model_dump(mode="json", by_alias=True, exclude_unset=True),
            "future_secret": "no",
        }
    )
    data = AssistantRagSourcesData.model_construct(sources=(source,))
    part = AssistantRagSourcesPart.model_construct(
        _fields_set={"type", "id", "data"},
        type="data-rag-sources",
        id="retrieve-future",
        data=data,
    )
    metadata = FutureAssistantMetadata(
        ui_parts=(part,),
        checkpoint_id=_checkpoint_id(),
        future_checkpoint="also no",
    )

    projected_metadata = project_public_assistant_metadata(metadata)
    projected_parts = project_public_message_parts(
        assistant_message_parts(
            message_id=ASSISTANT_MESSAGE_ID,
            ui_parts=metadata.ui_parts,
        )
    )

    assert projected_metadata is None
    dumped = [part.model_dump(mode="json", by_alias=True) for part in projected_parts]
    assert "future_secret" not in repr(dumped)
    assert "future_checkpoint" not in repr(dumped)
    assert "private-checkpoint" not in repr(dumped)


def test_unknown_top_level_internal_metadata_is_rejected() -> None:
    message_id = uuid4()
    raw = {
        "ui_parts": [{"type": "text", "text": "answer", "state": "done"}],
        "private_assistant_data": {
            "retained": True,
            "nested": ["never public"],
        },
    }

    with pytest.raises(
        CurrentChatMessageMetadataInvalidError,
        match=rf"Stored assistant message {message_id} metadata is undecodable",
    ):
        project_public_chat_message_metadata(
            message_id=message_id,
            role=ChatMessageRole.ai,
            metadata=raw,
        )


def test_legacy_aggregate_activity_duration_is_rejected() -> None:
    message_id = uuid4()
    with pytest.raises(
        CurrentChatMessageMetadataInvalidError,
        match=rf"Stored assistant message {message_id} metadata is undecodable",
    ):
        project_public_chat_message_metadata(
            message_id=message_id,
            role=ChatMessageRole.ai,
            metadata={
                "checkpoint_id": _checkpoint_id(),
                "activity_duration_ms": 17,
            },
        )


def test_malformed_current_metadata_has_contextual_failure() -> None:
    message_id = uuid4()
    with pytest.raises(
        CurrentChatMessageMetadataInvalidError,
        match=rf"Stored assistant message {message_id} metadata is undecodable",
    ):
        project_public_chat_message_metadata(
            message_id=message_id,
            role=ChatMessageRole.ai,
            metadata={"ui_parts": "bad"},
        )


def test_public_ui_part_schema_has_one_closed_tool_lifecycle() -> None:
    schema = TypeAdapter(PublicUiPart).json_schema()

    definitions = schema["$defs"]
    expected_discriminators = {
        f"tool-{tool_name}" for tool_name in PDF_CHAT_TOOL_INPUT_TYPES
    } | {"tool-unavailable"}
    assert set(definitions["AssistantToolPartType"]["enum"]) == expected_discriminators
    tool_state_refs = {
        candidate["$ref"].rsplit("/", 1)[-1]
        for candidate in definitions["PublicToolPart"]["oneOf"]
    }
    assert tool_state_refs == {
        "PublicToolInputPart",
        "PublicToolOutputPart",
        "PublicToolErrorPart",
    }


@pytest.mark.parametrize("field", ["selections", "ui_parts", "citation_context"])
def test_public_metadata_absent_fields_are_omitted_and_reject_null(field: str) -> None:
    assert PublicChatMessageMetadata().model_dump(mode="json") == {}
    with pytest.raises(ValidationError):
        PublicChatMessageMetadata.model_validate({field: None})


def test_present_non_object_metadata_fails_loudly() -> None:
    with pytest.raises(
        CurrentChatMessageMetadataInvalidError,
        match="must be an object or null",
    ):
        project_public_chat_message_metadata(
            message_id=uuid4(), role=ChatMessageRole.ai, metadata=[]
        )


def test_wikipedia_citation_survives_durable_metadata_round_trip() -> None:
    from app.chat.message_parts_v1 import StoredExternalSourceToolDisplayData

    values = _located_external_entry().model_dump()
    values.update(
        source="wikipedia",
        article_id="wikipedia:Fixture_article",
        upstream_source_key="Fixture_article_(mathematics)",
        title="Fixture Article (mathematics)",
        canonical_url="https://en.wikipedia.org/wiki/Fixture_article_(mathematics)",
    )
    live = AssistantExternalSourceToolDisplayData(
        result_kind="search",
        entries=(AssistantExternalSourceArtifactEntry.model_validate(values),),
    )
    stored = StoredExternalSourceToolDisplayData.model_validate_json(
        live.model_dump_json(by_alias=True)
    )
    public = project_public_external_source_data(stored).model_dump(
        mode="json", by_alias=True
    )
    assert public["entries"][0]["sourceRef"] == "ext_001"
    assert public["entries"][0]["canonical_url"] == values["canonical_url"]
    assert public["entries"][0]["previewMarkdown"] == values["display_markdown"]
