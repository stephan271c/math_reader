from __future__ import annotations

from copy import deepcopy
from uuid import UUID

import pytest

import app.chat.message_parts_v1 as message_parts_v1

from app.chat.assistant_payloads import (
    AssistantCitationPdfTarget,
    AssistantPdfRegion,
    AssistantProjectDocumentDisplay,
    AssistantProjectDocumentsDisplayData,
    AssistantRagCitationSource,
    AssistantRagSourcesData,
    AssistantStatementMentionAnnotationsData,
    AssistantStatementMentionOccurrence,
)
from app.chat.context.assistant_metadata import (
    AssistantMessageMetadata,
    AssistantProjectDocumentsResultPart,
    AssistantReasoningPart,
    AssistantRagSourcesPart,
    AssistantStatementSearchSourcePart,
    AssistantStatementMentionAnnotationsPart,
    AssistantTextPart,
    AssistantToolOutputPart,
)
from app.chat.message_parts import (
    MESSAGE_PARTS_SCHEMA_VERSION,
    MessagePartsDecodeError,
    assistant_message_parts,
    clone_message_parts,
    human_message_parts,
    human_text_from_message_parts,
    message_parts_from_storage,
    message_parts_to_storage,
)
from app.chat.public_metadata import project_public_message_parts
from app.chat.streaming.tool_parts import RagSourcesArtifact


HUMAN_MESSAGE_ID = UUID("00000000-0000-4000-8000-000000002030")
ASSISTANT_MESSAGE_ID = UUID("00000000-0000-4000-8000-000000002031")


def _assistant_ui_parts() -> tuple[
    AssistantTextPart
    | AssistantReasoningPart
    | AssistantToolOutputPart
    | AssistantProjectDocumentsResultPart
    | AssistantStatementMentionAnnotationsPart,
    ...,
]:
    return (
        AssistantTextPart(
            type="text",
            text="First: $x^2$ and **bold**.\n",
            state="done",
        ),
        AssistantReasoningPart(
            type="reasoning",
            text="Check the selected theorem.",
            state="done",
            duration_ms=17,
        ),
        AssistantToolOutputPart.model_validate(
            {
                "type": "tool-list_project_documents",
                "toolCallId": "call-provider-42",
                "state": "output-available",
                "title": "Listing documents",
                "input": {"summary": "All project documents"},
            }
        ),
        AssistantProjectDocumentsResultPart(
            type="data-project-documents-result",
            id="project-card-1",
            data=AssistantProjectDocumentsDisplayData(
                toolCallId="call-provider-42",
                document_count=1,
                documents=(
                    AssistantProjectDocumentDisplay(
                        title="Topology Notes",
                        status="fully_indexed",
                    ),
                ),
                omitted_count=0,
                truncated=False,
            ),
        ),
        AssistantTextPart(
            type="text",
            text=r"Second: \[\int_0^1 x\,dx=\frac12\]" + "\n\U0001d49c",
            state="done",
        ),
        AssistantStatementMentionAnnotationsPart(
            type="data-statement-mention-annotations",
            data=AssistantStatementMentionAnnotationsData(
                occurrences=(
                    AssistantStatementMentionOccurrence(
                        text_part_index=4,
                        start_utf16=0,
                        end_utf16=6,
                        overlap_group="theorem-7",
                        statement_index=7,
                        statement_name="Theorem 7",
                        snippet="Second",
                    ),
                )
            ),
        ),
    )


def test_human_message_strict_codec_round_trip_preserves_markdown_latex_bytes() -> None:
    text = (
        "  # Prompt\r\n\r\n"
        + r"Keep $\alpha+\beta$ and \[x^2\] exactly. "
        + "\U0001f9ee\n"
    )
    admitted = human_message_parts(message_id=HUMAN_MESSAGE_ID, text=text)

    stored = message_parts_to_storage(admitted)
    hydrated = message_parts_from_storage(stored, message_id=HUMAN_MESSAGE_ID)

    assert MESSAGE_PARTS_SCHEMA_VERSION == 1
    assert stored == {
        "schema_version": MESSAGE_PARTS_SCHEMA_VERSION,
        "parts": [
            {
                "id": f"part-{HUMAN_MESSAGE_ID}-0",
                "type": "text",
                "text": text,
                "state": "completed",
            }
        ],
    }
    assert hydrated == admitted
    assert message_parts_to_storage(hydrated) == stored
    assert human_text_from_message_parts(hydrated).encode() == text.encode()


def test_assistant_parts_round_trip_separately_in_original_order() -> None:
    ui_parts = _assistant_ui_parts()
    admitted = assistant_message_parts(
        message_id=ASSISTANT_MESSAGE_ID,
        ui_parts=ui_parts,
    )

    stored = message_parts_to_storage(admitted)
    hydrated = message_parts_from_storage(stored, message_id=ASSISTANT_MESSAGE_ID)

    assert hydrated == admitted
    assert message_parts_to_storage(hydrated) == stored
    assert [part["type"] for part in stored["parts"]] == [
        "text",
        "reasoning",
        "tool-list_project_documents",
        "data-project-documents-result",
        "text",
        "data-statement-mention-annotations",
    ]
    assert stored["parts"][0]["text"].encode() == ui_parts[0].text.encode()
    assert stored["parts"][4]["text"].encode() == ui_parts[4].text.encode()


def test_part_ids_tool_correlation_and_annotation_reference_survive_reload() -> None:
    admitted = assistant_message_parts(
        message_id=ASSISTANT_MESSAGE_ID,
        ui_parts=_assistant_ui_parts(),
    )
    stored = message_parts_to_storage(admitted)
    hydrated = message_parts_from_storage(stored, message_id=ASSISTANT_MESSAGE_ID)

    ids = [part.id for part in hydrated.parts]
    assert len(ids) == len(set(ids))
    assert ids == [
        f"part-{ASSISTANT_MESSAGE_ID}-0",
        f"part-{ASSISTANT_MESSAGE_ID}-1",
        f"part-{ASSISTANT_MESSAGE_ID}-2",
        f"part-{ASSISTANT_MESSAGE_ID}-3",
        f"part-{ASSISTANT_MESSAGE_ID}-4",
        f"part-{ASSISTANT_MESSAGE_ID}-5",
    ]
    assert stored["parts"][2]["tool_call_id"] == "call-provider-42"
    assert stored["parts"][3]["data"]["toolCallId"] == "call-provider-42"
    assert stored["parts"][5]["data"]["occurrences"][0]["text_part_id"] == ids[4]

    projected_ui = hydrated.parts
    projected_occurrence = projected_ui[-1].data.occurrences[0]
    assert projected_ui[2].tool_call_id == "call-provider-42"
    assert projected_ui[3].data.tool_call_id == "call-provider-42"
    assert projected_occurrence.text_part_id == ids[4]

    public_parts = project_public_message_parts(hydrated)
    public_dump = [part.model_dump(mode="json", by_alias=True) for part in public_parts]
    assert [part["id"] for part in public_dump] == ids
    assert public_dump[2]["toolCallId"] == "call-provider-42"
    assert public_dump[3]["data"]["toolCallId"] == "call-provider-42"
    assert public_dump[-1]["data"]["occurrences"][0]["text_part_id"] == ids[4]


@pytest.mark.parametrize(
    "mutate",
    [
        pytest.param(
            lambda raw: raw.update({"schema_version": 2}),
            id="unknown-schema-version",
        ),
        pytest.param(
            lambda raw: raw.pop("schema_version"),
            id="missing-schema-version",
        ),
        pytest.param(
            lambda raw: raw.update({"schema_version": "1"}),
            id="non-integer-schema-version",
        ),
        pytest.param(
            lambda raw: raw.update({"schema_version": True}),
            id="boolean-schema-version",
        ),
        pytest.param(
            lambda raw: raw.update({"provider_response": {"id": "resp-secret"}}),
            id="provider-extra-on-envelope",
        ),
        pytest.param(
            lambda raw: raw["parts"][0].update({"type": "provider-thinking"}),
            id="unknown-part-type",
        ),
        pytest.param(
            lambda raw: raw["parts"][0].update(
                {"response_metadata": {"token_usage": {"input_tokens": 99}}}
            ),
            id="provider-extra-on-part",
        ),
    ],
)
def test_strict_codec_rejects_malformed_unknown_and_provider_data(
    mutate: object,
) -> None:
    raw = message_parts_to_storage(
        assistant_message_parts(
            message_id=ASSISTANT_MESSAGE_ID,
            ui_parts=_assistant_ui_parts(),
        )
    )
    malformed = deepcopy(raw)
    mutate(malformed)  # type: ignore[operator]

    with pytest.raises(MessagePartsDecodeError):
        message_parts_from_storage(malformed, message_id=ASSISTANT_MESSAGE_ID)


def test_public_projection_contains_only_application_owned_fields() -> None:
    document = assistant_message_parts(
        message_id=ASSISTANT_MESSAGE_ID,
        ui_parts=_assistant_ui_parts(),
    )

    public_json = [
        part.model_dump(mode="json", by_alias=True)
        for part in project_public_message_parts(document)
    ]

    assert set(public_json[0]) == {"id", "type", "text", "state"}
    assert set(public_json[1]) == {"id", "type", "text", "state", "duration_ms"}
    assert set(public_json[2]) == {
        "id",
        "type",
        "toolCallId",
        "state",
        "title",
        "input",
    }
    serialized = repr(public_json)
    for provider_field in (
        "additional_kwargs",
        "encrypted_content",
        "provider_response",
        "response_metadata",
        "token_usage",
    ):
        assert provider_field not in serialized


def _representative_v1_document() -> dict[str, object]:
    return {
        "schema_version": 1,
        "parts": [
            {
                "id": "tool-part-1",
                "type": "tool-search_statements",
                "tool_call_id": "call-1",
                "title": "Using statement search",
                "input": {"summary": "Query: theorem"},
                "state": "completed",
            },
            {
                "id": "source-part-1",
                "type": "data-statement-search-source",
                "data": {
                    "citationId": "citation-1",
                    "documentId": "document-1",
                    "title": "Topology",
                    "statementIndex": 4,
                    "name": "Theorem 4",
                    "target": {
                        "kind": "pdf",
                        "pageIndices": [2],
                        "regions": [
                            {
                                "page_index": 2,
                                "bbox_2d": [1.0, 2.0, 3.0, 4.0],
                            }
                        ],
                    },
                },
            },
        ],
    }


def _representative_v1_statement_document(*, snippet: str) -> dict[str, object]:
    stored = deepcopy(_representative_v1_document())
    stored["parts"][0]["tool_call_id"] = "  provider/call:" + ("x" * 600) + "  "
    stored["parts"][1]["data"].update(  # type: ignore[index]
        {
            "toolCallId": stored["parts"][0]["tool_call_id"],  # type: ignore[index]
            "snippet": snippet,
        }
    )
    return stored


def test_geometry_integer_overflow_fails_with_message_identity() -> None:
    stored = _representative_v1_document()
    stored["parts"][1]["data"]["target"]["regions"][0]["bbox_2d"][0] = 10**10_000

    with pytest.raises(
        MessagePartsDecodeError,
        match=str(ASSISTANT_MESSAGE_ID),
    ):
        message_parts_from_storage(stored, message_id=ASSISTANT_MESSAGE_ID)


def test_stored_line_identity_without_geometry_survives_history_chain() -> None:
    stored = _representative_v1_document()
    stored["parts"][1]["data"]["target"] = {
        "kind": "lines",
        "regions": [
            {
                "page_index": 2,
                "bbox_2d": None,
                "global_line_index": 7,
            }
        ],
    }

    hydrated = message_parts_from_storage(stored, message_id=ASSISTANT_MESSAGE_ID)
    cloned = clone_message_parts(stored, source_message_id=ASSISTANT_MESSAGE_ID)
    [_, ui_source] = hydrated.parts
    [_, public_source] = project_public_message_parts(hydrated)

    assert message_parts_to_storage(hydrated) == stored
    assert cloned == stored
    assert ui_source.data.target.regions[0].bbox_2d is None
    assert ui_source.data.target.regions[0].global_line_index == 7
    assert public_source.data.regions == []


def test_current_codec_does_not_inherit_or_declare_live_assistant_models() -> None:
    codec_types = (
        message_parts_v1.MessagePartsDocumentV1,
        message_parts_v1.StoredPart,
        message_parts_v1.StoredStatementSearchSourceData,
    )

    assert all(
        not any(base.__name__.startswith("Assistant") for base in codec_type.__mro__)
        for codec_type in codec_types
    )
    assert "Assistant" not in repr(
        message_parts_v1.MessagePartsDocumentV1.model_fields["parts"].annotation
    )


def test_current_writer_long_statement_source_decodes_clones_and_projects() -> None:
    source = AssistantStatementSearchSourcePart.model_validate(
        {
            "id": "statement-source",
            "type": "data-statement-search-source",
            "data": {
                "citationId": "citation-1",
                "documentId": "document-1",
                "title": "Topology",
                "statementIndex": 4,
                "name": "Theorem 4",
                "target": None,
                "snippet": "s" * 2_000,
            },
        }
    )
    stored = message_parts_to_storage(
        assistant_message_parts(
            message_id=ASSISTANT_MESSAGE_ID,
            ui_parts=(source,),
        )
    )
    hydrated = message_parts_from_storage(stored, message_id=ASSISTANT_MESSAGE_ID)
    ui_parts = hydrated.parts
    public_parts = project_public_message_parts(hydrated)
    cloned = clone_message_parts(stored, source_message_id=ASSISTANT_MESSAGE_ID)

    assert message_parts_to_storage(hydrated) == stored
    assert cloned == stored
    assert ui_parts[0].data.snippet == "s" * 2_000
    assert public_parts[0].data.snippet == "s" * 2_000


@pytest.mark.parametrize(
    "bbox_2d",
    ([1, 2, 1, 4], [1, 2, 3, 2]),
)
def test_current_writer_omits_degenerate_citation_rectangles(
    bbox_2d: list[int],
) -> None:
    source = AssistantRagCitationSource.model_validate(
        {
            "citationId": "citation-1",
            "sourceRef": "chunk-1",
            "documentId": "document-1",
            "title": "Topology",
            "chunkId": "chunk-1",
            "rank": 1,
            "score": 0.75,
            "markdownLocation": {
                "start_line": 10,
                "end_line": 20,
                "start_offset": None,
                "end_offset": None,
            },
            "target": {
                "kind": "pdf",
                "pageIndices": [2],
                "regions": [{"page_index": 2, "bbox_2d": bbox_2d}],
            },
            "snippet": "Useful source text",
        }
    )
    document = assistant_message_parts(
        message_id=ASSISTANT_MESSAGE_ID,
        ui_parts=(
            AssistantRagSourcesPart(
                id="rag-source",
                type="data-rag-sources",
                data=AssistantRagSourcesData(sources=(source,)),
            ),
        ),
    )
    stored = message_parts_to_storage(document)
    hydrated = message_parts_from_storage(stored, message_id=ASSISTANT_MESSAGE_ID)

    assert stored["parts"][0]["data"]["sources"][0]["target"] == {
        "kind": "pdf",
        "pageIndices": [2],
        "regions": [],
    }
    assert project_public_message_parts(hydrated)[0].data.sources[0].regions == []


def test_current_writer_retains_line_identity_and_clears_degenerate_geometry() -> None:
    source = AssistantRagCitationSource.model_validate(
        {
            "citationId": "citation-1",
            "sourceRef": "chunk-1",
            "documentId": "document-1",
            "title": "Topology",
            "chunkId": "chunk-1",
            "rank": 1,
            "score": 0.75,
            "markdownLocation": {
                "start_line": 10,
                "end_line": 20,
                "start_offset": None,
                "end_offset": None,
            },
            "target": {
                "kind": "lines",
                "regions": [
                    {
                        "page_index": 2,
                        "bbox_2d": [1, 2, 1, 4],
                        "global_line_index": 7,
                    }
                ],
            },
            "snippet": "Useful source text",
        }
    )
    stored = message_parts_to_storage(
        assistant_message_parts(
            message_id=ASSISTANT_MESSAGE_ID,
            ui_parts=(
                AssistantRagSourcesPart(
                    id="rag-source",
                    type="data-rag-sources",
                    data=AssistantRagSourcesData(sources=(source,)),
                ),
            ),
        )
    )

    assert stored["parts"][0]["data"]["sources"][0]["target"] == {
        "kind": "lines",
        "regions": [
            {
                "page_index": 2,
                "bbox_2d": None,
                "global_line_index": 7,
            }
        ],
    }


def test_positive_area_geometry_survives_complete_history_chain() -> None:
    source = AssistantRagCitationSource.model_validate(
        {
            "citationId": "citation-1",
            "sourceRef": "chunk-1",
            "documentId": "document-1",
            "title": "Topology",
            "chunkId": "chunk-1",
            "rank": 1,
            "score": 0.75,
            "markdownLocation": {
                "start_line": 10,
                "end_line": 20,
                "start_offset": None,
                "end_offset": None,
            },
            "target": {
                "kind": "pdf",
                "pageIndices": [2],
                "regions": [{"page_index": 2, "bbox_2d": [1, 2.5, 3, 4.5]}],
            },
            "snippet": "Useful source text",
        }
    )
    document = assistant_message_parts(
        message_id=ASSISTANT_MESSAGE_ID,
        ui_parts=(
            AssistantRagSourcesPart(
                id="rag-source",
                type="data-rag-sources",
                data=AssistantRagSourcesData(sources=(source,)),
            ),
        ),
    )
    stored = message_parts_to_storage(document)
    hydrated = message_parts_from_storage(stored, message_id=ASSISTANT_MESSAGE_ID)
    cloned = clone_message_parts(stored, source_message_id=ASSISTANT_MESSAGE_ID)
    [ui_source] = hydrated.parts
    [public_source] = project_public_message_parts(hydrated)

    assert message_parts_to_storage(hydrated) == stored
    assert cloned == stored
    assert ui_source.data.sources[0].target.regions[0].bbox_2d == (
        1.0,
        2.5,
        3.0,
        4.5,
    )
    assert public_source.data.sources[0].regions[0].model_dump(mode="json") == {
        "page_index": 2,
        "rect": {"x0": 1.0, "y0": 2.5, "x1": 3.0, "y1": 4.5},
    }


@pytest.mark.parametrize(
    "location",
    [
        {
            "start_line": None,
            "end_line": None,
            "start_offset": None,
            "end_offset": None,
        },
        {"start_line": 12, "end_line": 23, "start_offset": 105, "end_offset": 297},
    ],
)
def test_complete_rag_provenance_survives_full_history_chain(
    location: dict[str, int | None],
) -> None:
    companion_location = {
        "start_line": None,
        "end_line": None,
        "start_offset": 401,
        "end_offset": 509,
    }
    source = {
        "citationId": "document-1:chunk:chunk-1",
        "sourceRef": "chunk-1",
        "documentId": "document-1",
        "title": "Topology",
        "chunkId": "chunk-1",
        "rank": 1,
        "score": 0.75,
        "markdownLocation": location,
        "target": None,
        "companions": [
            {
                "statementIndex": 3,
                "name": "Theorem 3",
                "partKind": "proof",
                "markdownLocation": companion_location,
                "target": None,
            }
        ],
        "snippet": "Useful source text",
    }
    artifact = RagSourcesArtifact.from_artifact(
        {"sources": [source]}, tool_name="search_project"
    )
    document = assistant_message_parts(
        message_id=ASSISTANT_MESSAGE_ID,
        ui_parts=(
            AssistantRagSourcesPart(
                id="rag-source",
                type="data-rag-sources",
                data=artifact.data_chunk("call-rag").data,
            ),
        ),
    )
    stored = message_parts_to_storage(document)
    hydrated = message_parts_from_storage(stored, message_id=ASSISTANT_MESSAGE_ID)
    cloned = clone_message_parts(stored, source_message_id=ASSISTANT_MESSAGE_ID)
    [ui_source] = hydrated.parts

    assert message_parts_to_storage(hydrated) == stored
    assert cloned == stored
    assert stored["parts"][0]["data"]["sources"] == [source]
    replayed_source = ui_source.data.sources[0]
    assert replayed_source.rank == 1
    assert replayed_source.score == 0.75
    assert isinstance(
        replayed_source.markdown_location, message_parts_v1.StoredMarkdownLocation
    )
    assert replayed_source.markdown_location.model_dump() == location
    assert replayed_source.companions[0].statement_index == 3
    assert isinstance(
        replayed_source.companions[0], message_parts_v1.StoredRagCompanionTarget
    )
    assert (
        replayed_source.companions[0].markdown_location.model_dump()
        == companion_location
    )
    [public_part] = project_public_message_parts(hydrated)
    assert public_part.data.sources[0].model_dump(mode="json", by_alias=True) == {
        "citationId": source["citationId"],
        "sourceRef": "chunk-1",
        "documentId": "document-1",
        "chunkId": "chunk-1",
        "title": "Topology",
        "regions": [],
        "companions": [
            {
                "statementIndex": 3,
                "name": "Theorem 3",
                "partKind": "proof",
                "regions": [],
            }
        ],
        "snippet": "Useful source text",
    }


@pytest.mark.parametrize("explicit_nulls", [False, True])
def test_historical_rag_without_provenance_survives_history_and_fork(
    explicit_nulls: bool,
) -> None:
    source = {
        "citationId": "document-1:chunk:chunk-1",
        "sourceRef": "chunk-1",
        "documentId": "document-1",
        "title": "Topology",
        "chunkId": "chunk-1",
        "target": None,
        "companions": [
            {
                "statementIndex": 3,
                "name": "Theorem 3",
                "partKind": "proof",
                "target": None,
            }
        ],
        "snippet": "Retained source text",
    }
    if explicit_nulls:
        source.update(rank=None, score=None, markdownLocation=None)
        source["companions"][0]["markdownLocation"] = None
    stored = {
        "schema_version": 1,
        "parts": [
            {
                "id": f"part-{ASSISTANT_MESSAGE_ID}-0",
                "type": "data-rag-sources",
                "data": {"sources": [source]},
            }
        ],
    }

    hydrated = message_parts_from_storage(stored, message_id=ASSISTANT_MESSAGE_ID)

    assert message_parts_to_storage(hydrated) == stored
    assert clone_message_parts(stored, source_message_id=ASSISTANT_MESSAGE_ID) == stored
    retained_source = hydrated.parts[0].data.sources[0]
    assert retained_source.rank is None
    assert retained_source.score is None
    assert retained_source.markdown_location is None
    assert retained_source.companions[0].markdown_location is None
    [public_part] = project_public_message_parts(hydrated)
    assert public_part.data.sources[0].snippet == "Retained source text"
    assert public_part.data.sources[0].companions[0].name == "Theorem 3"


@pytest.mark.parametrize(
    "path",
    [
        ("rank",),
        ("score",),
        ("markdownLocation",),
        ("companions", 0, "markdownLocation"),
    ],
)
def test_undecodable_stored_rag_provenance_reports_message_identity(
    path: tuple[str | int, ...],
) -> None:
    source = AssistantRagCitationSource(
        citationId="document-1:chunk:chunk-1",
        sourceRef="chunk-1",
        documentId="document-1",
        title="Topology",
        chunkId="chunk-1",
        rank=1,
        score=0.75,
        markdownLocation={
            "start_line": None,
            "end_line": None,
            "start_offset": None,
            "end_offset": None,
        },
        target=None,
        companions=[
            {
                "statementIndex": 3,
                "name": "Theorem 3",
                "partKind": "proof",
                "markdownLocation": {
                    "start_line": None,
                    "end_line": None,
                    "start_offset": None,
                    "end_offset": None,
                },
                "target": None,
            }
        ],
    )
    stored = message_parts_to_storage(
        assistant_message_parts(
            message_id=ASSISTANT_MESSAGE_ID,
            ui_parts=(
                AssistantRagSourcesPart(
                    id="rag-source",
                    type="data-rag-sources",
                    data=AssistantRagSourcesData(sources=(source,)),
                ),
            ),
        )
    )
    member = stored["parts"][0]["data"]["sources"][0]
    for key in path[:-1]:
        member = member[key]
    member[path[-1]] = []

    with pytest.raises(
        MessagePartsDecodeError, match=str(ASSISTANT_MESSAGE_ID)
    ) as error:
        message_parts_from_storage(stored, message_id=ASSISTANT_MESSAGE_ID)

    assert ".".join(map(str, path)) in str(error.value.__cause__)


def test_citation_target_omits_typed_degenerate_region() -> None:
    target = AssistantCitationPdfTarget(
        kind="pdf",
        pageIndices=(2,),
        regions=(AssistantPdfRegion(page_index=2, bbox_2d=(1.0, 2.0, 1.0, 4.0)),),
    )

    assert target.regions == ()


def test_representative_v1_documents_decode_hydrate_and_project() -> None:
    stored_documents = (
        message_parts_to_storage(
            assistant_message_parts(
                message_id=ASSISTANT_MESSAGE_ID,
                ui_parts=_assistant_ui_parts(),
            )
        ),
        _representative_v1_statement_document(snippet="supported source"),
    )

    for stored in stored_documents:
        hydrated = message_parts_from_storage(
            stored,
            message_id=ASSISTANT_MESSAGE_ID,
        )
        ui_parts = hydrated.parts
        public_parts = project_public_message_parts(hydrated)

        assert len(ui_parts) == len(hydrated.parts)
        assert len(public_parts) == len(hydrated.parts)


def test_reasoning_without_duration_is_not_a_current_stored_part() -> None:
    with pytest.raises(MessagePartsDecodeError):
        message_parts_from_storage(
            {
                "schema_version": MESSAGE_PARTS_SCHEMA_VERSION,
                "parts": [
                    {
                        "id": "reasoning-1",
                        "type": "reasoning",
                        "text": "Untimed legacy thought",
                        "state": "completed",
                    }
                ],
            },
            message_id=ASSISTANT_MESSAGE_ID,
        )


def test_current_writer_part_families_survive_the_full_history_chain() -> None:
    base_parts = _assistant_ui_parts()
    additional = AssistantMessageMetadata.model_validate(
        {
            "ui_parts": [
                {
                    "type": "tool-read_source",
                    "toolCallId": "  provider/error:opaque  ",
                    "state": "output-error",
                    "title": "Reading file",
                    "errorText": "Read failed",
                    "input": {"summary": "Read one file"},
                },
                {
                    "id": "statement-source",
                    "type": "data-statement-search-source",
                    "data": {
                        "toolCallId": "call-statement",
                        "citationId": "citation-statement",
                        "documentId": "document-1",
                        "title": "Topology",
                        "statementIndex": 4,
                        "name": "Theorem 4",
                        "target": None,
                        "snippet": "Complete statement source",
                    },
                },
                {
                    "id": "rag-source",
                    "type": "data-rag-sources",
                    "data": {
                        "toolCallId": "call-rag",
                        "sources": [
                            {
                                "citationId": "citation-rag",
                                "sourceRef": "chunk-1",
                                "documentId": "document-1",
                                "title": "Topology",
                                "chunkId": "chunk-1",
                                "rank": 1,
                                "score": 0.75,
                                "markdownLocation": {
                                    "start_line": 10,
                                    "end_line": 20,
                                    "start_offset": None,
                                    "end_offset": None,
                                },
                                "target": None,
                                "snippet": "Complete RAG source",
                            }
                        ],
                    },
                },
                {
                    "id": "read-source",
                    "type": "data-read-file-result",
                    "data": {
                        "toolCallId": "call-read",
                        "document_title": "Topology",
                        "show_document_label": False,
                        "requested_offset": 1,
                        "effective_limit": 1,
                        "start_line": 1,
                        "end_line": 1,
                        "total_lines": 1,
                        "preview": "00001 | Source",
                        "source": None,
                    },
                },
                {
                    "id": "external-source",
                    "type": "data-external-source-tool-result",
                    "data": {
                        "toolCallId": "call-external",
                        "result_kind": "fetch",
                        "source_statuses": [],
                        "entries": [
                            {
                                "source": "wikipedia",
                                "article_id": "wikipedia:fixture-topology",
                                "upstream_source_key": "Fixture_Topology_Article",
                                "title": "Fixture Topology Article",
                                "canonical_url": "https://en.wikipedia.org/wiki/Fixture_Topology_Article",
                                "section_label_or_tag": None,
                                "exact_model_visible_text": "Exact source",
                                "canonical_text": "Exact source",
                                "display_markdown": "Exact source",
                                "result_kind": "fetch",
                            }
                        ],
                    },
                },
            ],
            "activity_segment_durations_ms": [1],
        }
    ).ui_parts
    ui_parts = (*base_parts[:-1], *additional, base_parts[-1])

    admitted = assistant_message_parts(
        message_id=ASSISTANT_MESSAGE_ID,
        ui_parts=ui_parts,
    )
    stored = message_parts_to_storage(admitted)
    hydrated = message_parts_from_storage(stored, message_id=ASSISTANT_MESSAGE_ID)
    cloned = clone_message_parts(stored, source_message_id=ASSISTANT_MESSAGE_ID)
    projected_ui = hydrated.parts
    public_parts = project_public_message_parts(hydrated)

    assert stored["schema_version"] == 1
    assert cloned == stored
    assert [part.type for part in projected_ui] == [part.type for part in ui_parts]
    assert [part.type for part in public_parts] == [part.type for part in ui_parts]
    assert stored["parts"][5]["tool_call_id"] == "  provider/error:opaque  "


def test_opaque_provider_ids_cannot_control_durable_part_identity() -> None:
    provider_id = "  tool-part-namespace-" + ("x" * 600) + "  "
    ui_parts = list(_assistant_ui_parts())
    ui_parts[2] = ui_parts[2].model_copy(update={"tool_call_id": provider_id})
    ui_parts[3] = ui_parts[3].model_copy(
        update={
            "data": ui_parts[3].data.model_copy(update={"tool_call_id": provider_id})
        }
    )

    document = assistant_message_parts(
        message_id=ASSISTANT_MESSAGE_ID,
        ui_parts=ui_parts,
    )
    stored = message_parts_to_storage(document)

    assert all(
        part["id"] == f"part-{ASSISTANT_MESSAGE_ID}-{ordinal}"
        and len(part["id"]) <= 255
        for ordinal, part in enumerate(stored["parts"])
    )
    assert stored["parts"][2]["tool_call_id"] == provider_id
    assert stored["parts"][3]["data"]["toolCallId"] == provider_id
    assert (
        message_parts_to_storage(
            message_parts_from_storage(stored, message_id=ASSISTANT_MESSAGE_ID)
        )
        == stored
    )
