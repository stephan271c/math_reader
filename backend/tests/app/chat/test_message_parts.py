from __future__ import annotations

from copy import deepcopy
from typing import get_args
from uuid import UUID

import pytest
from pydantic import BaseModel

import app.chat.message_parts_v1 as message_parts_v1
import app.chat.message_parts_v2 as message_parts_v2
import app.documents.regions as runtime_regions

from app.chat.assistant_payloads import (
    AssistantProjectDocumentDisplay,
    AssistantProjectDocumentsDisplayData,
    AssistantStatementMentionAnnotationsData,
    AssistantStatementMentionOccurrence,
    AssistantStatementSearchSourceData,
)
from app.chat.context.assistant_metadata import (
    AssistantProjectDocumentsResultPart,
    AssistantReasoningPart,
    AssistantStatementMentionAnnotationsPart,
    AssistantTextPart,
    AssistantToolOutputPart,
)
from app.chat.message_parts import (
    MESSAGE_PARTS_SCHEMA_VERSION,
    MessagePartsDecodeError,
    assistant_message_parts,
    assistant_ui_parts_from_message_parts,
    clone_message_parts,
    human_message_parts,
    human_text_from_message_parts,
    message_parts_from_storage,
    message_parts_to_storage,
)
from app.chat.public_metadata import project_public_message_parts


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

    assert MESSAGE_PARTS_SCHEMA_VERSION == 2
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

    projected_ui = assistant_ui_parts_from_message_parts(hydrated)
    projected_occurrence = projected_ui[-1].data.occurrences[0]
    assert projected_ui[2].tool_call_id == "call-provider-42"
    assert projected_ui[3].data.tool_call_id == "call-provider-42"
    assert projected_occurrence.text_part_index == 4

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
            lambda raw: raw.update({"schema_version": 3}),
            id="unknown-schema-version",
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
        pytest.param(
            lambda raw: raw["parts"][1].update({"id": raw["parts"][0]["id"]}),
            id="duplicate-part-id",
        ),
        pytest.param(
            lambda raw: raw["parts"][-1]["data"]["occurrences"][0].update(
                {"text_part_id": "missing-text-part"}
            ),
            id="unknown-annotation-text-part",
        ),
    ],
)
def test_strict_codec_rejects_malformed_unknown_duplicate_and_provider_data(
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
                "type": "tool-statement_search",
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


def _representative_v2_statement_document(*, snippet: str) -> dict[str, object]:
    stored = deepcopy(_representative_v1_document())
    stored["schema_version"] = 2
    stored["parts"][0]["tool_call_id"] = "  provider/call:" + ("x" * 600) + "  "
    stored["parts"][1]["data"].update(  # type: ignore[index]
        {
            "toolCallId": stored["parts"][0]["tool_call_id"],  # type: ignore[index]
            "snippet": snippet,
        }
    )
    return stored


def test_pre_change_v1_fixture_round_trips_identically() -> None:
    stored = _representative_v1_document()
    hydrated = message_parts_from_storage(stored, message_id=ASSISTANT_MESSAGE_ID)

    assert message_parts_to_storage(hydrated) == stored


def test_v1_rejects_whitespace_provider_ids_new_correlation_and_snake_aliases() -> None:
    mutations = (
        lambda raw: raw["parts"][0].update({"tool_call_id": " call-1 "}),
        lambda raw: raw["parts"][1]["data"].update({"toolCallId": "call-1"}),
        lambda raw: raw["parts"][1]["data"].update(
            {"citation_id": raw["parts"][1]["data"].pop("citationId")}
        ),
    )
    for mutate in mutations:
        stored = _representative_v1_document()
        mutate(stored)  # type: ignore[operator]
        with pytest.raises(
            MessagePartsDecodeError,
            match=str(ASSISTANT_MESSAGE_ID),
        ):
            message_parts_from_storage(stored, message_id=ASSISTANT_MESSAGE_ID)


@pytest.mark.parametrize("schema_version", [1, 2])
def test_geometry_integer_overflow_fails_with_message_identity(
    schema_version: int,
) -> None:
    stored = _representative_v1_document()
    stored["schema_version"] = schema_version
    stored["parts"][1]["data"]["target"]["regions"][0]["bbox_2d"][0] = 10**10_000

    with pytest.raises(
        MessagePartsDecodeError,
        match=str(ASSISTANT_MESSAGE_ID),
    ):
        message_parts_from_storage(stored, message_id=ASSISTANT_MESSAGE_ID)


@pytest.mark.parametrize("schema_version", [1, 2])
def test_versioned_decode_ignores_statement_live_model_and_runtime_geometry(
    schema_version: int,
    monkeypatch,
) -> None:
    stored = _representative_v1_document()
    stored["schema_version"] = schema_version

    def reject_live_decode(*_args, **_kwargs):
        raise AssertionError("stored decoding must not use live payload models")

    monkeypatch.setattr(
        AssistantStatementSearchSourceData,
        "model_validate",
        reject_live_decode,
    )
    monkeypatch.setattr(
        runtime_regions,
        "normalize_pdf_regions_for_app",
        reject_live_decode,
    )

    hydrated = message_parts_from_storage(
        stored,
        message_id=ASSISTANT_MESSAGE_ID,
    )

    assert message_parts_to_storage(hydrated) == stored


def _nested_pydantic_models(root: type[BaseModel]) -> set[type[BaseModel]]:
    models: set[type[BaseModel]] = set()
    pending = [root]
    while pending:
        model = pending.pop()
        if model in models:
            continue
        models.add(model)
        annotations = [field.annotation for field in model.model_fields.values()]
        while annotations:
            annotation = annotations.pop()
            if isinstance(annotation, type) and issubclass(annotation, BaseModel):
                pending.append(annotation)
            else:
                annotations.extend(get_args(annotation))
    return models


def test_versioned_dto_graph_contains_only_frozen_codec_models() -> None:
    codec_modules = {message_parts_v1.__name__, message_parts_v2.__name__}

    for document_type in (
        message_parts_v1.MessagePartsDocumentV1,
        message_parts_v2.MessagePartsDocumentV2,
    ):
        nested_models = _nested_pydantic_models(document_type)
        assert any(
            "StatementSearchSourceData" in model.__name__ for model in nested_models
        )
        assert all(model.__module__ in codec_modules for model in nested_models)
        assert not any(
            model.__name__.startswith("Assistant") for model in nested_models
        )
        for model in nested_models:
            assert all(
                base is object
                or base.__module__ in codec_modules
                or base.__module__.startswith("pydantic.")
                for base in model.__mro__
            )


def test_v2_supported_statement_snippet_decodes_and_projects() -> None:
    stored = _representative_v2_statement_document(snippet="s" * 800)

    hydrated = message_parts_from_storage(stored, message_id=ASSISTANT_MESSAGE_ID)
    ui_parts = assistant_ui_parts_from_message_parts(hydrated)
    public_parts = project_public_message_parts(hydrated)

    assert message_parts_to_storage(hydrated) == stored
    assert ui_parts[1].data.snippet == "s" * 800
    assert public_parts[1].data.snippet == "s" * 800


def test_v2_oversized_statement_snippet_fails_before_hydration_or_clone() -> None:
    stored = _representative_v2_statement_document(snippet="s" * 801)

    with pytest.raises(MessagePartsDecodeError, match=str(ASSISTANT_MESSAGE_ID)):
        message_parts_from_storage(stored, message_id=ASSISTANT_MESSAGE_ID)
    with pytest.raises(MessagePartsDecodeError, match=str(ASSISTANT_MESSAGE_ID)):
        clone_message_parts(stored, source_message_id=ASSISTANT_MESSAGE_ID)


def test_representative_v2_documents_decode_hydrate_and_project() -> None:
    stored_documents = (
        message_parts_to_storage(
            assistant_message_parts(
                message_id=ASSISTANT_MESSAGE_ID,
                ui_parts=_assistant_ui_parts(),
            )
        ),
        _representative_v2_statement_document(snippet="supported source"),
    )

    for stored in stored_documents:
        hydrated = message_parts_from_storage(
            stored,
            message_id=ASSISTANT_MESSAGE_ID,
        )
        ui_parts = assistant_ui_parts_from_message_parts(hydrated)
        public_parts = project_public_message_parts(hydrated)

        assert len(ui_parts) == len(hydrated.parts)
        assert len(public_parts) == len(hydrated.parts)


def test_equivalent_v1_and_v2_documents_project_identically() -> None:
    v1 = message_parts_from_storage(
        _representative_v1_document(),
        message_id=ASSISTANT_MESSAGE_ID,
    )
    raw_v2 = deepcopy(_representative_v1_document())
    raw_v2["schema_version"] = 2
    v2 = message_parts_from_storage(raw_v2, message_id=ASSISTANT_MESSAGE_ID)

    assert [
        part.model_dump(mode="json", by_alias=True)
        for part in project_public_message_parts(v1)
    ] == [
        part.model_dump(mode="json", by_alias=True)
        for part in project_public_message_parts(v2)
    ]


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
