from __future__ import annotations

from copy import deepcopy
from uuid import UUID

import pytest

from app.chat.assistant_payloads import (
    AssistantProjectDocumentDisplay,
    AssistantProjectDocumentsDisplayData,
    AssistantStatementMentionAnnotationsData,
    AssistantStatementMentionOccurrence,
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
            lambda raw: raw.update({"schema_version": 2}),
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


def test_v1_storage_decode_does_not_call_live_payload_models(monkeypatch) -> None:
    stored = message_parts_to_storage(
        assistant_message_parts(
            message_id=ASSISTANT_MESSAGE_ID,
            ui_parts=_assistant_ui_parts(),
        )
    )

    def reject_live_decode(*_args, **_kwargs):
        raise AssertionError("stored v1 decoding must not use live payload models")

    monkeypatch.setattr(
        AssistantProjectDocumentsResultPart,
        "model_validate",
        reject_live_decode,
    )

    hydrated = message_parts_from_storage(
        stored,
        message_id=ASSISTANT_MESSAGE_ID,
    )

    assert message_parts_to_storage(hydrated) == stored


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
