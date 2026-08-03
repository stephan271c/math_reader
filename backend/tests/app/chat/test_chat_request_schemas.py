from __future__ import annotations

from uuid import UUID, uuid4

import pytest
from pydantic import TypeAdapter, ValidationError

from app.chat.schemas import (
    ActiveSelectionPageRequest,
    ActiveSelectionRectRequest,
    ActiveSelectionRequest,
    ChatAssistantHistoryMessageRead,
    ChatForkRequest,
    ChatHumanHistoryMessageRead,
    ChatStreamEditRequest,
    ChatStreamRegenerateRequest,
    ChatStreamRequest,
    ChatStreamSubmitRequest,
    ChatThreadCreate,
    ChatThreadWorkspaceStateUpdate,
    MAX_HUMAN_MESSAGE_CHARS,
)
from app.chat.context.selection_types import (
    MAX_SELECTION_COUNT,
    MAX_SELECTION_TEXT_CHARS,
    ChatSelection,
    ChatSelectionPage,
    ChatSelectionRect,
)
from app.selection.contracts import SelectionOffsetRange


_CHAT_STREAM_REQUEST_ADAPTER = TypeAdapter(ChatStreamRequest)


def _admit_stream_request(
    payload: dict[str, object],
) -> ChatStreamSubmitRequest | ChatStreamEditRequest | ChatStreamRegenerateRequest:
    return _CHAT_STREAM_REQUEST_ADAPTER.validate_python(payload).root


def _workspace_payload() -> dict[str, object]:
    document_id = str(uuid4())
    return {
        "openDocumentIds": [document_id],
        "activeDocumentId": document_id,
        "pageByDocumentId": {document_id: 2},
    }


def test_workspace_schema_types_request_scalars_once() -> None:
    document_id = uuid4()

    workspace = ChatThreadWorkspaceStateUpdate.model_validate(
        {
            "openDocumentIds": [str(document_id)],
            "activeDocumentId": str(document_id),
            "pageByDocumentId": {str(document_id): 2},
        }
    )

    assert workspace.open_document_ids == [document_id]
    assert workspace.active_document_id == document_id
    assert all(isinstance(value, UUID) for value in workspace.page_by_document_id)
    assert workspace.page_by_document_id == {document_id: 2}


@pytest.mark.parametrize("page_number", [0, -1, True, 1.5, "2"])
def test_workspace_schema_rejects_non_positive_or_non_strict_pages(
    page_number: object,
) -> None:
    document_id = str(uuid4())

    with pytest.raises(ValidationError):
        ChatThreadWorkspaceStateUpdate.model_validate(
            {
                "openDocumentIds": [document_id],
                "activeDocumentId": document_id,
                "pageByDocumentId": {document_id: page_number},
            }
        )


def test_workspace_schema_rejects_invalid_document_id_scalars() -> None:
    with pytest.raises(ValidationError):
        ChatThreadWorkspaceStateUpdate.model_validate(
            {
                "openDocumentIds": ["not-a-uuid"],
                "activeDocumentId": None,
                "pageByDocumentId": {},
            }
        )


def _submit_context_payload() -> dict[str, object]:
    document_id = str(uuid4())
    return {
        "selections": [
            {
                "document_id": document_id,
                "text": "selected theorem",
                "pages": [
                    {
                        "page_index": 0,
                        "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
                    }
                ],
                "sentence_indices": [2],
                "source_offsets": {"start": 10, "end": 20},
            }
        ],
        "agentModel": "test-model",
        "agentApiKey": "test-key",
        "agentProvider": "test-provider",
        "agentBaseUrl": "https://provider.test/v1",
        "agentReasoningEffort": "high",
        "workspaceState": _workspace_payload(),
    }


def _submit_stream_payload() -> dict[str, object]:
    return {
        "command": "submit",
        "text": "new question",
        **_submit_context_payload(),
    }


def _edit_stream_payload() -> dict[str, object]:
    return {
        "command": "edit",
        "targetMessageId": str(uuid4()),
        "text": "edited question",
        "workspaceState": _workspace_payload(),
        "agentModel": "test-model",
        "agentApiKey": "test-key",
        "agentProvider": "test-provider",
        "agentBaseUrl": "https://provider.test/v1",
        "agentReasoningEffort": "high",
    }


def _regenerate_stream_payload() -> dict[str, object]:
    return {
        "command": "regenerate",
        "targetMessageId": str(uuid4()),
        "agentModel": "test-model",
        "agentApiKey": "test-key",
        "agentProvider": "test-provider",
        "agentBaseUrl": "https://provider.test/v1",
        "agentReasoningEffort": "high",
    }


def _selection_payload(*, text: str = "selected theorem") -> dict[str, object]:
    return {
        "document_id": str(uuid4()),
        "text": text,
        "pages": [
            {
                "page_index": 0,
                "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
            }
        ],
    }


def test_active_selection_rejects_client_owned_document_title() -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ActiveSelectionRequest.model_validate(
            _selection_payload() | {"document_title": "Spoofed title.pdf"}
        )


def test_active_selection_compact_anchors_are_reused_as_immutable_domain_values() -> (
    None
):
    request = ActiveSelectionRequest.model_validate(
        _selection_payload()
        | {
            "source_offsets": {"start": 10, "end": 20},
            "sentence_indices": [4, 5],
        }
    )

    selection = ChatSelection.from_admitted_request(
        request,
        document_title="Trusted document",
    )

    assert type(request.pages[0].rects[0]) is ActiveSelectionRectRequest
    assert type(request.source_offsets) is SelectionOffsetRange
    assert request.sentence_indices == [4, 5]

    assert selection.pages[0] is request.pages[0]
    assert selection.pages[0].rects[0] is request.pages[0].rects[0]
    assert selection.source_offsets is request.source_offsets
    assert selection.sentence_indices == (4, 5)
    assert selection.raw_pdf_text is None
    assert selection.statements is None
    assert selection.selection_expansion is None


def test_selection_transport_subclasses_add_no_mutable_or_request_only_fields() -> None:
    pairs = (
        (ActiveSelectionRectRequest, ChatSelectionRect),
        (ActiveSelectionPageRequest, ChatSelectionPage),
    )

    for transport_type, canonical_type in pairs:
        assert set(transport_type.model_fields) == set(canonical_type.model_fields)
        assert transport_type.model_config.get("frozen") is True


@pytest.mark.parametrize(
    "field_name",
    [
        "raw_pdf_text",
        "statements",
        "selection_expansion",
        "debug_metrics",
    ],
)
def test_active_selection_rejects_removed_resolver_fields(field_name: str) -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ActiveSelectionRequest.model_validate(_selection_payload() | {field_name: None})


def test_active_selection_preserves_nullable_source_offsets() -> None:
    request = ActiveSelectionRequest.model_validate(
        _selection_payload() | {"source_offsets": {"start": None, "end": None}}
    )

    snapshot = ChatSelection.from_admitted_request(
        request,
        document_title="Trusted document",
    )

    assert request.source_offsets == SelectionOffsetRange(start=None, end=None)
    assert snapshot.source_offsets == SelectionOffsetRange(start=None, end=None)


def test_public_submit_admits_compact_shared_context() -> None:
    request = _admit_stream_request(_submit_stream_payload())

    assert isinstance(request, ChatStreamSubmitRequest)
    assert request.selections[0].sentence_indices == [2]
    assert request.selections[0].source_offsets == SelectionOffsetRange(
        start=10, end=20
    )


def test_public_edit_admits_only_replacement_context() -> None:
    request = _admit_stream_request(_edit_stream_payload())

    assert isinstance(request, ChatStreamEditRequest)
    assert request.text == "edited question"
    assert request.agent_runtime_override.reasoning_effort == "high"


def test_public_regenerate_variant_admits_only_runtime_and_target_fields() -> None:
    request = _admit_stream_request(_regenerate_stream_payload())

    assert isinstance(request, ChatStreamRegenerateRequest)
    assert request.agent_runtime_override.reasoning_effort == "high"


@pytest.mark.parametrize(
    "text",
    ["", " \n\t "],
)
@pytest.mark.parametrize("command", ["submit", "edit"])
def test_public_text_commands_reject_empty_and_whitespace_only_messages(
    text: str,
    command: str,
) -> None:
    payload = (
        _submit_stream_payload() if command == "submit" else _edit_stream_payload()
    )
    payload["text"] = text

    with pytest.raises(ValidationError):
        _CHAT_STREAM_REQUEST_ADAPTER.validate_python(payload)


@pytest.mark.parametrize("command", ["submit", "edit"])
@pytest.mark.parametrize(
    "text_length",
    [1, MAX_HUMAN_MESSAGE_CHARS],
)
def test_public_text_commands_accept_exact_message_boundaries(
    command: str,
    text_length: int,
) -> None:
    payload = (
        _submit_stream_payload() if command == "submit" else _edit_stream_payload()
    )
    payload["text"] = "x" * text_length

    request = _admit_stream_request(payload)

    assert len(request.text) == text_length


@pytest.mark.parametrize("command", ["submit", "edit"])
def test_public_text_commands_count_unicode_code_points(command: str) -> None:
    payload = (
        _submit_stream_payload() if command == "submit" else _edit_stream_payload()
    )
    payload["text"] = chr(0x1F600) * MAX_HUMAN_MESSAGE_CHARS

    request = _admit_stream_request(payload)

    assert len(request.text) == MAX_HUMAN_MESSAGE_CHARS

    payload["text"] += chr(0x1F600)
    with pytest.raises(ValidationError):
        _CHAT_STREAM_REQUEST_ADAPTER.validate_python(payload)


@pytest.mark.parametrize("command", ["submit", "edit"])
def test_public_text_commands_reject_message_over_limit(command: str) -> None:
    payload = (
        _submit_stream_payload() if command == "submit" else _edit_stream_payload()
    )
    payload["text"] = "x" * (MAX_HUMAN_MESSAGE_CHARS + 1)

    with pytest.raises(ValidationError):
        _CHAT_STREAM_REQUEST_ADAPTER.validate_python(payload)


@pytest.mark.parametrize("command", ["submit", "edit"])
@pytest.mark.parametrize(
    "extra_field",
    [
        "operation",
        "submission_id",
        "thread_id",
        "target_message_id",
        "assistant_message_id",
        "human_message_id",
        "message_id",
        "messageId",
        "trigger",
        "message",
        "action",
    ],
)
def test_public_text_commands_reject_legacy_wrappers_and_duplicate_ids(
    command: str,
    extra_field: str,
) -> None:
    payload = (
        _submit_stream_payload() if command == "submit" else _edit_stream_payload()
    )
    payload[extra_field] = "obsolete"

    with pytest.raises(ValidationError) as exc_info:
        _CHAT_STREAM_REQUEST_ADAPTER.validate_python(payload)

    assert any(
        error["loc"][-1] == extra_field and error["type"] == "extra_forbidden"
        for error in exc_info.value.errors()
    )


@pytest.mark.parametrize(
    "legacy_field",
    ["currentPdfName", "currentPdfDocumentId", "currentPdfPage"],
)
@pytest.mark.parametrize("command", ["submit", "edit"])
def test_public_text_commands_reject_removed_legacy_current_pdf_fields(
    legacy_field: str,
    command: str,
) -> None:
    payload = (
        _submit_stream_payload() if command == "submit" else _edit_stream_payload()
    )
    payload[legacy_field] = "legacy current PDF value"

    with pytest.raises(ValidationError) as exc_info:
        _CHAT_STREAM_REQUEST_ADAPTER.validate_python(payload)

    assert any(
        error["loc"][-1] == legacy_field and error["type"] == "extra_forbidden"
        for error in exc_info.value.errors()
    )


@pytest.mark.parametrize(
    "extra_field",
    [
        "message",
        "selections",
        "currentPdfName",
        "currentPdfDocumentId",
        "currentPdfPage",
        "workspaceState",
        "id",
        "thread_id",
        "trigger",
        "messageId",
        "action",
    ],
)
def test_chat_regenerate_request_rejects_new_or_derived_context_fields(
    extra_field: str,
) -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        _CHAT_STREAM_REQUEST_ADAPTER.validate_python(
            _regenerate_stream_payload() | {extra_field: "unexpected"}
        )


@pytest.mark.parametrize(
    "legacy_payload",
    [
        {
            "id": "00000000-0000-0000-0000-000000000001",
            "trigger": "submit-message",
            "message": {
                "id": "00000000-0000-0000-0000-000000000002",
                "role": "user",
                "parts": [{"type": "text", "text": "question"}],
            },
        },
        {
            "id": "00000000-0000-0000-0000-000000000001",
            "trigger": "regenerate-message",
            "messageId": "00000000-0000-0000-0000-000000000002",
        },
    ],
)
def test_public_stream_request_rejects_complete_legacy_ai_sdk_envelopes(
    legacy_payload: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        _CHAT_STREAM_REQUEST_ADAPTER.validate_python(legacy_payload)


def test_public_submit_accepts_selection_count_limit() -> None:
    payload = _submit_stream_payload()
    payload["selections"] = [_selection_payload() for _ in range(MAX_SELECTION_COUNT)]

    request = _admit_stream_request(payload)

    assert isinstance(request, ChatStreamSubmitRequest)
    assert len(request.selections) == MAX_SELECTION_COUNT


def test_public_submit_rejects_selection_count_over_limit() -> None:
    payload = _submit_stream_payload()
    payload["selections"] = [
        _selection_payload() for _ in range(MAX_SELECTION_COUNT + 1)
    ]

    with pytest.raises(ValidationError, match="must contain at most 32 items"):
        _CHAT_STREAM_REQUEST_ADAPTER.validate_python(payload)


def test_public_submit_accepts_selection_text_boundaries() -> None:
    payload = _submit_stream_payload()
    payload["selections"] = [
        _selection_payload(text=str(index % 10) * MAX_SELECTION_TEXT_CHARS)
        for index in range(MAX_SELECTION_COUNT)
    ]

    request = _admit_stream_request(payload)

    assert isinstance(request, ChatStreamSubmitRequest)
    assert len(request.selections) == MAX_SELECTION_COUNT
    assert all(
        len(selection.text) == MAX_SELECTION_TEXT_CHARS
        for selection in request.selections
    )
    assert sum(len(selection.text) for selection in request.selections) == (
        MAX_SELECTION_COUNT * MAX_SELECTION_TEXT_CHARS
    )


def test_public_submit_rejects_one_selection_over_text_limit() -> None:
    payload = _submit_stream_payload()
    payload["selections"] = [
        _selection_payload(text="a" * MAX_SELECTION_TEXT_CHARS),
        _selection_payload(text="b" * (MAX_SELECTION_TEXT_CHARS + 1)),
    ]

    with pytest.raises(ValidationError):
        _CHAT_STREAM_REQUEST_ADAPTER.validate_python(payload)


def test_malformed_later_selection_rejects_complete_request() -> None:
    payload = _submit_stream_payload()
    payload["selections"] = [
        _selection_payload(text="valid"),
        _selection_payload(text=" \n "),
    ]

    with pytest.raises(ValidationError):
        _CHAT_STREAM_REQUEST_ADAPTER.validate_python(payload)


@pytest.mark.parametrize("selections", [None, [], [_selection_payload()]])
def test_public_edit_request_rejects_selection_collection(
    selections: object,
) -> None:
    payload = _edit_stream_payload()
    payload["selections"] = selections

    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        _CHAT_STREAM_REQUEST_ADAPTER.validate_python(payload)


def test_chat_thread_create_rejects_initial_message() -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ChatThreadCreate.model_validate(
            {
                "title": "New thread",
                "initialMessage": {
                    "message": "No longer accepted",
                    "messageId": str(uuid4()),
                },
            }
        )


@pytest.mark.parametrize("command", ["submit", "edit"])
def test_public_text_commands_require_workspace_state(command: str) -> None:
    payload = (
        _submit_stream_payload() if command == "submit" else _edit_stream_payload()
    )
    payload.pop("workspaceState")

    with pytest.raises(ValidationError) as exc_info:
        _CHAT_STREAM_REQUEST_ADAPTER.validate_python(payload)

    assert any(
        error["loc"][-1] == "workspaceState" for error in exc_info.value.errors()
    )


def test_fork_request_requires_workspace_state() -> None:
    with pytest.raises(ValidationError) as exc_info:
        ChatForkRequest.model_validate({})

    assert any(error["loc"] == ("workspaceState",) for error in exc_info.value.errors())


@pytest.mark.parametrize("workspace_state", [None, {}, {"openDocumentIds": []}])
def test_fork_request_rejects_malformed_workspace_state(
    workspace_state: object,
) -> None:
    with pytest.raises(ValidationError):
        ChatForkRequest.model_validate({"workspaceState": workspace_state})


@pytest.mark.parametrize(
    ("schema", "payload"),
    [
        (
            ChatHumanHistoryMessageRead,
            {
                "id": str(uuid4()),
                "role": "human",
                "text": "question",
                "content": "legacy duplicate",
                "thread_id": str(uuid4()),
            },
        ),
        (
            ChatAssistantHistoryMessageRead,
            {
                "id": str(uuid4()),
                "role": "ai",
                "parts": [],
                "content": "legacy duplicate",
                "created_at": "2026-01-01T00:00:00Z",
            },
        ),
    ],
)
def test_history_rows_reject_removed_legacy_fields(schema, payload) -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        schema.model_validate(payload)
