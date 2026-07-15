from __future__ import annotations

from uuid import uuid4

import pytest
from pydantic import BaseModel, ValidationError

from app.chat.schemas import (
    ChatEditRequest,
    ChatForkRequest,
    ChatRegenerateRequest,
    ChatRunRequest,
    ChatThreadCreate,
)


def _workspace_payload() -> dict[str, object]:
    document_id = str(uuid4())
    return {
        "openDocumentIds": [document_id],
        "activeDocumentId": document_id,
        "pageByDocumentId": {document_id: 2},
    }


def _shared_context_payload() -> dict[str, object]:
    document_id = str(uuid4())
    return {
        "selection": {
            "document_id": document_id,
            "text": "selected theorem",
            "pages": [
                {
                    "page_index": 0,
                    "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
                }
            ],
            "debug_metrics": {
                "selected_line_count": 2,
                "untrusted_metric": "discard me",
            },
        },
        "currentPdfName": "paper.pdf",
        "currentPdfDocumentId": document_id,
        "currentPdfPage": {
            "document_id": document_id,
            "page_index": 0,
            "page_number": 1,
        },
        "agentModel": "test-model",
        "agentApiKey": "test-key",
        "agentProvider": "test-provider",
        "agentBaseUrl": "https://provider.test/v1",
        "agentReasoningEffort": "high",
        "workspaceState": _workspace_payload(),
    }


@pytest.mark.parametrize(
    ("model_cls", "operation_payload"),
    [
        (
            ChatRunRequest,
            {"message": "new question", "message_id": str(uuid4())},
        ),
        (
            ChatRegenerateRequest,
            {"expected_assistant_message_id": str(uuid4())},
        ),
        (ChatEditRequest, {"message": "edited question"}),
    ],
)
def test_direct_chat_request_models_accept_only_their_documented_fields(
    model_cls: type[BaseModel],
    operation_payload: dict[str, object],
) -> None:
    payload = _shared_context_payload() | operation_payload
    if model_cls is ChatRegenerateRequest:
        for field_name in (
            "selection",
            "currentPdfName",
            "currentPdfDocumentId",
            "currentPdfPage",
            "workspaceState",
        ):
            payload.pop(field_name)
    request = model_cls.model_validate(payload)

    if model_cls is not ChatRegenerateRequest:
        selection = request.model_dump()["selection"]
        assert selection is not None
        assert selection["debug_metrics"] == {"selected_line_count": 2}


@pytest.mark.parametrize(
    ("model_cls", "valid_payload", "extra_field"),
    [
        *[
            (model_cls, valid_payload, extra_field)
            for model_cls, valid_payload in (
                (
                    ChatRunRequest,
                    {
                        "message": "new question",
                        "message_id": str(uuid4()),
                        "workspaceState": _workspace_payload(),
                    },
                ),
                (ChatRegenerateRequest, {}),
                (
                    ChatEditRequest,
                    {
                        "message": "edited question",
                        "workspaceState": _workspace_payload(),
                    },
                ),
            )
            for extra_field in (
                "operation",
                "submission_id",
                "thread_id",
                "target_message_id",
                "assistant_message_id",
                "human_message_id",
            )
        ],
        (ChatRegenerateRequest, {}, "message_id"),
        (
            ChatEditRequest,
            {
                "message": "edited question",
                "workspaceState": _workspace_payload(),
            },
            "message_id",
        ),
    ],
)
def test_direct_chat_request_models_reject_lifecycle_and_path_identity_fields(
    model_cls: type[BaseModel],
    valid_payload: dict[str, object],
    extra_field: str,
) -> None:
    with pytest.raises(ValidationError) as exc_info:
        model_cls.model_validate(valid_payload | {extra_field: "obsolete"})

    assert any(
        error["loc"] == (extra_field,) and error["type"] == "extra_forbidden"
        for error in exc_info.value.errors()
    )


@pytest.mark.parametrize(
    "extra_field",
    [
        "message",
        "selection",
        "currentPdfName",
        "currentPdfDocumentId",
        "currentPdfPage",
        "workspaceState",
    ],
)
def test_chat_regenerate_request_rejects_new_or_derived_context_fields(
    extra_field: str,
) -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ChatRegenerateRequest.model_validate({extra_field: "unexpected"})


def test_chat_run_request_accepts_client_generated_message_id() -> None:
    message_id = uuid4()

    request = ChatRunRequest(
        message="new question",
        message_id=message_id,
        workspaceState=_workspace_payload(),
    )

    assert request.message_id == message_id


@pytest.mark.parametrize(
    "payload",
    [
        {"message": "new question", "workspaceState": _workspace_payload()},
        {
            "message": "new question",
            "message_id": "not-a-uuid",
            "workspaceState": _workspace_payload(),
        },
    ],
)
def test_chat_run_request_requires_valid_client_generated_message_id(
    payload: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        ChatRunRequest.model_validate(payload)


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


@pytest.mark.parametrize(
    ("model_cls", "payload"),
    [
        (ChatRunRequest, {"message": "new", "message_id": str(uuid4())}),
        (ChatEditRequest, {"message": "edited"}),
        (ChatForkRequest, {}),
    ],
)
def test_workspace_commands_require_workspace_state(
    model_cls: type[BaseModel], payload: dict[str, object]
) -> None:
    with pytest.raises(ValidationError) as exc_info:
        model_cls.model_validate(payload)

    assert any(error["loc"] == ("workspaceState",) for error in exc_info.value.errors())


@pytest.mark.parametrize("workspace_state", [None, {}, {"openDocumentIds": []}])
def test_fork_request_rejects_malformed_workspace_state(
    workspace_state: object,
) -> None:
    with pytest.raises(ValidationError):
        ChatForkRequest.model_validate({"workspaceState": workspace_state})
