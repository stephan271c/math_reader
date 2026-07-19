from __future__ import annotations

from uuid import UUID, uuid4

import pytest
from pydantic import BaseModel, ValidationError

from app.chat.schemas import (
    ActiveSelectionExpansionRequest,
    ActiveSelectionRectRequest,
    ActiveSelectionRequest,
    ChatEditRequest,
    ChatForkRequest,
    ChatRegenerateRequest,
    ChatRunRequest,
    ChatThreadCreate,
    ChatThreadWorkspaceStateUpdate,
    SelectionMarkdownLocationInput,
    SelectionStatementLabelInput,
    SelectionStatementInput,
)
from app.chat.context.selection_types import (
    MAX_SELECTION_COUNT,
    MAX_SELECTION_TEXT_CHARS,
    ChatSelectionExpansionSnapshot,
    ChatSelectionMarkdownLocationSnapshot,
    ChatSelectionOffsetSnapshot,
    ChatSelectionRectSnapshot,
    ChatSelectionSnapshot,
    ChatSelectionStatementSnapshot,
)
from app.documents.schemas import SelectionOffsetRange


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


def _shared_context_payload() -> dict[str, object]:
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
                "debug_metrics": {
                    "selected_line_count": 2,
                    "untrusted_metric": "discard me",
                },
            }
        ],
        "agentModel": "test-model",
        "agentApiKey": "test-key",
        "agentProvider": "test-provider",
        "agentBaseUrl": "https://provider.test/v1",
        "agentReasoningEffort": "high",
        "workspaceState": _workspace_payload(),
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


def test_active_selection_nested_requests_convert_once_to_detached_domain_models() -> (
    None
):
    request = ActiveSelectionRequest.model_validate(
        _selection_payload()
        | {
            "source_offsets": {"start": 10, "end": 20},
            "statements": [
                {
                    "statement_index": 4,
                    "name": "Theorem 2",
                    "labels": [
                        {"kind": "author_label", "type": "theorem", "label": "2"}
                    ],
                    "references": [1],
                    "markdown_location": {
                        "start_line": 2,
                        "end_line": 4,
                        "start_offset": 10,
                        "end_offset": 20,
                    },
                }
            ],
            "selection_expansion": {
                "original_offsets": {"start": 10, "end": 20},
                "expanded_offsets": {"start": 10, "end": 30},
                "threshold": 0.5,
                "expanded_statement_indices": [4],
                "expanded_statement_names": ["Theorem 2"],
            },
        }
    )

    snapshot = ChatSelectionSnapshot.from_admitted_selection_request(
        request,
        document_title="Trusted document",
    )

    assert type(request.pages[0].rects[0]) is ActiveSelectionRectRequest
    assert type(request.source_offsets) is SelectionOffsetRange
    assert request.statements is not None
    assert type(request.statements[0]) is SelectionStatementInput
    assert type(request.statements[0].labels[0]) is SelectionStatementLabelInput
    assert (
        type(request.statements[0].markdown_location) is SelectionMarkdownLocationInput
    )
    assert type(request.selection_expansion) is ActiveSelectionExpansionRequest
    assert type(request.selection_expansion.original_offsets) is SelectionOffsetRange

    assert type(snapshot.pages[0].rects[0]) is ChatSelectionRectSnapshot
    assert type(snapshot.source_offsets) is ChatSelectionOffsetSnapshot
    assert snapshot.source_offsets is not request.source_offsets
    assert snapshot.statements is not None
    assert type(snapshot.statements[0]) is ChatSelectionStatementSnapshot
    assert snapshot.statements[0].labels is not None
    assert snapshot.statements[0].labels[0] is not request.statements[0].labels[0]
    assert (
        type(snapshot.statements[0].markdown_location)
        is ChatSelectionMarkdownLocationSnapshot
    )
    assert snapshot.selection_expansion is not None
    assert type(snapshot.selection_expansion) is ChatSelectionExpansionSnapshot
    assert (
        snapshot.selection_expansion.original_offsets
        is not request.selection_expansion.original_offsets
    )


@pytest.mark.parametrize(
    "invalid_label",
    [
        {"kind": "author_label", "type": "theorem"},
        {
            "kind": "author_label",
            "type": "theorem",
            "label": "2",
            "unexpected": "value",
        },
        {"kind": True, "type": "theorem", "label": "2"},
        {"kind": "author_label", "type": 1, "label": "2"},
        {"kind": "author_label", "type": "theorem", "label": 2.0},
    ],
)
def test_active_selection_rejects_malformed_statement_labels(
    invalid_label: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        ActiveSelectionRequest.model_validate(
            _selection_payload()
            | {
                "statements": [
                    {
                        "statement_index": 4,
                        "name": "Theorem 2",
                        "labels": [invalid_label],
                    }
                ]
            }
        )


@pytest.mark.parametrize(
    "field_name",
    [
        "labels",
        "references",
        "used_by",
        "reference_names",
        "used_by_names",
        "matched_parts",
        "markdown_location",
        "proof_markdown_location",
    ],
)
def test_active_selection_rejects_explicit_null_statement_collections_and_locations(
    field_name: str,
) -> None:
    statement: dict[str, object] = {
        "statement_index": 4,
        "name": "Theorem 2",
        field_name: None,
    }

    with pytest.raises(ValidationError):
        ActiveSelectionRequest.model_validate(
            _selection_payload() | {"statements": [statement]}
        )


def test_active_selection_rejects_explicit_null_expanded_statement_names() -> None:
    with pytest.raises(ValidationError):
        ActiveSelectionRequest.model_validate(
            _selection_payload()
            | {
                "selection_expansion": {
                    "original_offsets": {"start": 10, "end": 20},
                    "expanded_offsets": {"start": 10, "end": 30},
                    "threshold": 0.5,
                    "expanded_statement_indices": [4],
                    "expanded_statement_names": None,
                }
            }
        )


def test_active_selection_preserves_nullable_statement_and_location_scalars() -> None:
    request = ActiveSelectionRequest.model_validate(
        _selection_payload()
        | {
            "source_offsets": {"start": None, "end": None},
            "statements": [
                {
                    "statement_index": 4,
                    "name": "Theorem 2",
                    "statement_type": None,
                    "author_label": None,
                    "system_number": None,
                    "coverage": None,
                    "markdown_location": {
                        "start_line": None,
                        "end_line": None,
                        "start_offset": None,
                        "end_offset": None,
                    },
                }
            ],
        }
    )

    snapshot = ChatSelectionSnapshot.from_admitted_selection_request(
        request,
        document_title="Trusted document",
    )

    assert request.source_offsets == SelectionOffsetRange(start=None, end=None)
    assert request.statements is not None
    assert request.statements[0].statement_type is None
    assert request.statements[0].markdown_location.start_line is None
    assert snapshot.statements is not None
    assert snapshot.statements[0].statement_type is None
    assert snapshot.statements[0].markdown_location is not None
    assert snapshot.statements[0].markdown_location.start_line is None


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
            "selections",
            "workspaceState",
        ):
            payload.pop(field_name)
    request = model_cls.model_validate(payload)

    if model_cls is not ChatRegenerateRequest:
        selections = request.model_dump()["selections"]
        assert selections[0]["debug_metrics"] == {"selected_line_count": 2}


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


@pytest.mark.parametrize("model_cls", [ChatRunRequest, ChatEditRequest])
@pytest.mark.parametrize(
    "legacy_field",
    ["currentPdfName", "currentPdfDocumentId", "currentPdfPage"],
)
def test_submit_and_edit_reject_removed_legacy_current_pdf_fields(
    model_cls: type[ChatRunRequest] | type[ChatEditRequest],
    legacy_field: str,
) -> None:
    payload: dict[str, object] = {
        "message": "question",
        "workspaceState": _workspace_payload(),
        legacy_field: "legacy current PDF value",
    }
    if model_cls is ChatRunRequest:
        payload.update(message_id=str(uuid4()), selections=[])

    with pytest.raises(ValidationError) as exc_info:
        model_cls.model_validate(payload)

    assert any(
        error["loc"] == (legacy_field,) and error["type"] == "extra_forbidden"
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
        selections=[],
        workspaceState=_workspace_payload(),
    )

    assert request.message_id == message_id


@pytest.mark.parametrize(
    "payload",
    [
        {
            "message": "new question",
            "selections": [],
            "workspaceState": _workspace_payload(),
        },
        {
            "message": "new question",
            "message_id": "not-a-uuid",
            "selections": [],
            "workspaceState": _workspace_payload(),
        },
    ],
)
def test_chat_run_request_requires_valid_client_generated_message_id(
    payload: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        ChatRunRequest.model_validate(payload)


def test_chat_run_request_requires_plural_selections() -> None:
    with pytest.raises(ValidationError) as exc_info:
        ChatRunRequest.model_validate(
            {
                "message": "question",
                "message_id": str(uuid4()),
                "workspaceState": _workspace_payload(),
            }
        )

    assert any(error["loc"] == ("selections",) for error in exc_info.value.errors())


@pytest.mark.parametrize("model_cls", [ChatRunRequest, ChatEditRequest])
def test_chat_commands_accept_selection_count_limit(
    model_cls: type[ChatRunRequest] | type[ChatEditRequest],
) -> None:
    payload = {
        "message": "question",
        "selections": [_selection_payload() for _ in range(MAX_SELECTION_COUNT)],
        "workspaceState": _workspace_payload(),
    }
    if model_cls is ChatRunRequest:
        payload["message_id"] = str(uuid4())

    assert len(model_cls.model_validate(payload).selections) == MAX_SELECTION_COUNT


@pytest.mark.parametrize("model_cls", [ChatRunRequest, ChatEditRequest])
def test_chat_commands_reject_selection_count_over_limit(
    model_cls: type[ChatRunRequest] | type[ChatEditRequest],
) -> None:
    payload = {
        "message": "question",
        "selections": [_selection_payload() for _ in range(MAX_SELECTION_COUNT + 1)],
        "workspaceState": _workspace_payload(),
    }
    if model_cls is ChatRunRequest:
        payload["message_id"] = str(uuid4())

    with pytest.raises(ValidationError, match="must contain at most 32 items"):
        model_cls.model_validate(payload)


@pytest.mark.parametrize("model_cls", [ChatRunRequest, ChatEditRequest])
def test_chat_commands_accept_per_selection_text_and_collection_boundaries(
    model_cls: type[ChatRunRequest] | type[ChatEditRequest],
) -> None:
    payload = {
        "message": "question",
        "selections": [
            _selection_payload(text=str(index % 10) * MAX_SELECTION_TEXT_CHARS)
            for index in range(MAX_SELECTION_COUNT)
        ],
        "workspaceState": _workspace_payload(),
    }
    if model_cls is ChatRunRequest:
        payload["message_id"] = str(uuid4())

    request = model_cls.model_validate(payload)

    assert len(request.selections) == MAX_SELECTION_COUNT
    assert all(
        len(selection.text) == MAX_SELECTION_TEXT_CHARS
        for selection in request.selections
    )
    assert sum(len(selection.text) for selection in request.selections) == (
        MAX_SELECTION_COUNT * MAX_SELECTION_TEXT_CHARS
    )


@pytest.mark.parametrize("model_cls", [ChatRunRequest, ChatEditRequest])
def test_chat_commands_reject_one_selection_over_text_limit(
    model_cls: type[ChatRunRequest] | type[ChatEditRequest],
) -> None:
    payload = {
        "message": "question",
        "selections": [
            _selection_payload(text="a" * MAX_SELECTION_TEXT_CHARS),
            _selection_payload(text="b" * (MAX_SELECTION_TEXT_CHARS + 1)),
        ],
        "workspaceState": _workspace_payload(),
    }
    if model_cls is ChatRunRequest:
        payload["message_id"] = str(uuid4())

    with pytest.raises(ValidationError):
        model_cls.model_validate(payload)


def test_malformed_later_selection_rejects_complete_request() -> None:
    with pytest.raises(ValidationError):
        ChatRunRequest.model_validate(
            {
                "message": "question",
                "message_id": str(uuid4()),
                "selections": [
                    _selection_payload(text="valid"),
                    _selection_payload(text=" \n "),
                ],
                "workspaceState": _workspace_payload(),
            }
        )


def test_chat_edit_request_rejects_null_selection_collection() -> None:
    with pytest.raises(ValidationError):
        ChatEditRequest.model_validate(
            {
                "message": "question",
                "workspaceState": _workspace_payload(),
                "selections": None,
            }
        )


def test_chat_edit_distinguishes_omitted_from_explicit_empty_selections() -> None:
    omitted = ChatEditRequest.model_validate(
        {"message": "question", "workspaceState": _workspace_payload()}
    )
    explicit_empty = ChatEditRequest.model_validate(
        {
            "message": "question",
            "selections": [],
            "workspaceState": _workspace_payload(),
        }
    )

    assert "selections" not in omitted.model_fields_set
    assert "selections" in explicit_empty.model_fields_set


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
