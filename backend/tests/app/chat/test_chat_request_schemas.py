from __future__ import annotations

from uuid import UUID, uuid4

import pytest
from pydantic import ValidationError

from app.chat.schemas import (
    ActiveSelectionExpansionRequest,
    ActiveSelectionPageRequest,
    ActiveSelectionRectRequest,
    ActiveSelectionRequest,
    ChatForkRequest,
    ChatStreamRegenerateRequest,
    ChatStreamRequest,
    ChatStreamSubmitRequest,
    ChatThreadCreate,
    ChatThreadWorkspaceStateUpdate,
    SelectionMarkdownLocationInput,
    SelectionStatementInput,
)
from app.chat.context.selection_types import (
    MAX_SELECTION_COUNT,
    MAX_SELECTION_TEXT_CHARS,
    ChatSelection,
    ChatSelectionExpansion,
    ChatSelectionMarkdownLocation,
    ChatSelectionPage,
    ChatSelectionRect,
    ChatSelectionStatement,
)
from app.selection.contracts import (
    SelectionOffsetRange,
    SelectionStatementLabelInput,
)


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


def _submit_stream_payload(*, edit: bool = False) -> dict[str, object]:
    payload: dict[str, object] = {
        "id": str(uuid4()),
        "trigger": "submit-message",
        "message": {
            "id": str(uuid4()),
            "role": "user",
            "parts": [{"type": "text", "text": "new question"}],
        },
        **_shared_context_payload(),
    }
    if edit:
        payload["action"] = {
            "type": "edit",
            "targetMessageId": str(uuid4()),
        }
    return payload


def _regenerate_stream_payload() -> dict[str, object]:
    return {
        "id": str(uuid4()),
        "trigger": "regenerate-message",
        "messageId": str(uuid4()),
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


def test_active_selection_nested_requests_are_reused_as_immutable_domain_values() -> (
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

    selection = ChatSelection.from_admitted_request(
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

    assert selection.pages[0] is request.pages[0]
    assert selection.pages[0].rects[0] is request.pages[0].rects[0]
    assert selection.source_offsets is request.source_offsets
    assert selection.statements is not None
    assert selection.statements[0] is request.statements[0]
    assert selection.statements[0].labels[0] is request.statements[0].labels[0]
    assert (
        selection.statements[0].markdown_location
        is request.statements[0].markdown_location
    )
    assert selection.selection_expansion is request.selection_expansion


def test_selection_transport_subclasses_add_no_mutable_or_request_only_fields() -> None:
    pairs = (
        (ActiveSelectionRectRequest, ChatSelectionRect),
        (ActiveSelectionPageRequest, ChatSelectionPage),
        (SelectionMarkdownLocationInput, ChatSelectionMarkdownLocation),
        (SelectionStatementInput, ChatSelectionStatement),
        (ActiveSelectionExpansionRequest, ChatSelectionExpansion),
    )

    for transport_type, canonical_type in pairs:
        assert set(transport_type.model_fields) == set(canonical_type.model_fields)
        assert transport_type.model_config.get("frozen") is True
        assert "debug_metrics" not in transport_type.model_fields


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

    snapshot = ChatSelection.from_admitted_request(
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


@pytest.mark.parametrize("edit", [False, True])
def test_public_submit_variants_admit_and_sanitize_shared_context(edit: bool) -> None:
    request = ChatStreamRequest.model_validate(_submit_stream_payload(edit=edit)).root

    assert isinstance(request, ChatStreamSubmitRequest)
    assert request.selections[0].debug_metrics == {"selected_line_count": 2}
    assert request.action is not None if edit else request.action is None


def test_public_regenerate_variant_admits_only_runtime_and_target_fields() -> None:
    request = ChatStreamRequest.model_validate(_regenerate_stream_payload()).root

    assert isinstance(request, ChatStreamRegenerateRequest)
    assert request.agent_runtime_override.reasoning_effort == "high"


@pytest.mark.parametrize(
    "parts",
    [
        [{"type": "text", "text": ""}],
        [{"type": "text", "text": " \n\t "}],
        [
            {"type": "text", "text": "  "},
            {"type": "text", "text": "\n\t"},
        ],
    ],
)
@pytest.mark.parametrize("edit", [False, True])
def test_public_submit_variants_reject_blank_message_aggregate(
    parts: list[dict[str, str]],
    edit: bool,
) -> None:
    payload = _submit_stream_payload(edit=edit)
    message = payload["message"]
    assert isinstance(message, dict)
    message["parts"] = parts

    with pytest.raises(ValidationError, match="message text must not be blank"):
        ChatStreamRequest.model_validate(payload)


@pytest.mark.parametrize("edit", [False, True])
def test_public_submit_variants_preserve_nonblank_message_parts_in_order(
    edit: bool,
) -> None:
    payload = _submit_stream_payload(edit=edit)
    message = payload["message"]
    assert isinstance(message, dict)
    message["parts"] = [
        {"type": "text", "text": "  first"},
        {"type": "text", "text": ""},
        {"type": "text", "text": "\nsecond  "},
    ]

    request = ChatStreamRequest.model_validate(payload).root

    assert isinstance(request, ChatStreamSubmitRequest)
    assert [part.text for part in request.message.parts] == [
        "  first",
        "",
        "\nsecond  ",
    ]
    assert request.message.text == "  first\nsecond  "


@pytest.mark.parametrize("edit", [False, True])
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
    ],
)
def test_public_submit_variants_reject_lifecycle_and_path_identity_fields(
    edit: bool,
    extra_field: str,
) -> None:
    payload = _submit_stream_payload(edit=edit) | {extra_field: "obsolete"}

    with pytest.raises(ValidationError) as exc_info:
        ChatStreamRequest.model_validate(payload)

    assert any(
        error["loc"][-1] == extra_field and error["type"] == "extra_forbidden"
        for error in exc_info.value.errors()
    )


@pytest.mark.parametrize(
    "legacy_field",
    ["currentPdfName", "currentPdfDocumentId", "currentPdfPage"],
)
@pytest.mark.parametrize("edit", [False, True])
def test_public_submit_variants_reject_removed_legacy_current_pdf_fields(
    legacy_field: str,
    edit: bool,
) -> None:
    payload = _submit_stream_payload(edit=edit) | {
        legacy_field: "legacy current PDF value"
    }

    with pytest.raises(ValidationError) as exc_info:
        ChatStreamRequest.model_validate(payload)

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
    ],
)
def test_chat_regenerate_request_rejects_new_or_derived_context_fields(
    extra_field: str,
) -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ChatStreamRequest.model_validate(
            _regenerate_stream_payload() | {extra_field: "unexpected"}
        )


def test_public_submit_accepts_client_generated_message_id() -> None:
    message_id = uuid4()
    payload = _submit_stream_payload()
    message = payload["message"]
    assert isinstance(message, dict)
    message["id"] = str(message_id)

    request = ChatStreamRequest.model_validate(payload).root

    assert isinstance(request, ChatStreamSubmitRequest)
    assert request.message.id == message_id


@pytest.mark.parametrize(
    "message_id",
    [
        None,
        "not-a-uuid",
    ],
)
def test_public_submit_requires_valid_client_generated_message_id(
    message_id: str | None,
) -> None:
    payload = _submit_stream_payload()
    message = payload["message"]
    assert isinstance(message, dict)
    if message_id is None:
        message.pop("id")
    else:
        message["id"] = message_id

    with pytest.raises(ValidationError):
        ChatStreamRequest.model_validate(payload)


@pytest.mark.parametrize("edit", [False, True])
def test_public_submit_variants_accept_selection_count_limit(edit: bool) -> None:
    payload = _submit_stream_payload(edit=edit)
    payload["selections"] = [_selection_payload() for _ in range(MAX_SELECTION_COUNT)]

    request = ChatStreamRequest.model_validate(payload).root

    assert isinstance(request, ChatStreamSubmitRequest)
    assert len(request.selections) == MAX_SELECTION_COUNT


@pytest.mark.parametrize("edit", [False, True])
def test_public_submit_variants_reject_selection_count_over_limit(edit: bool) -> None:
    payload = _submit_stream_payload(edit=edit)
    payload["selections"] = [
        _selection_payload() for _ in range(MAX_SELECTION_COUNT + 1)
    ]

    with pytest.raises(ValidationError, match="must contain at most 32 items"):
        ChatStreamRequest.model_validate(payload)


@pytest.mark.parametrize("edit", [False, True])
def test_public_submit_variants_accept_selection_text_boundaries(edit: bool) -> None:
    payload = _submit_stream_payload(edit=edit)
    payload["selections"] = [
        _selection_payload(text=str(index % 10) * MAX_SELECTION_TEXT_CHARS)
        for index in range(MAX_SELECTION_COUNT)
    ]

    request = ChatStreamRequest.model_validate(payload).root

    assert isinstance(request, ChatStreamSubmitRequest)
    assert len(request.selections) == MAX_SELECTION_COUNT
    assert all(
        len(selection.text) == MAX_SELECTION_TEXT_CHARS
        for selection in request.selections
    )
    assert sum(len(selection.text) for selection in request.selections) == (
        MAX_SELECTION_COUNT * MAX_SELECTION_TEXT_CHARS
    )


@pytest.mark.parametrize("edit", [False, True])
def test_public_submit_variants_reject_one_selection_over_text_limit(
    edit: bool,
) -> None:
    payload = _submit_stream_payload(edit=edit)
    payload["selections"] = [
        _selection_payload(text="a" * MAX_SELECTION_TEXT_CHARS),
        _selection_payload(text="b" * (MAX_SELECTION_TEXT_CHARS + 1)),
    ]

    with pytest.raises(ValidationError):
        ChatStreamRequest.model_validate(payload)


def test_malformed_later_selection_rejects_complete_request() -> None:
    payload = _submit_stream_payload()
    payload["selections"] = [
        _selection_payload(text="valid"),
        _selection_payload(text=" \n "),
    ]

    with pytest.raises(ValidationError):
        ChatStreamRequest.model_validate(payload)


def test_public_edit_request_rejects_null_selection_collection() -> None:
    payload = _submit_stream_payload(edit=True)
    payload["selections"] = None

    with pytest.raises(ValidationError):
        ChatStreamRequest.model_validate(payload)


def test_chat_edit_distinguishes_omitted_from_explicit_empty_selections() -> None:
    omitted_payload = _submit_stream_payload(edit=True)
    omitted_payload.pop("selections")
    explicit_empty_payload = _submit_stream_payload(edit=True)
    explicit_empty_payload["selections"] = []

    omitted = ChatStreamRequest.model_validate(omitted_payload).root
    explicit_empty = ChatStreamRequest.model_validate(explicit_empty_payload).root

    assert isinstance(omitted, ChatStreamSubmitRequest)
    assert isinstance(explicit_empty, ChatStreamSubmitRequest)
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


@pytest.mark.parametrize("edit", [False, True])
def test_public_submit_variants_require_workspace_state(edit: bool) -> None:
    payload = _submit_stream_payload(edit=edit)
    payload.pop("workspaceState")

    with pytest.raises(ValidationError) as exc_info:
        ChatStreamRequest.model_validate(payload)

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
