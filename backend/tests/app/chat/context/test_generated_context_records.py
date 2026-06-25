from __future__ import annotations

import ast
from pathlib import Path
from uuid import uuid4

import pytest

import app.chat.context.events.registry as registry
from app.chat.enums import ChatMessageRole
from app.chat.context.events.registry import (
    GeneratedContextBuildInputs,
    build_generated_context_drafts,
    context_event_order,
    generated_context_event_definition,
    generated_context_event_definitions,
    is_context_event,
    parse_generated_context_record,
)
from app.chat.context.generated import draft_from_persisted_context_message
from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.context.generated_metadata import (
    active_selection_context_metadata,
    mentioned_statements_context_metadata,
    project_document_events_context_metadata,
    reading_position_context_metadata,
)
from app.chat.context.generated_types import GeneratedContextMessageDraft
from app.chat.context.metadata_coercion import coerce_current_pdf_page_context
from app.chat.context.events.active_selection import (
    active_selection_from_generated_context_record,
    parse_active_selection_context_metadata,
)
from app.chat.context.events.mentioned_statements import (
    parse_mentioned_statements_context_metadata,
)
from app.chat.context.events.project_documents import (
    parse_project_document_events_context_metadata,
    parse_project_document_events_context_payload_strict,
    project_document_events_from_generated_context_record,
)
from app.chat.context.events.reading_position import (
    current_pdf_from_generated_context_record,
    parse_reading_position_context_metadata,
)
from app.chat.context.parse_errors import GeneratedContextMetadataParseError
from app.chat.context.generated_records import (
    ActiveSelectionGeneratedContext,
    GeneratedContextInvariantError,
    GeneratedContextRecord,
    MentionedStatementsGeneratedContext,
    ProjectDocumentGeneratedContext,
    ReadingPositionGeneratedContext,
    generated_context_record_order_key,
    required_generated_context_record_from_message,
)
from app.chat.context.project_document_context_types import ProjectDocumentContextEvent
from app.chat.models import ChatMessage
from app.projects.snapshots import ProjectDocumentSnapshot
from app.statement_index.types import (
    mentioned_statement_context_from_metadata,
    mentioned_statement_contexts_to_metadata,
)


BACKEND_ROOT = Path(__file__).resolve().parents[4]


def _valid_selection(document_id: str = "doc-1") -> dict[str, object]:
    return {
        "document_id": document_id,
        "document_title": "Paper.pdf",
        "pages": [
            {
                "page_index": 0,
                "rects": [{"x0": 1, "y0": 2.5, "x1": 3, "y1": 4}],
            }
        ],
        "text": "selected text",
    }


def _valid_mentioned_statement(document_id: str = "doc-1") -> dict[str, object]:
    return {
        "document_id": document_id,
        "document_title": "Paper.pdf",
        "statement_index": 1,
        "name": "Theorem 1",
        "reference_names": ["Lemma 1"],
        "used_by_names": [],
        "markdown_start_line": 1,
        "markdown_end_line": 2,
        "proof_markdown_start_line": None,
        "proof_markdown_end_line": None,
    }


def _project_document_event_metadata(document_id: str) -> dict[str, object]:
    return {
        "item": {
            "id": document_id,
            "title": "Paper.pdf",
            "status": "no_ocr_markdown",
            "is_current": False,
        },
        "snapshot": {
            "id": document_id,
            "title": "Paper.pdf",
            "status": "uploaded",
            "checksum_sha256": None,
            "source_pdf_sha256": None,
            "ocr_markdown_sha256": None,
            "ocr_blocks_sha256": None,
        },
    }


def _project_document_snapshot(
    document_id: str,
    *,
    title: str = "Paper.pdf",
    status: str = "uploaded",
    checksum_sha256: str | None = None,
    source_pdf_sha256: str | None = None,
    ocr_markdown_sha256: str | None = None,
    ocr_blocks_sha256: str | None = None,
) -> ProjectDocumentSnapshot:
    return ProjectDocumentSnapshot(
        id=document_id,
        title=title,
        status=status,
        checksum_sha256=checksum_sha256,
        source_pdf_sha256=source_pdf_sha256,
        ocr_markdown_sha256=ocr_markdown_sha256,
        ocr_blocks_sha256=ocr_blocks_sha256,
    )


def test_generated_context_event_registry_declares_canonical_order() -> None:
    definitions = generated_context_event_definitions()

    assert [definition.event for definition in definitions] == [
        "project_document_added",
        "project_document_changed",
        "reading_position",
        "mentioned_statements",
        "active_selection",
    ]
    assert [definition.order for definition in definitions] == [0, 1, 2, 3, 4]
    assert context_event_order("reading_position") == 2
    assert context_event_order("unknown") == 100
    assert context_event_order(None) == 100
    assert is_context_event("active_selection") is True
    assert is_context_event("unknown") is False
    assert generated_context_event_definition("active_selection") is not None
    assert generated_context_event_definition("unknown") is None


def test_generated_context_events_legacy_module_was_removed() -> None:
    assert not (BACKEND_ROOT / "app/chat/context/generated_context_events.py").exists()


def test_generated_records_has_no_direct_event_specific_imports() -> None:
    source = (BACKEND_ROOT / "app/chat/context/generated_records.py").read_text()
    tree = ast.parse(source)
    direct_event_imports = {
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module is not None
        if node.module.startswith("app.chat.context.events.")
        and node.module != "app.chat.context.events.registry"
    }

    assert direct_event_imports == set()
    assert "_typed_generated_context_record" not in source
    assert "_project_document_generated_context_record" not in source


@pytest.mark.parametrize(
    ("event", "metadata", "expected_type"),
    [
        (
            "project_document_added",
            lambda document_id: {
                "project_document_events": [
                    _project_document_event_metadata(document_id)
                ]
            },
            ProjectDocumentGeneratedContext,
        ),
        (
            "project_document_changed",
            lambda document_id: {
                "project_document_events": [
                    _project_document_event_metadata(document_id)
                ]
            },
            ProjectDocumentGeneratedContext,
        ),
        (
            "reading_position",
            lambda document_id: {
                "reading_position": {
                    "current_pdf_name": "Paper.pdf",
                    "document_id": document_id,
                },
                "current_pdf_page": {
                    "document_id": document_id,
                    "page_index": 0,
                    "page_number": 1,
                },
            },
            ReadingPositionGeneratedContext,
        ),
        (
            "mentioned_statements",
            lambda document_id: {
                "mentioned_statements": [_valid_mentioned_statement(document_id)]
            },
            MentionedStatementsGeneratedContext,
        ),
        (
            "active_selection",
            lambda document_id: {"selection": _valid_selection(document_id)},
            ActiveSelectionGeneratedContext,
        ),
    ],
)
def test_parse_generated_context_record_parses_typed_record(
    event: str,
    metadata,
    expected_type: type[GeneratedContextRecord],
) -> None:
    document_id = str(uuid4())
    human_id = uuid4()

    record = parse_generated_context_record(
        event,
        human_id,
        metadata(document_id),
    )

    assert isinstance(record, expected_type)
    assert record.event == event
    assert record.human_message_id == human_id


def test_parse_generated_context_record_rejects_unknown_events() -> None:
    with pytest.raises(GeneratedContextMetadataParseError, match="unknown"):
        parse_generated_context_record("unknown", uuid4(), {})


@pytest.mark.parametrize(
    ("parser", "metadata"),
    [
        pytest.param(
            parse_project_document_events_context_metadata,
            lambda document_id: {
                "project_document_events": [
                    _project_document_event_metadata(document_id)
                ]
            },
            id="project_document_added",
        ),
        pytest.param(
            parse_project_document_events_context_metadata,
            lambda document_id: {
                "project_document_events": [
                    _project_document_event_metadata(document_id)
                ]
            },
            id="project_document_changed",
        ),
        pytest.param(
            parse_reading_position_context_metadata,
            lambda document_id: {
                "reading_position": {
                    "current_pdf_name": "Paper.pdf",
                    "document_id": document_id,
                },
                "current_pdf_page": {
                    "document_id": document_id,
                    "page_index": 0,
                    "page_number": 1,
                },
            },
            id="reading_position",
        ),
        pytest.param(
            parse_mentioned_statements_context_metadata,
            lambda document_id: {
                "mentioned_statements": [_valid_mentioned_statement(document_id)]
            },
            id="mentioned_statements",
        ),
        pytest.param(
            parse_active_selection_context_metadata,
            lambda document_id: {"selection": _valid_selection(document_id)},
            id="active_selection",
        ),
    ],
)
def test_event_specific_strict_parser_rejects_extra_top_level_keys(
    parser,
    metadata,
) -> None:
    document_id = str(uuid4())

    with pytest.raises(
        GeneratedContextMetadataParseError,
        match="invalid keys",
    ):
        parser({**metadata(document_id), "extra": "value"})


def test_generated_context_uses_record_boundary_for_event_dispatch() -> None:
    source = (BACKEND_ROOT / "app/chat/context/generated.py").read_text()
    tree = ast.parse(source)
    import_from_nodes = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module is not None
    ]
    imported_modules = {node.module for node in import_from_nodes}

    assert "app.chat.context.generated_records" in imported_modules

    direct_event_imports = {
        node.module
        for node in import_from_nodes
        if node.module.startswith("app.chat.context.events")
    }
    assert direct_event_imports == set()

    from_message_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "from_message"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "GeneratedContextRecord"
    ]
    assert from_message_calls


def test_build_generated_context_drafts_returns_registry_ordered_drafts() -> None:
    document_id = str(uuid4())
    added_event = ProjectDocumentContextEvent(
        item={
            "id": document_id,
            "title": "Added.pdf",
            "status": "uploaded",
            "is_current": False,
        },
        snapshot=_project_document_snapshot(document_id),
    )
    changed_event = ProjectDocumentContextEvent(
        item={
            "id": document_id,
            "title": "Changed.pdf",
            "status": "uploaded",
            "is_current": False,
        },
        snapshot=_project_document_snapshot(
            document_id,
            ocr_markdown_sha256="ocr",
        ),
    )
    mentioned_statement = {
        "document_id": document_id,
        "document_title": "Paper.pdf",
        "statement_index": 1,
        "name": "Theorem 1",
        "reference_names": [],
        "used_by_names": [],
        "markdown_start_line": 1,
        "markdown_end_line": 2,
        "proof_markdown_start_line": None,
        "proof_markdown_end_line": None,
    }

    drafts = build_generated_context_drafts(
        GeneratedContextBuildInputs(
            selection=_valid_selection(document_id),
            current_pdf=CurrentPdfContext(
                name="Paper.pdf",
                document_id=document_id,
                page={
                    "document_id": document_id,
                    "page_index": 0,
                    "page_number": 1,
                },
            ),
            include_reading_position=True,
            project_documents_added=[added_event],
            project_documents_changed=[changed_event],
            mentioned_statements=[mentioned_statement],
        )
    )

    assert [draft.event for draft in drafts] == [
        "project_document_added",
        "project_document_changed",
        "reading_position",
        "mentioned_statements",
        "active_selection",
    ]


def test_build_generated_context_drafts_rejects_mismatched_registry_draft(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    definition = registry.generated_context_event_definition("active_selection")
    assert definition is not None
    monkeypatch.setattr(
        registry,
        "generated_context_event_definitions",
        lambda: (
            registry.GeneratedContextEventDefinition(
                event="active_selection",
                order=definition.order,
                record_parser=definition.record_parser,
                build_draft=lambda _inputs: GeneratedContextMessageDraft(
                    event="reading_position",
                    content="mismatch",
                    metadata_json={},
                ),
            ),
        ),
    )

    with pytest.raises(RuntimeError, match="active_selection"):
        build_generated_context_drafts(
            GeneratedContextBuildInputs(
                selection=None,
                current_pdf=CurrentPdfContext(name=None, document_id=None, page=None),
            )
        )


def test_generated_context_metadata_builders_emit_canonical_payloads() -> None:
    document_id = str(uuid4())
    selection = {
        "document_id": document_id,
        "pages": [{"page_index": 0, "rects": []}],
        "text": "selected text",
    }
    page = {
        "document_id": document_id,
        "page_index": 1,
        "page_number": 2,
        "confidence": "high",
    }
    event = ProjectDocumentContextEvent(
        item={
            "id": document_id,
            "title": "Paper.pdf",
            "status": "uploaded",
            "is_current": False,
        },
        snapshot=_project_document_snapshot(
            document_id,
            ocr_markdown_sha256="ocr",
        ),
    )
    statement = {
        "document_id": document_id,
        "document_title": "Paper.pdf",
        "statement_index": 1,
        "name": "Theorem 1",
        "reference_names": [],
        "used_by_names": [],
        "markdown_start_line": 1,
        "markdown_end_line": 2,
        "proof_markdown_start_line": None,
        "proof_markdown_end_line": None,
    }

    assert active_selection_context_metadata(selection) == {"selection": selection}
    assert reading_position_context_metadata(
        current_pdf_name="Paper.pdf",
        document_id=document_id,
        page=page,
    ) == {
        "reading_position": {
            "current_pdf_name": "Paper.pdf",
            "document_id": document_id,
        },
        "current_pdf_page": page,
    }
    assert project_document_events_context_metadata([event]) == {
        "project_document_events": [event.to_metadata()]
    }
    mentioned_statement_metadata = mentioned_statements_context_metadata([statement])
    assert mentioned_statement_metadata == {"mentioned_statements": [statement]}
    assert mentioned_statement_metadata["mentioned_statements"][0] is not statement

    with pytest.raises(ValueError, match="non-canonical"):
        mentioned_statements_context_metadata([{**statement, "unexpected": "value"}])


def test_mentioned_statement_metadata_serializers_reject_empty_sequences() -> None:
    with pytest.raises(ValueError, match="non-canonical"):
        mentioned_statement_contexts_to_metadata([])

    with pytest.raises(ValueError, match="non-canonical"):
        mentioned_statements_context_metadata([])


def test_build_generated_context_drafts_writes_project_document_events() -> None:
    document_id = str(uuid4())
    event = ProjectDocumentContextEvent(
        item={
            "id": document_id,
            "title": "Paper.pdf",
            "status": "uploaded",
            "is_current": False,
        },
        snapshot=_project_document_snapshot(document_id),
    )

    drafts = build_generated_context_drafts(
        GeneratedContextBuildInputs(
            selection=None,
            current_pdf=CurrentPdfContext(name=None, document_id=None, page=None),
            project_documents_added=[event],
        )
    )

    assert len(drafts) == 1
    assert drafts[0].metadata_json == {"project_document_events": [event.to_metadata()]}


def test_build_generated_context_drafts_skips_empty_project_document_events() -> None:
    drafts = build_generated_context_drafts(
        GeneratedContextBuildInputs(
            selection=None,
            current_pdf=CurrentPdfContext(name=None, document_id=None, page=None),
            project_documents_added=[],
            project_documents_changed=[],
        )
    )

    assert all(
        draft.event not in {"project_document_added", "project_document_changed"}
        for draft in drafts
    )


def test_build_generated_context_drafts_skips_empty_mentioned_statements() -> None:
    drafts = build_generated_context_drafts(
        GeneratedContextBuildInputs(
            selection=None,
            current_pdf=CurrentPdfContext(name=None, document_id=None, page=None),
            mentioned_statements=[],
        )
    )

    assert all(draft.event != "mentioned_statements" for draft in drafts)


def test_current_pdf_page_coercion_rejects_boolean_integers() -> None:
    assert (
        coerce_current_pdf_page_context(
            {
                "document_id": "doc-1",
                "page_index": True,
                "page_number": 2,
            }
        )
        is None
    )

    assert (
        coerce_current_pdf_page_context(
            {
                "document_id": "doc-1",
                "page_index": 1,
                "page_number": 2,
                "markdown_start_line": False,
                "markdown_end_line": 12,
            }
        )
        is None
    )


@pytest.mark.parametrize(
    "invalid_optional",
    [
        {"markdown_start_line": False},
        {"markdown_end_line": True},
        {"mapping_method": 1},
        {"confidence": 0.5},
    ],
)
def test_current_pdf_page_coercion_rejects_invalid_optional_fields(
    invalid_optional: dict[str, object],
) -> None:
    assert (
        coerce_current_pdf_page_context(
            {
                "document_id": "doc-1",
                "page_index": 1,
                "page_number": 2,
                **invalid_optional,
            }
        )
        is None
    )


def test_current_pdf_page_coercion_ignores_extra_keys() -> None:
    assert coerce_current_pdf_page_context(
        {
            "document_id": "doc-1",
            "page_index": 1,
            "page_number": 2,
            "legacy": "ignored",
        }
    ) == {
        "document_id": "doc-1",
        "page_index": 1,
        "page_number": 2,
    }


def test_generated_context_record_ignores_metadata_only_identity() -> None:
    human_id = uuid4()
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<active_selection>text</active_selection>",
        metadata_json={
            "generated_context": True,
            "context_event": "active_selection",
            "human_message_id": str(human_id),
            "selection": {
                "document_id": "doc-1",
                "pages": [{"page_index": 0, "rects": []}],
                "text": "selected text",
            },
        },
        is_generated_context=False,
    )

    record = GeneratedContextRecord.from_message(message)

    assert record is None


def test_required_generated_context_record_rejects_non_generated_row() -> None:
    human_id = uuid4()
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<active_selection>text</active_selection>",
        metadata_json={
            "generated_context": True,
            "context_event": "active_selection",
            "human_message_id": str(human_id),
            "selection": _valid_selection(),
        },
        is_generated_context=False,
    )

    with pytest.raises(
        GeneratedContextInvariantError,
        match="expected generated context row",
    ):
        required_generated_context_record_from_message(message)


def test_generated_context_record_reads_valid_reading_position() -> None:
    human_id = uuid4()
    page = {
        "document_id": "doc-1",
        "page_index": 2,
        "page_number": 3,
        "markdown_start_line": 10,
        "markdown_end_line": 12,
    }
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<reading_position>Current visible page: 3</reading_position>",
        metadata_json={
            "reading_position": {
                "current_pdf_name": "paper.pdf",
                "document_id": "doc-1",
            },
            "current_pdf_page": page,
        },
        is_generated_context=True,
        context_event="reading_position",
        context_human_message_id=human_id,
    )

    record = GeneratedContextRecord.from_message(message)

    assert record is not None
    assert required_generated_context_record_from_message(message) == record
    assert isinstance(record, ReadingPositionGeneratedContext)
    assert record.event == "reading_position"
    assert record.human_message_id == human_id
    current_pdf = current_pdf_from_generated_context_record(record)
    assert current_pdf.name == "paper.pdf"
    assert current_pdf.document_id == "doc-1"
    assert current_pdf.page == page
    assert record.metadata_json == {
        "reading_position": {
            "current_pdf_name": "paper.pdf",
            "document_id": "doc-1",
        },
        "current_pdf_page": page,
    }
    assert str(record.human_message_id) == str(human_id)
    record_from_message = GeneratedContextRecord.from_message(message)
    assert record_from_message is not None
    assert record_from_message.event == "reading_position"
    current_pdf_from_message = current_pdf_from_generated_context_record(
        record_from_message
    )
    assert current_pdf_from_message.name == "paper.pdf"
    assert current_pdf_from_message.document_id == "doc-1"
    assert current_pdf_from_message.page == page


def test_generated_context_record_reads_reading_position_with_null_page() -> None:
    human_id = uuid4()
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<reading_position>Current document: paper.pdf</reading_position>",
        metadata_json={
            "reading_position": {
                "current_pdf_name": "paper.pdf",
                "document_id": "doc-1",
            },
            "current_pdf_page": None,
        },
        is_generated_context=True,
        context_event="reading_position",
        context_human_message_id=human_id,
    )

    record = GeneratedContextRecord.from_message(message)

    assert record is not None
    assert isinstance(record, ReadingPositionGeneratedContext)
    assert record.current_pdf.name == "paper.pdf"
    assert record.current_pdf.document_id == "doc-1"
    assert record.current_pdf.page is None
    record_from_message = GeneratedContextRecord.from_message(message)
    assert record_from_message is not None
    assert current_pdf_from_generated_context_record(record_from_message).page is None


def test_strict_reading_position_parser_accepts_null_page() -> None:
    metadata = {
        "reading_position": {
            "current_pdf_name": "paper.pdf",
            "document_id": "doc-1",
        },
        "current_pdf_page": None,
    }

    assert parse_reading_position_context_metadata(metadata) == metadata


@pytest.mark.parametrize(
    ("metadata", "match"),
    [
        (
            {
                "reading_position": {
                    "current_pdf_name": "paper.pdf",
                    "document_id": "doc-1",
                },
            },
            "current_pdf_page",
        ),
        (
            {
                "reading_position": {
                    "current_pdf_name": "paper.pdf",
                    "document_id": "doc-1",
                },
                "current_pdf_page": {
                    "document_id": "doc-1",
                    "page_index": True,
                    "page_number": 3,
                },
            },
            "current_pdf_page",
        ),
        (
            {
                "reading_position": {"document_id": "doc-1"},
                "current_pdf_page": None,
            },
            "reading_position",
        ),
        (
            {
                "reading_position": {"current_pdf_name": "paper.pdf"},
                "current_pdf_page": None,
            },
            "reading_position",
        ),
    ],
)
def test_strict_reading_position_parser_rejects_malformed_payloads(
    metadata: dict[str, object],
    match: str,
) -> None:
    with pytest.raises(GeneratedContextMetadataParseError, match=match):
        parse_reading_position_context_metadata(metadata)


def test_generated_context_record_rejects_malformed_reading_position_page() -> None:
    metadata = {
        "reading_position": {
            "current_pdf_name": "paper.pdf",
            "document_id": "doc-1",
        },
        "current_pdf_page": {
            "document_id": "doc-1",
            "page_index": True,
            "page_number": 3,
        },
    }
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<reading_position>Current visible page: 3</reading_position>",
        metadata_json=metadata,
        is_generated_context=True,
        context_event="reading_position",
        context_human_message_id=uuid4(),
    )

    with pytest.raises(GeneratedContextMetadataParseError, match="current_pdf_page"):
        parse_reading_position_context_metadata(metadata)
    with pytest.raises(GeneratedContextInvariantError, match="metadata is malformed"):
        GeneratedContextRecord.from_message(message)


def test_generated_context_record_rejects_missing_reading_position_page_key() -> None:
    metadata = {
        "reading_position": {
            "current_pdf_name": "paper.pdf",
            "document_id": "doc-1",
        },
    }
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<reading_position>Current document: paper.pdf</reading_position>",
        metadata_json=metadata,
        is_generated_context=True,
        context_event="reading_position",
        context_human_message_id=uuid4(),
    )

    with pytest.raises(GeneratedContextMetadataParseError, match="current_pdf_page"):
        parse_reading_position_context_metadata(metadata)
    with pytest.raises(GeneratedContextInvariantError, match="metadata is malformed"):
        GeneratedContextRecord.from_message(message)


def test_generated_context_record_rejects_payload_identity_keys() -> None:
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<active_selection>text</active_selection>",
        metadata_json={
            "generated_context": True,
            "context_event": "active_selection",
            "human_message_id": str(uuid4()),
            "selection": _valid_selection(),
        },
        is_generated_context=True,
        context_event="active_selection",
        context_human_message_id=uuid4(),
    )

    with pytest.raises(GeneratedContextInvariantError, match="metadata is malformed"):
        GeneratedContextRecord.from_message(message)


def test_generated_context_record_rejects_wrong_role_generated_row() -> None:
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.human,
        content="<active_selection>selected</active_selection>",
        metadata_json={"selection": _valid_selection()},
        is_generated_context=True,
        context_event="active_selection",
        context_human_message_id=uuid4(),
    )

    with pytest.raises(
        GeneratedContextInvariantError,
        match="must use context role",
    ):
        GeneratedContextRecord.from_message(message)


@pytest.mark.parametrize("context_human_message_id", (None, "not-a-uuid"))
def test_generated_context_record_rejects_missing_or_invalid_human_id(
    context_human_message_id: object,
) -> None:
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<active_selection>selected</active_selection>",
        metadata_json={"selection": _valid_selection()},
        is_generated_context=True,
        context_event="active_selection",
        context_human_message_id=context_human_message_id,
    )

    with pytest.raises(
        GeneratedContextInvariantError,
        match="invalid generated context human message id",
    ):
        GeneratedContextRecord.from_message(message)


def test_generated_context_record_rejects_non_object_metadata() -> None:
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<active_selection>selected</active_selection>",
        metadata_json=["not an object"],  # type: ignore[arg-type]
        is_generated_context=True,
        context_event="active_selection",
        context_human_message_id=uuid4(),
    )

    with pytest.raises(
        GeneratedContextInvariantError,
        match="metadata must be an object",
    ):
        GeneratedContextRecord.from_message(message)


def test_generated_context_record_order_key_uses_event_order() -> None:
    thread_id = uuid4()
    human_id = uuid4()
    reading_position = ChatMessage(
        id=uuid4(),
        thread_id=thread_id,
        role=ChatMessageRole.context,
        content="<reading_position>Current visible page: 3</reading_position>",
        metadata_json={
            "reading_position": {
                "current_pdf_name": "paper.pdf",
                "document_id": "doc-1",
            },
            "current_pdf_page": None,
        },
        is_generated_context=True,
        context_event="reading_position",
        context_human_message_id=human_id,
    )
    active_selection = ChatMessage(
        id=uuid4(),
        thread_id=thread_id,
        role=ChatMessageRole.context,
        content="<active_selection>selected</active_selection>",
        metadata_json={"selection": _valid_selection()},
        is_generated_context=True,
        context_event="active_selection",
        context_human_message_id=human_id,
    )

    reading_position_record = GeneratedContextRecord.from_message(reading_position)
    active_selection_record = GeneratedContextRecord.from_message(active_selection)

    assert reading_position_record is not None
    assert active_selection_record is not None
    assert generated_context_record_order_key(
        reading_position_record,
        message_id=reading_position.id,
    ) < generated_context_record_order_key(
        active_selection_record,
        message_id=active_selection.id,
    )


def test_current_pdf_from_context_record_rejects_non_reading_position_events() -> None:
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<active_selection>selected</active_selection>",
        metadata_json={"selection": _valid_selection()},
        is_generated_context=True,
        context_event="active_selection",
        context_human_message_id=uuid4(),
    )

    record = GeneratedContextRecord.from_message(message)

    assert record is not None
    with pytest.raises(
        GeneratedContextInvariantError,
        match="Expected reading_position",
    ):
        current_pdf_from_generated_context_record(record)


def test_generated_context_record_rejects_wrong_typed_accessor() -> None:
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<reading_position>Current visible page: 3</reading_position>",
        metadata_json={
            "reading_position": {
                "current_pdf_name": "paper.pdf",
                "document_id": "doc-1",
            },
            "current_pdf_page": None,
        },
        is_generated_context=True,
        context_event="reading_position",
        context_human_message_id=uuid4(),
    )
    record = GeneratedContextRecord.from_message(message)

    assert isinstance(record, ReadingPositionGeneratedContext)
    with pytest.raises(
        GeneratedContextInvariantError,
        match="Expected active_selection",
    ):
        active_selection_from_generated_context_record(record)


def test_draft_from_persisted_context_message_reconstructs_context_draft() -> None:
    human_id = uuid4()
    selection = _valid_selection()
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<active_selection>selected</active_selection>",
        metadata_json={"selection": selection},
        is_generated_context=True,
        context_event="active_selection",
        context_human_message_id=human_id,
    )

    draft = draft_from_persisted_context_message(message)

    assert draft is not None
    assert draft.event == "active_selection"
    assert draft.content == "<active_selection>selected</active_selection>"
    assert draft.metadata_json == {
        "selection": {
            "document_id": "doc-1",
            "document_title": "Paper.pdf",
            "pages": [
                {
                    "page_index": 0,
                    "rects": [{"x0": 1.0, "y0": 2.5, "x1": 3.0, "y1": 4.0}],
                }
            ],
            "text": "selected text",
        }
    }


def test_draft_from_persisted_context_message_rejects_malformed_active_selection_metadata() -> (
    None
):
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<active_selection>selected</active_selection>",
        metadata_json={"selection": {"text": "selected"}},
        is_generated_context=True,
        context_event="active_selection",
        context_human_message_id=uuid4(),
    )

    with pytest.raises(GeneratedContextInvariantError, match="metadata is malformed"):
        draft_from_persisted_context_message(message)


def test_generated_context_record_active_selection_returns_parsed_selection() -> None:
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<active_selection>selected</active_selection>",
        metadata_json={"selection": _valid_selection()},
        is_generated_context=True,
        context_event="active_selection",
        context_human_message_id=uuid4(),
    )

    record = GeneratedContextRecord.from_message(message)

    assert record is not None
    assert isinstance(record, ActiveSelectionGeneratedContext)
    assert active_selection_from_generated_context_record(record) == {
        "document_id": "doc-1",
        "document_title": "Paper.pdf",
        "pages": [
            {
                "page_index": 0,
                "rects": [{"x0": 1.0, "y0": 2.5, "x1": 3.0, "y1": 4.0}],
            }
        ],
        "text": "selected text",
    }


def test_generated_context_record_active_selection_rejects_malformed_selection() -> (
    None
):
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<active_selection>selected</active_selection>",
        metadata_json={"selection": {"text": "selected"}},
        is_generated_context=True,
        context_event="active_selection",
        context_human_message_id=uuid4(),
    )

    with pytest.raises(GeneratedContextInvariantError, match="metadata is malformed"):
        GeneratedContextRecord.from_message(message)


def test_generated_context_metadata_parses_active_selection() -> None:
    metadata = {
        "selection": {
            **_valid_selection(),
            "statements": [
                {
                    "statement_index": 1,
                    "name": "Theorem 1",
                    "references": [2],
                    "reference_names": ["Lemma 1"],
                    "coverage": 0.75,
                }
            ],
            "selection_expansion": {
                "original_offsets": {"start": 1, "end": 5},
                "expanded_offsets": {"start": 1, "end": 8},
                "threshold": 0.5,
                "expanded_statement_indices": [1, 2],
                "expanded_statement_names": ["Theorem 1"],
            },
            "debug_metrics": {"selected_line_count": 2},
        },
    }

    parsed = parse_active_selection_context_metadata(metadata)

    assert parsed == {
        "selection": {
            "document_id": "doc-1",
            "document_title": "Paper.pdf",
            "pages": [
                {
                    "page_index": 0,
                    "rects": [{"x0": 1.0, "y0": 2.5, "x1": 3.0, "y1": 4.0}],
                }
            ],
            "text": "selected text",
            "statements": [
                {
                    "statement_index": 1,
                    "name": "Theorem 1",
                    "references": [2],
                    "reference_names": ["Lemma 1"],
                    "coverage": 0.75,
                }
            ],
            "selection_expansion": {
                "original_offsets": {"start": 1, "end": 5},
                "expanded_offsets": {"start": 1, "end": 8},
                "threshold": 0.5,
                "expanded_statement_indices": [1, 2],
                "expanded_statement_names": ["Theorem 1"],
            },
            "debug_metrics": {"selected_line_count": 2},
        }
    }
    assert parsed is not metadata
    assert parsed["selection"] is not metadata["selection"]


@pytest.mark.parametrize(
    "metadata",
    [
        {
            "selection": {
                "document_id": "doc-1",
                "pages": [{"page_index": True, "rects": []}],
                "text": "selected text",
            }
        },
        {
            "selection": {
                "document_id": "doc-1",
                "pages": [
                    {
                        "page_index": 0,
                        "rects": [{"x0": False, "y0": 0, "x1": 1, "y1": 1}],
                    }
                ],
                "text": "selected text",
            }
        },
        {
            "selection": {
                **_valid_selection(),
                "statements": [{"statement_index": True, "name": "Bad"}],
            }
        },
        {
            "selection": {
                **_valid_selection(),
                "selection_expansion": {
                    "original_offsets": {"start": None, "end": 1},
                    "expanded_offsets": {"start": 0, "end": 2},
                    "threshold": 0.5,
                    "expanded_statement_indices": [1],
                },
            }
        },
        {
            "selection": {
                **_valid_selection(),
                "selection_expansion": {
                    "original_offsets": {"start": 0, "end": 1},
                    "expanded_offsets": {"start": 0, "end": 2},
                    "threshold": 0.5,
                    "expanded_statement_indices": [False],
                },
            }
        },
        {
            "selection": {
                **_valid_selection(),
                "selection_expansion": {
                    "original_offsets": {"start": 0, "end": 1},
                    "expanded_offsets": {"start": 0, "end": 2},
                    "threshold": 0.5,
                    "expanded_statement_indices": [1],
                    "unexpected": "field",
                },
            }
        },
    ],
)
def test_generated_context_metadata_rejects_malformed_selection_numbers(
    metadata: dict[str, object],
) -> None:
    with pytest.raises(GeneratedContextMetadataParseError, match="active_selection"):
        parse_active_selection_context_metadata(metadata)


def test_draft_from_persisted_context_message_rejects_unknown_events() -> None:
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<unknown>ignored</unknown>",
        metadata_json={},
        is_generated_context=True,
        context_event="unknown",
        context_human_message_id=uuid4(),
    )

    with pytest.raises(GeneratedContextInvariantError, match="unknown"):
        draft_from_persisted_context_message(message)


def test_draft_from_persisted_context_message_rejects_malformed_reading_position_metadata() -> (
    None
):
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<reading_position>bad</reading_position>",
        metadata_json={"reading_position": "bad", "current_pdf_page": None},
        is_generated_context=True,
        context_event="reading_position",
        context_human_message_id=uuid4(),
    )

    with pytest.raises(GeneratedContextInvariantError, match="metadata is malformed"):
        draft_from_persisted_context_message(message)


@pytest.mark.parametrize(
    "reading_position",
    [
        {"current_pdf_name": 7, "document_id": "doc-1"},
        {"current_pdf_name": "Paper.pdf", "document_id": False},
        {"document_id": "doc-1"},
        {"current_pdf_name": "Paper.pdf"},
    ],
)
def test_generated_context_metadata_rejects_invalid_reading_position_fields(
    reading_position: dict[str, object],
) -> None:
    metadata = {"reading_position": reading_position, "current_pdf_page": None}
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<reading_position>bad</reading_position>",
        metadata_json=metadata,
        is_generated_context=True,
        context_event="reading_position",
        context_human_message_id=uuid4(),
    )

    with pytest.raises(GeneratedContextMetadataParseError, match="reading_position"):
        parse_reading_position_context_metadata(metadata)
    with pytest.raises(GeneratedContextInvariantError, match="metadata is malformed"):
        draft_from_persisted_context_message(message)


def test_draft_from_persisted_context_message_reconstructs_reading_position() -> None:
    document_id = str(uuid4())
    page = {
        "document_id": document_id,
        "page_index": 2,
        "page_number": 3,
        "markdown_start_line": 10,
        "confidence": "high",
    }
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<reading_position>Current visible page: 3</reading_position>",
        metadata_json={
            "reading_position": {
                "current_pdf_name": "Paper.pdf",
                "document_id": document_id,
            },
            "current_pdf_page": page,
        },
        is_generated_context=True,
        context_event="reading_position",
        context_human_message_id=uuid4(),
    )

    draft = draft_from_persisted_context_message(message)

    assert draft is not None
    assert draft.event == "reading_position"
    assert draft.metadata_json == {
        "reading_position": {
            "current_pdf_name": "Paper.pdf",
            "document_id": document_id,
        },
        "current_pdf_page": page,
    }


def test_draft_from_persisted_context_message_reconstructs_project_document_event() -> (
    None
):
    document_id = str(uuid4())
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<project_document_added>doc</project_document_added>",
        metadata_json={
            "project_document_events": [_project_document_event_metadata(document_id)]
        },
        is_generated_context=True,
        context_event="project_document_added",
        context_human_message_id=uuid4(),
    )

    draft = draft_from_persisted_context_message(message)

    assert draft is not None
    assert draft.event == "project_document_added"
    assert draft.metadata_json == {
        "project_document_events": [_project_document_event_metadata(document_id)]
    }


def test_generated_context_metadata_rejects_empty_project_document_events() -> None:
    with pytest.raises(GeneratedContextMetadataParseError, match="project-document"):
        parse_project_document_events_context_metadata({"project_document_events": []})


def test_empty_project_document_events_fail_persisted_draft_reconstruction() -> None:
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<project_document_added></project_document_added>",
        metadata_json={"project_document_events": []},
        is_generated_context=True,
        context_event="project_document_added",
        context_human_message_id=uuid4(),
    )

    with pytest.raises(GeneratedContextInvariantError, match="metadata is malformed"):
        draft_from_persisted_context_message(message)
    with pytest.raises(GeneratedContextInvariantError, match="metadata is malformed"):
        GeneratedContextRecord.from_message(message)


def test_project_document_strict_payload_parser_parses_raw_payload_once() -> None:
    document_id = str(uuid4())
    event_metadata = _project_document_event_metadata(document_id)

    parsed = parse_project_document_events_context_payload_strict(
        {"project_document_events": [event_metadata]}
    )

    assert [event.item["id"] for event in parsed.events] == [document_id]
    assert parsed.events[0].to_metadata() == event_metadata
    assert parsed.metadata == {"project_document_events": [event_metadata]}


@pytest.mark.parametrize(
    "event_metadata",
    [
        {**_project_document_event_metadata("doc-1"), "extra": "legacy"},
        {
            **_project_document_event_metadata("doc-1"),
            "item": {
                **_project_document_event_metadata("doc-1")["item"],
                "extra": "legacy",
            },
        },
        {
            **_project_document_event_metadata("doc-1"),
            "snapshot": {
                **_project_document_event_metadata("doc-1")["snapshot"],
                "extra": "legacy",
            },
        },
    ],
)
def test_project_document_strict_payload_parser_normalizes_legacy_nested_keys(
    event_metadata: dict[str, object],
) -> None:
    parsed = parse_project_document_events_context_payload_strict(
        {"project_document_events": [event_metadata]}
    )

    assert parsed.metadata == {
        "project_document_events": [_project_document_event_metadata("doc-1")]
    }


@pytest.mark.parametrize(
    ("metadata", "match"),
    [
        ("bad", "must be an object"),
        ({}, "missing project_document_events"),
        (
            {
                "project_document_events": [_project_document_event_metadata("doc-1")],
                "extra": True,
            },
            "invalid keys",
        ),
        ({"project_document_events": "bad"}, "malformed project_document_events"),
        ({"project_document_events": []}, "malformed project_document_events"),
        (
            {
                "project_document_events": [
                    {"item": {"id": "doc-1", "title": "Paper.pdf"}}
                ]
            },
            "malformed project_document_events",
        ),
    ],
)
def test_project_document_strict_payload_parser_rejects_malformed_payloads(
    metadata: object,
    match: str,
) -> None:
    with pytest.raises(GeneratedContextMetadataParseError, match=match):
        parse_project_document_events_context_payload_strict(metadata)


@pytest.mark.parametrize(
    ("event", "document_count"),
    [
        ("project_document_added", 1),
        ("project_document_changed", 1),
        ("project_document_added", 2),
        ("project_document_changed", 2),
    ],
)
def test_non_empty_project_document_events_parse_and_reconstruct(
    event: str,
    document_count: int,
) -> None:
    events = [
        _project_document_event_metadata(str(uuid4()))
        for _index in range(document_count)
    ]
    metadata = {"project_document_events": events}
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content=f"<{event}>docs</{event}>",
        metadata_json=metadata,
        is_generated_context=True,
        context_event=event,
        context_human_message_id=uuid4(),
    )

    parsed = parse_project_document_events_context_metadata(metadata)
    draft = draft_from_persisted_context_message(message)

    assert parsed == metadata
    assert draft is not None
    assert draft.event == event
    assert draft.metadata_json == metadata


def test_draft_from_persisted_context_message_rejects_malformed_project_document_event() -> (
    None
):
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<project_document_added>doc</project_document_added>",
        metadata_json={
            "project_document_events": [
                {
                    "item": {"id": str(uuid4()), "title": "Bad.pdf"},
                    "snapshot": {"id": str(uuid4()), "title": "Bad.pdf"},
                }
            ]
        },
        is_generated_context=True,
        context_event="project_document_added",
        context_human_message_id=uuid4(),
    )

    with pytest.raises(GeneratedContextInvariantError, match="metadata is malformed"):
        draft_from_persisted_context_message(message)


def test_draft_rejects_malformed_mentioned_statement_items() -> None:
    document_id = str(uuid4())
    statement = {
        "document_id": document_id,
        "document_title": "Paper.pdf",
        "statement_index": 1,
        "name": "Theorem 1",
        "reference_names": ["Lemma 1"],
        "used_by_names": [],
        "markdown_start_line": 1,
        "markdown_end_line": 2,
        "proof_markdown_start_line": None,
        "proof_markdown_end_line": None,
    }
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<mentioned_statements>Theorem 1</mentioned_statements>",
        metadata_json={"mentioned_statements": [statement, {"name": "bad"}]},
        is_generated_context=True,
        context_event="mentioned_statements",
        context_human_message_id=uuid4(),
    )

    with pytest.raises(GeneratedContextInvariantError, match="metadata is malformed"):
        draft_from_persisted_context_message(message)


@pytest.mark.parametrize(
    ("line_field", "invalid_value"),
    [
        ("markdown_start_line", False),
        ("markdown_end_line", True),
        ("proof_markdown_start_line", False),
        ("proof_markdown_end_line", "12"),
    ],
)
def test_generated_metadata_rejects_mentioned_statement_items_with_invalid_lines(
    line_field: str,
    invalid_value: object,
) -> None:
    document_id = str(uuid4())
    statement = {
        "document_id": document_id,
        "document_title": "Paper.pdf",
        "statement_index": 1,
        "name": "Theorem 1",
        "reference_names": ["Lemma 1"],
        "used_by_names": [],
        "markdown_start_line": 1,
        "markdown_end_line": 2,
        "proof_markdown_start_line": None,
        "proof_markdown_end_line": None,
    }
    malformed_statement = {
        **statement,
        "statement_index": 2,
        "name": "Theorem 2",
        line_field: invalid_value,
    }
    metadata = {"mentioned_statements": [statement, malformed_statement]}
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<mentioned_statements>Theorem 1</mentioned_statements>",
        metadata_json=metadata,
        is_generated_context=True,
        context_event="mentioned_statements",
        context_human_message_id=uuid4(),
    )

    with pytest.raises(
        GeneratedContextMetadataParseError,
        match="mentioned_statements",
    ):
        parse_mentioned_statements_context_metadata(metadata)
    with pytest.raises(GeneratedContextInvariantError, match="metadata is malformed"):
        draft_from_persisted_context_message(message)


def test_mentioned_statement_parser_rejects_bool_statement_index() -> None:
    statement = _valid_mentioned_statement(str(uuid4()))
    statement["statement_index"] = True

    assert mentioned_statement_context_from_metadata(statement) is None

    with pytest.raises(
        GeneratedContextMetadataParseError,
        match="mentioned_statements",
    ):
        parse_mentioned_statements_context_metadata(
            {"mentioned_statements": [statement]}
        )


@pytest.mark.parametrize(
    "line_field",
    [
        "markdown_start_line",
        "markdown_end_line",
        "proof_markdown_start_line",
        "proof_markdown_end_line",
    ],
)
def test_generated_metadata_rejects_mentioned_statement_items_with_missing_lines(
    line_field: str,
) -> None:
    document_id = str(uuid4())
    statement = _valid_mentioned_statement(document_id)
    malformed_statement = {
        **statement,
        "statement_index": 2,
        "name": "Theorem 2",
    }
    malformed_statement.pop(line_field)
    metadata = {"mentioned_statements": [statement, malformed_statement]}
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<mentioned_statements>Theorem 1</mentioned_statements>",
        metadata_json=metadata,
        is_generated_context=True,
        context_event="mentioned_statements",
        context_human_message_id=uuid4(),
    )

    with pytest.raises(
        GeneratedContextMetadataParseError,
        match="mentioned_statements",
    ):
        parse_mentioned_statements_context_metadata(metadata)
    with pytest.raises(GeneratedContextInvariantError, match="metadata is malformed"):
        draft_from_persisted_context_message(message)


@pytest.mark.parametrize(
    ("relationship_field", "invalid_value"),
    [
        ("reference_names", "Lemma 1"),
        ("reference_names", ["Lemma 1", 3]),
        ("used_by_names", "Theorem 2"),
        ("used_by_names", ["Theorem 2", 3]),
    ],
)
def test_generated_metadata_rejects_mentioned_statement_relationship_lists(
    relationship_field: str,
    invalid_value: object,
) -> None:
    document_id = str(uuid4())
    statement = _valid_mentioned_statement(document_id)
    malformed_statement = {
        **statement,
        "statement_index": 2,
        "name": "Theorem 2",
        relationship_field: invalid_value,
    }
    metadata = {"mentioned_statements": [statement, malformed_statement]}
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<mentioned_statements>Theorem 1</mentioned_statements>",
        metadata_json=metadata,
        is_generated_context=True,
        context_event="mentioned_statements",
        context_human_message_id=uuid4(),
    )

    with pytest.raises(
        GeneratedContextMetadataParseError,
        match="mentioned_statements",
    ):
        parse_mentioned_statements_context_metadata(metadata)
    with pytest.raises(GeneratedContextInvariantError, match="metadata is malformed"):
        draft_from_persisted_context_message(message)


@pytest.mark.parametrize("relationship_field", ["reference_names", "used_by_names"])
def test_generated_metadata_rejects_absent_mentioned_statement_relationship_lists(
    relationship_field: str,
) -> None:
    statement = _valid_mentioned_statement(str(uuid4()))
    statement.pop(relationship_field)
    metadata = {"mentioned_statements": [statement]}
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<mentioned_statements>Theorem 1</mentioned_statements>",
        metadata_json=metadata,
        is_generated_context=True,
        context_event="mentioned_statements",
        context_human_message_id=uuid4(),
    )

    with pytest.raises(
        GeneratedContextMetadataParseError,
        match="mentioned_statements",
    ):
        parse_mentioned_statements_context_metadata(metadata)
    with pytest.raises(GeneratedContextInvariantError, match="metadata is malformed"):
        draft_from_persisted_context_message(message)


def test_generated_metadata_rejects_empty_mentioned_statements() -> None:
    metadata = {"mentioned_statements": []}
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<mentioned_statements></mentioned_statements>",
        metadata_json=metadata,
        is_generated_context=True,
        context_event="mentioned_statements",
        context_human_message_id=uuid4(),
    )

    with pytest.raises(
        GeneratedContextMetadataParseError,
        match="mentioned_statements",
    ):
        parse_mentioned_statements_context_metadata(metadata)
    with pytest.raises(GeneratedContextInvariantError, match="metadata is malformed"):
        draft_from_persisted_context_message(message)


def test_generated_context_record_rejects_malformed_payload_at_boundary() -> None:
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<reading_position>bad</reading_position>",
        metadata_json={
            "reading_position": "bad",
            "current_pdf_page": {
                "document_id": "doc-1",
                "page_index": "not-an-int",
                "page_number": 3,
            },
            "project_document": "bad",
            "project_document_snapshot": "bad",
        },
        is_generated_context=True,
        context_event="reading_position",
        context_human_message_id=uuid4(),
    )

    with pytest.raises(GeneratedContextInvariantError, match="metadata is malformed"):
        GeneratedContextRecord.from_message(message)


def test_generated_context_record_reads_project_document_event() -> None:
    human_id = uuid4()
    document_id = str(uuid4())
    event_metadata = _project_document_event_metadata(document_id)
    item = event_metadata["item"]
    snapshot = event_metadata["snapshot"]
    assert isinstance(item, dict)
    assert isinstance(snapshot, dict)
    item["status"] = "uploaded"
    snapshot["ocr_markdown_sha256"] = "ocr"
    snapshot["ocr_blocks_sha256"] = "blocks"
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<project_document_changed>doc</project_document_changed>",
        metadata_json={"project_document_events": [event_metadata]},
        is_generated_context=True,
        context_event="project_document_changed",
        context_human_message_id=human_id,
    )

    record = GeneratedContextRecord.from_message(message)

    assert record is not None
    events = project_document_events_from_generated_context_record(record)
    event = events[0]
    assert event is not None
    assert event.item["id"] == document_id
    assert event.item["status"] == "ocr_markdown_no_rag_chunks"
    assert event.snapshot.ocr_markdown_sha256 == "ocr"
    assert "has_ocr" not in event.snapshot.to_metadata()


def test_generated_context_record_reads_aggregated_project_document_events() -> None:
    human_id = uuid4()
    document_ids = [str(uuid4()), str(uuid4())]
    events_metadata = [
        _project_document_event_metadata(document_ids[0]),
        _project_document_event_metadata(document_ids[1]),
    ]
    for event_metadata, title in zip(
        events_metadata, ["First.pdf", "Second.pdf"], strict=True
    ):
        item = event_metadata["item"]
        snapshot = event_metadata["snapshot"]
        assert isinstance(item, dict)
        assert isinstance(snapshot, dict)
        item["title"] = title
        snapshot["title"] = title
    second_snapshot = events_metadata[1]["snapshot"]
    assert isinstance(second_snapshot, dict)
    second_snapshot["ocr_markdown_sha256"] = "ocr"
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<project_document_added>docs</project_document_added>",
        metadata_json={"project_document_events": events_metadata},
        is_generated_context=True,
        context_event="project_document_added",
        context_human_message_id=human_id,
    )

    record = GeneratedContextRecord.from_message(message)

    assert record is not None
    events = project_document_events_from_generated_context_record(record)
    assert [event.item["id"] for event in events] == document_ids
    assert [event.snapshot.id for event in events] == document_ids


@pytest.mark.parametrize(
    "event_metadata",
    [
        {"item": {"id": "doc-1", "title": "Paper.pdf"}, "snapshot": {}},
        {
            "item": {
                "id": "doc-1",
                "title": "Paper.pdf",
                "status": "uploaded",
                "is_current": False,
            },
            "snapshot": {
                "id": "doc-1",
                "title": "Paper.pdf",
                "status": "uploaded",
            },
        },
    ],
)
def test_generated_context_metadata_rejects_malformed_project_document_event(
    event_metadata: object,
) -> None:
    with pytest.raises(GeneratedContextMetadataParseError, match="project-document"):
        parse_project_document_events_context_metadata(
            {"project_document_events": [event_metadata]},
        )


def test_generated_context_record_rejects_historical_project_document_shapes() -> None:
    document_id = str(uuid4())
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<project_document_added>doc</project_document_added>",
        metadata_json={
            "project_document": {"id": document_id, "title": "Paper.pdf"},
            "project_document_snapshot": {
                "id": document_id,
                "title": "Paper.pdf",
                "status": "uploaded",
            },
            "project_documents": [
                {"id": document_id, "title": "Paper.pdf"},
            ],
            "project_document_snapshots": [
                {
                    "id": document_id,
                    "title": "Paper.pdf",
                    "status": "uploaded",
                },
            ],
        },
        is_generated_context=True,
        context_event="project_document_added",
        context_human_message_id=uuid4(),
    )

    with pytest.raises(GeneratedContextInvariantError, match="metadata is malformed"):
        GeneratedContextRecord.from_message(message)


def test_generated_context_record_rejects_malformed_canonical_project_document_payload() -> (
    None
):
    event_metadata = _project_document_event_metadata(str(uuid4()))
    snapshot = event_metadata["snapshot"]
    assert isinstance(snapshot, dict)
    snapshot.pop("ocr_blocks_sha256")
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<project_document_added>doc</project_document_added>",
        metadata_json={"project_document_events": [event_metadata]},
        is_generated_context=True,
        context_event="project_document_added",
        context_human_message_id=uuid4(),
    )

    with pytest.raises(GeneratedContextInvariantError, match="metadata is malformed"):
        GeneratedContextRecord.from_message(message)
