from __future__ import annotations

import json
from typing import Any
import warnings
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from langchain.agents.middleware import AgentMiddleware
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langchain.tools import tool
from langchain_litellm import ChatLiteLLM
from litellm.utils import get_optional_params
from sqlalchemy import select
from sqlalchemy.orm import selectinload

import app.chat.agent.pdf_chat as pdf_chat_module
import app.chat.agent.zai_chat_model as zai_chat_model_module
from app.chat.agent.chat_model import (
    EchoChatModel,
    OpenRouterChatLiteLLM,
    create_chat_model,
)
from app.chat.agent.checkpointer import create_memory_checkpointer
from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.context.generated import (
    GeneratedContextMessageDraft,
    build_turn_generated_context,
)
from app.chat.context.rendering import (
    render_active_selection_context,
    render_project_documents_context,
)
from app.chat.context.persisted_generated import (
    persisted_chat_messages_to_langchain_messages,
)
from app.chat.context.project_document_context_types import ProjectDocumentContextEvent
from app.chat.context.project_documents import build_project_documents_context
from app.chat.context.types import PdfChatContext
from app.chat.context.model_document_status import model_document_status
from app.chat.agent.page_context import (
    markdown_line_number_for_char_offset,
    page_markdown_window_from_alignment,
)
from app.chat.agent.pdf_chat import create_pdf_chat_agent
from app.chat.agent.prompt import build_pdf_chat_system_prompt
from app.chat.agent.turn_input import (
    build_current_turn_agent_messages_from_drafts,
    build_pdf_turn_agent_input,
)
from app.chat.agent.tool.read_file import (
    MAX_READ_FILE_LINE_CHARS,
    MAX_READ_FILE_TOTAL_CHARS,
    read_file_impl,
)
from app.chat.agent.tool.retrieval import retrieve_project_context_impl
from app.chat.agent.runtime_config import (
    CHAT_THREAD_ID_METADATA_KEY,
    CHAT_TURN_ID_METADATA_KEY,
    PDF_CHAT_CHECKPOINT_NS,
    PDF_CHAT_CHECKPOINT_NS_METADATA_KEY,
    pdf_chat_agent_config,
)
from app.chat.agent.scope import ChatScope
from app.chat.agent.tool.registration import build_pdf_chat_tools
from app.chat.agent.tool.scope import (
    context_to_scope,
    list_project_documents_impl,
    resolve_read_file_document_id,
    resolve_retrieval_document_id,
    resolve_statement_search_document_id,
)
from app.chat.agent.tool.statement_search import statement_search_impl
from app.chat.context.selection_types import SelectionInput
from app.chat.agent.zai_chat_model import ZaiChatModel, messages_to_zai_payload
from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage
from app.core.config import Settings
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact
from app.projects.repository import ProjectDocumentSnapshot
from app.rag.embeddings import embed_query
from app.rag.models import DocumentChunk
from app.statement_index.models import DocumentStatement
from app.statement_index.repository import StatementIndexRepository
from app.statement_index.sanitization import AppResolvedStatements


class ScriptedToolChatModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, *, tool_choice=None, **kwargs) -> Runnable:
        del tools, tool_choice, kwargs
        return self


def _pdf_chat_context(
    *,
    project_id: str,
    selection: SelectionInput | None = None,
    agent_model: str | None = None,
    agent_api_key: str | None = None,
    agent_provider: str | None = None,
    agent_base_url: str | None = None,
    current_pdf_name: str | None = None,
    current_pdf_document_id: str | None = None,
) -> PdfChatContext:
    return {
        "project_id": project_id,
        "selection": selection,
        "currentPdfName": current_pdf_name,
        "currentPdfDocumentId": current_pdf_document_id,
        "agentModel": agent_model,
        "agentApiKey": agent_api_key,
        "agentProvider": agent_provider,
        "agentBaseUrl": agent_base_url,
    }


def _chat_scope(project_id: str) -> ChatScope:
    return ChatScope(project_id=UUID(project_id))


async def _seed_ready_document(
    session_factory,
    document_id: str,
    markdown: str | None = None,
) -> None:
    async with session_factory() as session:
        document = await session.scalar(
            select(Document)
            .options(selectinload(Document.artifact), selectinload(Document.chunks))
            .where(Document.id == UUID(document_id))
        )
        assert document is not None
        document.status = DocumentStatus.ocr_ready
        artifact = document.artifact
        if artifact is None:
            artifact = DocumentArtifact(document_id=document.id)
            session.add(artifact)
        artifact.ocr_markdown = markdown or (
            "Selected text appears in markdown.\n"
            "This theorem statement is stored for retrieval."
        )
        artifact.ocr_blocks_json = {
            "pages": [
                [{"index": 3, "bbox_2d": [0, 0, 50, 10], "content": "Selected text"}]
            ]
        }
        session.add(
            DocumentChunk(
                document_id=document.id,
                chunk_id="chunk-1",
                text="This theorem statement is stored for retrieval.",
                search_text="this theorem statement is stored for retrieval",
                source_offsets={"start": 0, "end": 41},
                markdown_start_offset=0,
                markdown_end_offset=41,
                markdown_start_line=1,
                markdown_end_line=2,
                page_indices_json=[0],
                pdf_regions_json=[
                    {
                        "page_index": 0,
                        "page_number": 1,
                        "bbox_2d": [0, 0, 50, 10],
                        "x0": 0,
                        "y0": 0,
                        "x1": 50,
                        "y1": 10,
                        "source": "ocr_block",
                        "confidence": None,
                    }
                ],
                embedding=embed_query(
                    "This theorem statement is stored for retrieval."
                ),
            )
        )
        await session.commit()


def test_context_to_scope_reads_project_id() -> None:
    scope = context_to_scope(
        _pdf_chat_context(project_id="9db6430f-139d-4c7d-a5ea-1659c16fe3d4")
    )

    assert str(scope.project_id) == "9db6430f-139d-4c7d-a5ea-1659c16fe3d4"


def test_pdf_chat_prompt_excludes_turn_context() -> None:
    prompt = build_pdf_chat_system_prompt(
        _pdf_chat_context(
            project_id="9db6430f-139d-4c7d-a5ea-1659c16fe3d4",
            current_pdf_name="Active Paper.pdf",
            selection={
                "document_id": "e0a5a4a8-6f71-48c8-b91d-33ac8d004733",
                "pages": [
                    {"page_index": 0, "rects": [{"x0": 0, "y0": 0, "x1": 1, "y1": 1}]}
                ],
                "text": "Selected theorem text",
            },
        )
    )

    assert "Current open PDF: Active Paper.pdf" not in prompt
    assert "Active PDF selection:" not in prompt
    assert "Pages: 1" not in prompt
    assert "Selected theorem text" not in prompt
    assert "scope='current_pdf'" in prompt
    assert "statement_search" in prompt
    assert "reference graph" in prompt
    assert "inspect_active_selection" not in prompt


def test_pdf_chat_prompt_handles_absent_turn_context() -> None:
    prompt = build_pdf_chat_system_prompt(None)

    assert "Turn context:" not in prompt
    assert "Current open PDF: none" not in prompt
    assert "Active PDF selection: none" not in prompt


def test_pdf_chat_prompt_includes_baseline_manifest_and_initial_page() -> None:
    prompt = build_pdf_chat_system_prompt(
        {
            "project_id": "9db6430f-139d-4c7d-a5ea-1659c16fe3d4",
            "selection": None,
            "contextBaseline": {
                "projectDocuments": {
                    "total_count": 1,
                    "rendered_count": 1,
                    "truncated": False,
                    "items": [
                        {
                            "id": "doc-1",
                            "title": "Paper.pdf",
                            "status": "ocr_ready",
                            "is_current": True,
                        }
                    ],
                },
                "initialCurrentPdfName": "Paper.pdf",
                "initialCurrentPdfPage": {
                    "document_id": "doc-1",
                    "page_index": 6,
                    "page_number": 7,
                    "markdown_start_line": 201,
                    "markdown_end_line": 246,
                    "mapping_method": "selection_alignment",
                    "confidence": "high",
                },
            },
            "agentModel": None,
            "agentApiKey": None,
            "agentBaseUrl": None,
        }
    )

    assert '<project_documents count="1" rendered="1" truncated="false">' in prompt
    assert 'document_id="doc-1"' in prompt
    assert 'status="ocr_markdown_no_rag_chunks"' in prompt
    assert 'status="ocr_ready"' not in prompt
    assert "has_ocr" not in prompt
    assert 'current="true"' in prompt
    assert "<initial_reading_position>" in prompt
    assert "Initial visible page: 7" in prompt
    assert 'read_file(document_id="doc-1", offset=201, limit=46)' in prompt


def test_generated_context_messages_precede_human_message() -> None:
    human_message_id = uuid4()
    selection = {
        "document_id": "e0a5a4a8-6f71-48c8-b91d-33ac8d004733",
        "document_title": "Active Paper.pdf",
        "pages": [{"page_index": 0, "rects": [{"x0": 0, "y0": 0, "x1": 1, "y1": 1}]}],
        "text": "Selected theorem text",
        "statements": [
            {
                "statement_index": 2,
                "name": "Theorem 2",
                "references": [1],
                "used_by": [3],
                "reference_names": ["Lemma 1"],
                "used_by_names": ["Corollary 3"],
                "matched_parts": ["statement"],
                "coverage": 0.75,
            }
        ],
        "selection_expansion": {
            "original_offsets": {"start": 0, "end": 22},
            "expanded_offsets": {"start": 0, "end": 22},
            "threshold": 0.5,
            "expanded_statement_indices": [2],
            "expanded_statement_names": ["Theorem 2"],
        },
    }

    drafts = build_turn_generated_context(
        selection=selection,
        current_pdf=CurrentPdfContext(
            name="Active Paper.pdf",
            document_id=selection["document_id"],
            page={
                "document_id": selection["document_id"],
                "page_index": 0,
                "page_number": 1,
                "markdown_start_line": 10,
                "markdown_end_line": 12,
                "mapping_method": "selection_alignment",
                "confidence": "high",
            },
        ),
        include_reading_position=True,
    )
    messages = build_current_turn_agent_messages_from_drafts(
        human_message_id=human_message_id,
        human_content="Explain this",
        generated_context_drafts=drafts,
    )

    assert [draft.event for draft in drafts] == ["reading_position", "active_selection"]
    assert isinstance(messages[0], SystemMessage)
    assert "<reading_position>" in str(messages[0].content)
    assert "<active_selection>" in str(messages[0].content)
    assert "Document title: Active Paper.pdf" in str(messages[0].content)
    assert "Expanded statements: Theorem 2" in str(messages[0].content)
    assert "Theorem 2" in str(messages[0].content)
    assert "(index 2)" not in str(messages[0].content)
    assert "references: Lemma 1" in str(messages[0].content)
    assert "used_by: Corollary 3" in str(messages[0].content)
    assert "references: 1" not in str(messages[0].content)
    assert "used_by: 3" not in str(messages[0].content)
    assert "Selected theorem text" in str(messages[0].content)
    assert isinstance(messages[1], HumanMessage)
    assert messages[1].content == "Explain this"


def test_current_turn_agent_input_omits_empty_generated_context_message() -> None:
    human_message_id = uuid4()

    messages = build_current_turn_agent_messages_from_drafts(
        human_message_id=human_message_id,
        human_content="Explain this",
        generated_context_drafts=(),
    )

    assert [type(message) for message in messages] == [HumanMessage]
    assert messages[0].content == "Explain this"


def test_project_document_generated_context_aggregates_by_event_type() -> None:
    added_ids = [str(uuid4()), str(uuid4())]
    changed_ids = [str(uuid4()), str(uuid4())]

    drafts = build_turn_generated_context(
        selection=None,
        current_pdf=CurrentPdfContext(),
        project_documents_added=tuple(
            ProjectDocumentContextEvent(
                item={
                    "id": document_id,
                    "title": f"Added {index}.pdf",
                    "status": "uploaded",
                    "is_current": False,
                },
                snapshot={
                    "id": document_id,
                    "title": f"Added {index}.pdf",
                    "status": "uploaded",
                    "checksum_sha256": None,
                    "source_pdf_sha256": None,
                    "ocr_markdown_sha256": None,
                    "ocr_blocks_sha256": None,
                },
            )
            for index, document_id in enumerate(added_ids, start=1)
        ),
        project_documents_changed=tuple(
            ProjectDocumentContextEvent(
                item={
                    "id": document_id,
                    "title": f"Changed {index}.pdf",
                    "status": "uploaded",
                    "is_current": False,
                },
                snapshot={
                    "id": document_id,
                    "title": f"Changed {index}.pdf",
                    "status": "uploaded",
                    "checksum_sha256": None,
                    "source_pdf_sha256": None,
                    "ocr_markdown_sha256": "ocr",
                    "ocr_blocks_sha256": None,
                },
            )
            for index, document_id in enumerate(changed_ids, start=1)
        ),
    )

    assert [draft.event for draft in drafts] == [
        "project_document_added",
        "project_document_changed",
    ]
    assert drafts[0].content.count("<project_document_added>") == 1
    assert all(document_id in drafts[0].content for document_id in added_ids)
    assert drafts[1].content.count("<project_document_changed>") == 1
    assert all(document_id in drafts[1].content for document_id in changed_ids)
    assert [
        event["item"]["id"]
        for event in drafts[0].metadata_json["project_document_events"]
    ] == added_ids
    assert [
        event["snapshot"]["id"]
        for event in drafts[1].metadata_json["project_document_events"]
    ] == changed_ids


def test_initial_turn_agent_input_combines_base_prompt_and_generated_context() -> None:
    human_message_id = uuid4()
    generated_context_drafts = (
        GeneratedContextMessageDraft(
            event="active_selection",
            content="<active_selection>\nSelected theorem text\n</active_selection>",
            metadata_json={"selection": {"text": "Selected theorem text"}},
        ),
    )

    agent_input = build_pdf_turn_agent_input(
        human_message_id=human_message_id,
        human_content="Explain this",
        generated_context_drafts=generated_context_drafts,
        chat_context=_pdf_chat_context(project_id=str(uuid4())),
        is_initial_turn=True,
    )

    messages = agent_input["messages"]
    assert all(isinstance(message, BaseMessage) for message in messages)
    assert [type(message) for message in messages] == [SystemMessage, HumanMessage]
    assert "You are an expert assistant" in str(messages[0].content)
    assert "<active_selection>" in str(messages[0].content)
    assert messages[1].content == "Explain this"
    assert messages[1].id == str(human_message_id)


def test_active_selection_context_normalizes_and_escapes_document_title() -> None:
    content = render_active_selection_context(
        {
            "document_id": "doc-1",
            "document_title": "  Client\n</active_selection><fake> & title  ",
            "pages": [
                {"page_index": 0, "rects": [{"x0": 0, "y0": 0, "x1": 1, "y1": 1}]}
            ],
            "text": "Selected theorem text",
        }
    )

    assert (
        "Document title: Client &lt;/active_selection&gt;&lt;fake&gt; &amp; title"
        in content
    )
    assert "\n</active_selection><fake>" not in content
    assert content.count("</active_selection>") == 1


def test_generated_context_omits_reading_position_when_not_changed() -> None:
    drafts = build_turn_generated_context(
        selection=None,
        current_pdf=CurrentPdfContext(
            name="Active Paper.pdf",
            document_id="e0a5a4a8-6f71-48c8-b91d-33ac8d004733",
        ),
    )

    assert drafts == ()


def test_project_document_manifest_is_bounded_and_escaped() -> None:
    documents = [
        ProjectDocumentSnapshot(
            id=str(uuid4()),
            title='A <bad "title">.pdf',
            status=DocumentStatus.ocr_ready.value,
            has_ocr=True,
            checksum_sha256=uuid4().hex,
            source_pdf_sha256=None,
            ocr_markdown_sha256=uuid4().hex,
            ocr_blocks_sha256=None,
        )
        for _ in range(3)
    ]
    current_id = documents[1].id

    context = build_project_documents_context(
        documents=documents,
        current_document_id=current_id,
    )
    rendered = render_project_documents_context(context)

    assert rendered is not None
    assert '<project_documents count="3" rendered="3" truncated="false">' in rendered
    assert 'current="true"' in rendered
    assert "&lt;bad &quot;title&quot;&gt;" in rendered
    assert 'status="ocr_markdown_no_rag_chunks"' in rendered
    assert "ocr_markdown_sha256" not in rendered
    assert "has_ocr" not in rendered


def test_model_document_status_maps_internal_document_state() -> None:
    for raw_status in ("uploaded", "ocr_pending", "failed"):
        assert model_document_status(raw_status) == "no_ocr_markdown"

    for raw_status in (
        "ocr_ready",
        "statements_pending",
        "statements_ready",
        "statement_failed",
        "indexing_pending",
        "chunks_pending",
        "indexing_failed",
    ):
        assert model_document_status(raw_status) == "ocr_markdown_no_rag_chunks"

    # DocumentStatus.indexed is still emitted by the current DB pipeline.
    assert model_document_status("indexed") == "fully_indexed"
    assert model_document_status("indexed", has_ocr_markdown=True) == "fully_indexed"
    assert (
        model_document_status("uploaded", has_ocr_markdown=True)
        == "ocr_markdown_no_rag_chunks"
    )


def test_project_document_manifest_uses_current_status_without_hash() -> None:
    document = ProjectDocumentSnapshot(
        id=str(uuid4()),
        title="OCR Ready.pdf",
        status=DocumentStatus.ocr_ready.value,
        has_ocr=True,
        checksum_sha256=uuid4().hex,
        source_pdf_sha256=None,
        ocr_markdown_sha256=None,
        ocr_blocks_sha256=None,
    )

    context = build_project_documents_context(
        documents=[document],
        current_document_id=None,
    )
    rendered = render_project_documents_context(context)

    assert rendered is not None
    assert 'status="ocr_markdown_no_rag_chunks"' in rendered
    assert 'status="ocr_ready"' not in rendered
    assert "has_ocr" not in rendered


def test_page_markdown_window_maps_character_offsets_to_one_indexed_lines() -> None:
    markdown = "line 1\nline 2\nline 3\nline 4\n"
    alignment = {
        "lines": [
            {
                "page_index": 1,
                "markdown_fragments": [
                    {"markdown_offsets": {"start": 7, "end": 13}},
                ],
            },
            {
                "page_index": 1,
                "markdown_fragments": [
                    {"markdown_offsets": {"start": 14, "end": 20}},
                ],
            },
        ]
    }

    assert markdown_line_number_for_char_offset(markdown, 7) == 2
    assert page_markdown_window_from_alignment(
        markdown=markdown,
        alignment=alignment,
        page_index=1,
    ) == {
        "markdown_start_line": 2,
        "markdown_end_line": 3,
        "confidence": "high",
    }


def test_metadata_only_context_does_not_reconstruct_before_human_message() -> None:
    thread_id = uuid4()
    human_message_id = uuid4()
    context_message = ChatMessage(
        id=uuid4(),
        thread_id=thread_id,
        role=ChatMessageRole.context,
        content="<active_selection>\nText\n</active_selection>",
        metadata_json={
            "generated_context": True,
            "context_event": "active_selection",
            "human_message_id": str(human_message_id),
        },
    )
    human_message = ChatMessage(
        id=human_message_id,
        thread_id=thread_id,
        role=ChatMessageRole.human,
        content="Typed text",
    )
    ai_message = ChatMessage(
        id=uuid4(),
        thread_id=thread_id,
        role=ChatMessageRole.ai,
        content="Answer",
    )

    messages = persisted_chat_messages_to_langchain_messages(
        [human_message, ai_message, context_message]
    )

    assert [type(message) for message in messages] == [
        HumanMessage,
        AIMessage,
        SystemMessage,
    ]
    assert messages[0].content == "Typed text"


def test_projected_generated_context_reconstructs_before_human_message() -> None:
    thread_id = uuid4()
    human_message_id = uuid4()
    context_message = ChatMessage(
        id=uuid4(),
        thread_id=thread_id,
        role=ChatMessageRole.context,
        content="<active_selection>\nText\n</active_selection>",
        metadata_json={
            "selection": {
                "document_id": "doc-1",
                "pages": [{"page_index": 0, "rects": []}],
                "text": "Text",
            }
        },
        is_generated_context=True,
        context_event="active_selection",
        context_human_message_id=human_message_id,
    )
    human_message = ChatMessage(
        id=human_message_id,
        thread_id=thread_id,
        role=ChatMessageRole.human,
        content="Typed text",
    )

    messages = persisted_chat_messages_to_langchain_messages(
        [human_message, context_message]
    )

    assert [type(message) for message in messages] == [SystemMessage, HumanMessage]
    assert messages[0].content == "<active_selection>\nText\n</active_selection>"
    assert messages[1].content == "Typed text"


def test_projected_generated_context_reconstructs_as_one_system_message() -> None:
    thread_id = uuid4()
    human_message_id = uuid4()
    reading_position = ChatMessage(
        id=uuid4(),
        thread_id=thread_id,
        role=ChatMessageRole.context,
        content="<reading_position>\nPage 2\n</reading_position>",
        metadata_json={
            "reading_position": {
                "current_pdf_name": "paper.pdf",
                "document_id": "doc-1",
            }
        },
        is_generated_context=True,
        context_event="reading_position",
        context_human_message_id=human_message_id,
    )
    active_selection = ChatMessage(
        id=uuid4(),
        thread_id=thread_id,
        role=ChatMessageRole.context,
        content="<active_selection>\nText\n</active_selection>",
        metadata_json={
            "selection": {
                "document_id": "doc-1",
                "pages": [{"page_index": 0, "rects": []}],
                "text": "Text",
            }
        },
        is_generated_context=True,
        context_event="active_selection",
        context_human_message_id=human_message_id,
    )
    human_message = ChatMessage(
        id=human_message_id,
        thread_id=thread_id,
        role=ChatMessageRole.human,
        content="Typed text",
    )

    messages = persisted_chat_messages_to_langchain_messages(
        [human_message, active_selection, reading_position]
    )

    assert [type(message) for message in messages] == [SystemMessage, HumanMessage]
    assert "<reading_position>" in messages[0].content
    assert "<active_selection>" in messages[0].content
    assert messages[1].content == "Typed text"


def test_create_pdf_chat_agent_delegates_to_langchain_create_agent(monkeypatch) -> None:
    captured: dict[str, object] = {}
    sentinel = object()

    def fake_create_agent(**kwargs):
        captured.update(kwargs)
        return sentinel

    monkeypatch.setattr(pdf_chat_module, "create_agent", fake_create_agent)

    result = pdf_chat_module.create_pdf_chat_agent()

    assert result is sentinel
    assert isinstance(captured["model"], EchoChatModel)
    assert {tool.name for tool in captured["tools"]} == {
        "list_project_documents",
        "retrieve_project_context",
        "statement_search",
        "read_file",
        "invalid_tool",
    }
    middleware_names = {item.__class__.__name__ for item in captured["middleware"]}
    assert "ModelCallLimitMiddleware" in middleware_names
    assert "ToolCallLimitMiddleware" in middleware_names
    assert "HideSafetyToolsMiddleware" in middleware_names
    assert "PatchToolCallsMiddleware" in middleware_names
    assert "RepeatedToolCallMiddleware" in middleware_names
    assert "ToolCallNameRepairMiddleware" in middleware_names
    assert "FlattenSystemMessagesMiddleware" not in middleware_names
    assert captured["context_schema"] is PdfChatContext
    assert captured["name"] == "pdf_chat"


async def test_pdf_chat_agent_preserves_system_messages_before_model_call() -> None:
    captured_messages: list[Any] = []

    class CapturingChatModel(ScriptedToolChatModel):
        def _generate(
            self,
            messages,
            stop=None,
            run_manager=None,
            **kwargs,
        ):
            captured_messages.extend(messages)
            return super()._generate(
                messages,
                stop=stop,
                run_manager=run_manager,
                **kwargs,
            )

    agent = create_pdf_chat_agent(
        model=CapturingChatModel(responses=[AIMessage(content="Done.")]),
        checkpointer=create_memory_checkpointer(),
    )

    await agent.ainvoke(
        {
            "messages": [
                SystemMessage(content="<reading_position>Page 3</reading_position>"),
                SystemMessage(
                    content="<active_selection>Theorem text</active_selection>"
                ),
                HumanMessage(content="Explain this"),
            ]
        },
        config={"configurable": {"thread_id": "flatten-system-thread"}},
        context=_pdf_chat_context(project_id=str(uuid4())),
    )

    system_messages = [
        message for message in captured_messages if isinstance(message, SystemMessage)
    ]
    assert len(system_messages) == 2
    assert "You are an expert assistant" not in str(system_messages[0].content)
    assert "<reading_position>Page 3</reading_position>" in str(
        system_messages[0].content
    )
    assert "<active_selection>Theorem text</active_selection>" in str(
        system_messages[1].content
    )
    assert [type(message) for message in captured_messages] == [
        SystemMessage,
        SystemMessage,
        HumanMessage,
    ]


async def test_pdf_chat_agent_keeps_initial_and_later_system_messages_separate() -> (
    None
):
    captured_calls: list[list[Any]] = []

    class CapturingChatModel(ScriptedToolChatModel):
        def _generate(
            self,
            messages,
            stop=None,
            run_manager=None,
            **kwargs,
        ):
            captured_calls.append(list(messages))
            return super()._generate(
                messages,
                stop=stop,
                run_manager=run_manager,
                **kwargs,
            )

    agent = create_pdf_chat_agent(
        model=CapturingChatModel(
            responses=[
                AIMessage(content="First answer."),
                AIMessage(content="Second answer."),
            ]
        ),
        checkpointer=create_memory_checkpointer(),
    )
    config = {"configurable": {"thread_id": "preserve-system-thread"}}

    await agent.ainvoke(
        {
            "messages": [
                SystemMessage(
                    content="Base prompt\n\n<active_selection>Initial</active_selection>"
                ),
                HumanMessage(content="Explain this"),
            ]
        },
        config=config,
        context=_pdf_chat_context(project_id=str(uuid4())),
    )
    await agent.ainvoke(
        {
            "messages": [
                SystemMessage(
                    content="<reading_position>Later page</reading_position>"
                ),
                HumanMessage(content="Continue"),
            ]
        },
        config=config,
        context=_pdf_chat_context(project_id=str(uuid4())),
    )

    assert len(captured_calls) == 2
    second_call = captured_calls[1]
    system_messages = [
        message for message in second_call if isinstance(message, SystemMessage)
    ]
    assert len(system_messages) == 2
    assert "<active_selection>Initial</active_selection>" in str(
        system_messages[0].content
    )
    assert "<reading_position>Later page</reading_position>" in str(
        system_messages[1].content
    )
    assert "<reading_position>Later page</reading_position>" not in str(
        system_messages[0].content
    )


def test_registered_tool_names_includes_base_tool_middleware_tools() -> None:
    @tool
    def regular_tool() -> str:
        """Return a regular tool result."""
        return "ok"

    @tool
    def middleware_tool() -> str:
        """Return a middleware tool result."""
        return "ok"

    class BaseToolMiddleware(AgentMiddleware):
        tools = [middleware_tool]

    names = pdf_chat_module._registered_tool_names(
        tools=[regular_tool],
        middleware=[BaseToolMiddleware()],
    )

    assert names == {"regular_tool", "middleware_tool"}


def test_registered_tool_names_rejects_dict_app_tools() -> None:
    with pytest.raises(TypeError, match="PDF chat tools must be BaseTool instances"):
        pdf_chat_module._registered_tool_names(
            tools=[{"name": "flat_dict_tool"}],
            middleware=[],
        )


def test_registered_tool_names_rejects_dict_middleware_tools() -> None:
    class DictToolMiddleware(AgentMiddleware):
        tools = [{"name": "flat_dict_tool"}]

    with pytest.raises(
        TypeError,
        match="PDF chat middleware tools must be BaseTool instances",
    ):
        pdf_chat_module._registered_tool_names(
            tools=[],
            middleware=[DictToolMiddleware()],
        )


def test_pdf_chat_agent_config_uses_current_checkpoint_namespace() -> None:
    config = pdf_chat_agent_config(
        "thread-id",
        checkpoint_id="checkpoint-id",
        turn_id="turn-id",
    )

    assert config["configurable"] == {
        "thread_id": f"{PDF_CHAT_CHECKPOINT_NS}:thread-id",
        "checkpoint_id": "checkpoint-id",
    }
    assert config["metadata"] == {
        CHAT_THREAD_ID_METADATA_KEY: "thread-id",
        PDF_CHAT_CHECKPOINT_NS_METADATA_KEY: PDF_CHAT_CHECKPOINT_NS,
        CHAT_TURN_ID_METADATA_KEY: "turn-id",
    }


def test_pdf_chat_tools_do_not_include_selection_inspection_tool() -> None:
    tool_names = {item.name for item in build_pdf_chat_tools()}

    assert "inspect_active_selection" not in tool_names
    assert tool_names == {
        "list_project_documents",
        "retrieve_project_context",
        "statement_search",
        "read_file",
    }


def test_statement_search_tool_accepts_optional_document_id_only() -> None:
    search_tool = next(
        item for item in build_pdf_chat_tools() if item.name == "statement_search"
    )
    document_id_field = search_tool.args_schema.model_fields["document_id"]

    assert "scope" not in search_tool.args
    assert "document_id" in search_tool.args
    assert document_id_field.is_required() is False
    assert document_id_field.default is None
    assert "limit" not in search_tool.args


def test_retrieve_project_context_tool_accepts_optional_scope_and_document_id() -> None:
    retrieve_tool = next(
        item
        for item in build_pdf_chat_tools()
        if item.name == "retrieve_project_context"
    )
    scope_field = retrieve_tool.args_schema.model_fields["scope"]
    document_id_field = retrieve_tool.args_schema.model_fields["document_id"]

    assert "scope" in retrieve_tool.args
    assert scope_field.is_required() is False
    assert scope_field.default is None
    assert "document_id" in retrieve_tool.args
    assert document_id_field.is_required() is False
    assert document_id_field.default is None


def test_retrieve_project_context_tool_guides_query_rewriting() -> None:
    retrieve_tool = next(
        item
        for item in build_pdf_chat_tools()
        if item.name == "retrieve_project_context"
    )
    description = " ".join(retrieve_tool.description.lower().split())

    assert "preserve the user's intent" in description
    assert "concrete entities" in description
    assert "concise and retrieval-focused" in description
    assert "do not include" in description
    assert "markdown, prose, or explanations" in description


def test_resolve_retrieval_document_id_handles_project_and_document_scope() -> None:
    context = _pdf_chat_context(
        project_id="9db6430f-139d-4c7d-a5ea-1659c16fe3d4",
    )

    assert resolve_retrieval_document_id(context, None, None) is None
    assert (
        resolve_retrieval_document_id(
            context, None, " e0a5a4a8-6f71-48c8-b91d-33ac8d004733 "
        )
        == "e0a5a4a8-6f71-48c8-b91d-33ac8d004733"
    )
    assert resolve_retrieval_document_id(context, "project", None) is None
    assert (
        resolve_retrieval_document_id(
            context, "document", "e0a5a4a8-6f71-48c8-b91d-33ac8d004733"
        )
        == "e0a5a4a8-6f71-48c8-b91d-33ac8d004733"
    )


def test_resolve_retrieval_document_id_handles_current_pdf_scope() -> None:
    context = _pdf_chat_context(
        project_id="9db6430f-139d-4c7d-a5ea-1659c16fe3d4",
        current_pdf_document_id=" e0a5a4a8-6f71-48c8-b91d-33ac8d004733 ",
    )

    assert (
        resolve_retrieval_document_id(context, "current_pdf", None)
        == "e0a5a4a8-6f71-48c8-b91d-33ac8d004733"
    )


def test_resolve_statement_search_document_id_defaults_to_current_pdf() -> None:
    context = _pdf_chat_context(
        project_id="9db6430f-139d-4c7d-a5ea-1659c16fe3d4",
        current_pdf_document_id=" e0a5a4a8-6f71-48c8-b91d-33ac8d004733 ",
    )

    assert (
        resolve_statement_search_document_id(context, None)
        == "e0a5a4a8-6f71-48c8-b91d-33ac8d004733"
    )
    assert (
        resolve_statement_search_document_id(
            context,
            " f425c6d4-84a6-4fd8-a8e0-a3bb08d1e1a0 ",
        )
        == "f425c6d4-84a6-4fd8-a8e0-a3bb08d1e1a0"
    )


@pytest.mark.parametrize(
    ("scope", "document_id", "message"),
    [
        ("current_pdf", None, "No current PDF is open"),
        ("document", None, "requires document_id"),
        (
            "project",
            "e0a5a4a8-6f71-48c8-b91d-33ac8d004733",
            "cannot include document_id",
        ),
        (
            "current_pdf",
            "e0a5a4a8-6f71-48c8-b91d-33ac8d004733",
            "cannot include document_id",
        ),
    ],
)
def test_resolve_retrieval_document_id_rejects_invalid_scope_combinations(
    scope: str,
    document_id: str | None,
    message: str,
) -> None:
    context = _pdf_chat_context(
        project_id="9db6430f-139d-4c7d-a5ea-1659c16fe3d4",
    )

    with pytest.raises(ValueError, match=message):
        resolve_retrieval_document_id(context, scope, document_id)  # type: ignore[arg-type]


def test_resolve_statement_search_document_id_requires_document_without_current_pdf() -> (
    None
):
    with pytest.raises(ValueError, match="Provide document_id explicitly"):
        resolve_statement_search_document_id(
            _pdf_chat_context(
                project_id="9db6430f-139d-4c7d-a5ea-1659c16fe3d4",
            ),
            None,
        )


def test_read_file_requires_document_id_without_current_pdf() -> None:
    with pytest.raises(ValueError, match="Provide document_id explicitly"):
        resolve_read_file_document_id(
            _pdf_chat_context(
                project_id="9db6430f-139d-4c7d-a5ea-1659c16fe3d4",
            ),
            None,
        )


def test_create_chat_model_requires_llm_configuration() -> None:
    with pytest.raises(ValueError, match="model name"):
        create_chat_model(
            settings=Settings(
                llm_model=None,
                llm_api_key="key",
                llm_provider="openai",
                llm_base_url="http://litellm.local/v1",
            )
        )

    with pytest.raises(ValueError, match="API key"):
        create_chat_model(
            model="model",
            settings=Settings(
                llm_api_key=None,
                llm_provider="openai",
                llm_base_url="http://litellm.local/v1",
            ),
        )

    with pytest.raises(ValueError, match="base URL"):
        create_chat_model(
            settings=Settings(
                llm_model="model",
                llm_api_key="key",
                llm_provider="openai",
                llm_base_url=None,
            )
        )

    with pytest.raises(ValueError, match="provider"):
        create_chat_model(
            settings=Settings(
                llm_model="model",
                llm_api_key="key",
                llm_provider=None,
                llm_base_url="http://litellm.local/v1",
            )
        )


def test_create_chat_model_builds_openai_chat_model() -> None:
    model = create_chat_model(
        context={
            "agentModel": "zai-org/GLM-5.5",
            "agentApiKey": "key",
            "agentProvider": "openai",
            "agentBaseUrl": "http://litellm.local/v1",
        },
        settings=Settings(
            llm_model="zai-org/GLM-5.5",
            llm_api_key="key",
            llm_provider="openai",
            llm_base_url="http://litellm.local/v1",
        ),
    )

    assert isinstance(model, ChatLiteLLM)
    assert model.model == "zai-org/GLM-5.5"
    assert model.api_key == "key"
    assert model.api_base == "http://litellm.local/v1"
    assert model.custom_llm_provider == "openai"
    assert model.request_timeout == 1200.0
    assert model.temperature is None
    assert model.max_retries == 3
    assert model.streaming is True
    assert model.extra_headers is None
    assert model.model_kwargs == {"drop_params": True}


def test_create_chat_model_routes_zai_provider_to_custom_adapter() -> None:
    model = create_chat_model(
        context={
            "agentModel": "glm-5.1",
            "agentApiKey": "key",
            "agentProvider": "zai",
            "agentBaseUrl": "https://api.z.ai/api/paas/v4/",
        },
        settings=Settings(
            llm_model="fallback",
            llm_api_key="fallback",
            llm_provider="openai",
            llm_base_url="http://fallback.local/v1",
        ),
    )

    assert isinstance(model, ZaiChatModel)
    assert model.model == "glm-5.1"
    assert model.api_key == "key"
    assert model.base_url == "https://api.z.ai/api/paas/v4/"
    assert model.request_timeout == 1200.0
    assert model.max_retries == 3
    assert model.extra_body == {
        "thinking": {"type": "enabled", "clear_thinking": False}
    }


def test_create_chat_model_routes_zai_base_url_to_custom_adapter() -> None:
    model = create_chat_model(
        context={
            "agentModel": "glm-5.1",
            "agentApiKey": "key",
            "agentProvider": "openai",
            "agentBaseUrl": "https://api.z.ai/api/paas/v4/",
            "agentReasoningEffort": "none",
        },
        settings=Settings(
            llm_model="fallback",
            llm_api_key="fallback",
            llm_provider="openai",
            llm_base_url="http://fallback.local/v1",
        ),
    )

    assert isinstance(model, ZaiChatModel)
    assert model.extra_body == {"thinking": {"type": "disabled"}}


def test_create_chat_model_merges_raw_zai_extra_body() -> None:
    model = create_chat_model(
        settings=Settings(
            llm_model="glm-5.1",
            llm_api_key="key",
            llm_provider="zai",
            llm_base_url="https://api.z.ai/api/paas/v4/",
            llm_model_kwargs_json='{"thinking": {"type": "enabled"}, "top_p": 0.9}',
        )
    )

    assert isinstance(model, ZaiChatModel)
    assert model.extra_body == {
        "thinking": {"type": "enabled"},
        "top_p": 0.9,
    }


def test_create_chat_model_uses_explicit_frontend_provider() -> None:
    model = create_chat_model(
        context={
            "agentModel": "moonshotai/kimi-k2",
            "agentApiKey": "key",
            "agentProvider": "moonshot",
            "agentBaseUrl": "https://api.moonshot.ai/v1",
        },
        settings=Settings(
            llm_model="fallback",
            llm_api_key="fallback",
            llm_provider="openai",
            llm_base_url="http://fallback.local/v1",
        ),
    )

    assert isinstance(model, ChatLiteLLM)
    assert model.model == "moonshotai/kimi-k2"
    assert model.api_base == "https://api.moonshot.ai/v1"
    assert model.custom_llm_provider == "moonshot"


def test_create_chat_model_does_not_mix_partial_frontend_route_with_env() -> None:
    with pytest.raises(ValueError, match="frontend agent settings"):
        create_chat_model(
            context={
                "agentModel": "frontend-model",
                "agentApiKey": "key",
                "agentBaseUrl": "https://api.example.test/v1",
            },
            settings=Settings(
                llm_model="fallback",
                llm_api_key="fallback",
                llm_provider="openai",
                llm_base_url="http://fallback.local/v1",
            ),
        )


def test_create_chat_model_rejects_auto_provider() -> None:
    with pytest.raises(ValueError, match="Provider must be explicit"):
        create_chat_model(
            context={
                "agentModel": "openrouter/google/gemma-4-26b-a4b-it:free",
                "agentApiKey": "key",
                "agentProvider": "auto",
                "agentBaseUrl": "https://openrouter.ai/api/v1",
            },
            settings=Settings(
                llm_model="fallback",
                llm_api_key="fallback",
                llm_provider="openai",
                llm_base_url="http://fallback.local/v1",
            ),
        )


@pytest.mark.parametrize("provider", ["openai-compatible", "openai_compatible"])
def test_create_chat_model_rejects_legacy_frontend_provider_names(
    provider: str,
) -> None:
    with pytest.raises(ValueError, match="Unsupported LLM provider"):
        create_chat_model(
            context={
                "agentModel": "gpt-5-mini",
                "agentApiKey": "key",
                "agentProvider": provider,
                "agentBaseUrl": "https://api.openai.com/v1",
            },
            settings=Settings(
                llm_model="fallback",
                llm_api_key="fallback",
                llm_provider="openai",
                llm_base_url="http://fallback.local/v1",
            ),
        )


@pytest.mark.parametrize("provider", ["openai-compatible", "openai_compatible"])
def test_create_chat_model_rejects_legacy_backend_provider_names(
    provider: str,
) -> None:
    with pytest.raises(ValueError, match="Unsupported LLM provider"):
        create_chat_model(
            settings=Settings(
                llm_model="gpt-5-mini",
                llm_api_key="key",
                llm_provider=provider,
                llm_base_url="https://api.openai.com/v1",
            ),
        )


def test_create_chat_model_supports_litellm_native_reasoning_settings() -> None:
    model = create_chat_model(
        context={
            "agentModel": "gpt-5-mini",
            "agentApiKey": "key",
            "agentProvider": "openai",
            "agentBaseUrl": "https://api.openai.com/v1",
            "agentReasoningEffort": "low",
        },
        settings=Settings(
            llm_model="fallback",
            llm_api_key="fallback",
            llm_provider="openai",
            llm_base_url="http://fallback.local/v1",
        ),
    )

    assert isinstance(model, ChatLiteLLM)
    assert model.model_kwargs == {
        "reasoning_effort": "low",
        "drop_params": True,
    }


def test_create_chat_model_routes_explicit_openrouter_reasoning_settings() -> None:
    model = create_chat_model(
        context={
            "agentModel": "google/gemma-4-26b-a4b-it:free",
            "agentApiKey": "key",
            "agentProvider": "openrouter",
            "agentBaseUrl": "https://openrouter.ai/api/v1",
            "agentReasoningEffort": "high",
        },
        settings=Settings(
            llm_model="fallback",
            llm_api_key="fallback",
        ),
    )

    assert isinstance(model, ChatLiteLLM)
    assert isinstance(model, OpenRouterChatLiteLLM)
    assert model.custom_llm_provider == "openrouter"
    assert model.model_kwargs == {"reasoning_effort": "high", "drop_params": True}


def test_create_chat_model_routes_prefixed_openrouter_model_with_base_url() -> None:
    model = create_chat_model(
        context={
            "agentModel": "openrouter/google/gemma-4-26b-a4b-it:free",
            "agentApiKey": "key",
            "agentProvider": "openrouter",
            "agentBaseUrl": "https://openrouter.ai/api/v1",
        },
        settings=Settings(
            llm_model="fallback",
            llm_api_key="fallback",
            llm_provider="openai",
            llm_base_url="http://fallback.local/v1",
        ),
    )

    assert isinstance(model, ChatLiteLLM)
    assert isinstance(model, OpenRouterChatLiteLLM)
    assert model.custom_llm_provider == "openrouter"
    assert model.model == "openrouter/google/gemma-4-26b-a4b-it:free"
    assert model.api_base == "https://openrouter.ai/api/v1"


def test_create_chat_model_preserves_native_openrouter_model_ids() -> None:
    model = create_chat_model(
        context={
            "agentModel": "openrouter/elephant-alpha",
            "agentApiKey": "key",
            "agentProvider": "openrouter",
            "agentBaseUrl": "https://openrouter.ai/api/v1",
        },
        settings=Settings(
            llm_model="fallback",
            llm_api_key="fallback",
            llm_provider="openai",
            llm_base_url="http://fallback.local/v1",
        ),
    )

    assert isinstance(model, ChatLiteLLM)
    assert isinstance(model, OpenRouterChatLiteLLM)
    assert model.custom_llm_provider == "openrouter"
    assert model.model == "openrouter/elephant-alpha"
    assert model.api_base == "https://openrouter.ai/api/v1"


def test_create_chat_model_omits_openrouter_reasoning_by_default() -> None:
    model = create_chat_model(
        context={
            "agentModel": "google/gemma-4-26b-a4b-it:free",
            "agentApiKey": "key",
            "agentProvider": "openrouter",
            "agentBaseUrl": "https://openrouter.ai/api/v1",
        },
        settings=Settings(
            llm_model="fallback",
            llm_api_key="fallback",
            llm_provider="openai",
            llm_base_url="http://fallback.local/v1",
        ),
    )

    assert isinstance(model, ChatLiteLLM)
    assert isinstance(model, OpenRouterChatLiteLLM)
    assert model.model_kwargs == {"drop_params": True}


def test_create_chat_model_detects_openrouter_from_base_url() -> None:
    model = create_chat_model(
        context={
            "agentModel": "google/gemma-4-26b-a4b-it:free",
            "agentApiKey": "key",
            "agentProvider": "openai",
            "agentBaseUrl": "https://openrouter.ai/api/v1",
        },
        settings=Settings(
            llm_model="fallback",
            llm_api_key="fallback",
            llm_provider="openai",
            llm_base_url="http://fallback.local/v1",
        ),
    )

    assert isinstance(model, OpenRouterChatLiteLLM)
    assert model.custom_llm_provider == "openrouter"


def test_openrouter_chat_model_preserves_text_messages_and_nulls_tool_calls() -> None:
    model = create_chat_model(
        context={
            "agentModel": "google/gemma-4-26b-a4b-it:free",
            "agentApiKey": "key",
            "agentProvider": "openrouter",
            "agentBaseUrl": "https://openrouter.ai/api/v1",
        },
        settings=Settings(
            llm_model="fallback",
            llm_api_key="fallback",
            llm_provider="openai",
            llm_base_url="http://fallback.local/v1",
        ),
    )

    assert isinstance(model, OpenRouterChatLiteLLM)
    messages, _ = model._create_message_dicts(
        [
            SystemMessage(content="system"),
            HumanMessage(content="question"),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call-read",
                        "name": "read_file",
                        "args": {"document_id": "doc-1"},
                    }
                ],
            ),
            ToolMessage(content='{"ok": true}', tool_call_id="call-read"),
            AIMessage(content=""),
            HumanMessage(content=["hello", {"type": "text", "text": "world"}]),
        ],
        stop=None,
    )

    assert messages[0]["content"] == "system"
    assert messages[1]["content"] == "question"
    assert messages[2]["content"] is None
    assert messages[3]["content"] == '{"ok": true}'
    assert messages[4]["content"] == ""
    assert messages[5]["content"] == [
        {"type": "text", "text": "hello"},
        {"type": "text", "text": "world"},
    ]


def test_create_chat_model_can_enable_explicit_thinking() -> None:
    model = create_chat_model(
        settings=Settings(
            llm_model="gpt-5-mini",
            llm_api_key="key",
            llm_provider="openai",
            llm_base_url="https://api.openai.com/v1",
            llm_reasoning_effort="high",
            llm_thinking_enabled=True,
        )
    )

    assert isinstance(model, ChatLiteLLM)
    assert model.model_kwargs == {
        "reasoning_effort": "high",
        "thinking": {"type": "enabled"},
        "drop_params": True,
    }


def test_create_chat_model_merges_raw_litellm_model_kwargs() -> None:
    model = create_chat_model(
        settings=Settings(
            llm_model="openrouter/google/gemma-4-26b-a4b-it:free",
            llm_api_key="key",
            llm_provider="openrouter",
            llm_base_url="https://openrouter.ai/api/v1",
            llm_reasoning_effort="low",
            llm_model_kwargs_json='{"reasoning_effort": "high"}',
        )
    )

    assert isinstance(model, ChatLiteLLM)
    assert model.model_kwargs == {
        "reasoning_effort": "high",
        "drop_params": True,
    }


def test_openrouter_drops_reasoning_effort_for_non_reasoning_models() -> None:
    optional_params = get_optional_params(
        model="google/gemma-4-26b-a4b-it:free",
        custom_llm_provider="openrouter",
        reasoning_effort="high",
        drop_params=True,
    )

    assert "reasoning_effort" not in optional_params


def test_create_chat_model_rejects_unknown_reasoning_values() -> None:
    with pytest.raises(ValueError, match="Unsupported reasoning effort"):
        create_chat_model(
            settings=Settings(
                llm_model="gpt-5-mini",
                llm_api_key="key",
                llm_provider="openai",
                llm_base_url="https://api.openai.com/v1",
                llm_reasoning_effort="extreme",
            )
        )


def test_zai_message_serialization_preserves_reasoning_outside_content() -> None:
    messages = [
        SystemMessage(content="system"),
        HumanMessage(content="question"),
        AIMessage(
            content=[
                {"type": "thinking", "thinking": "think-1"},
                {"type": "reasoning", "reasoning": "think-2"},
                {"type": "text", "text": "visible"},
            ],
            tool_calls=[
                {
                    "name": "read_file",
                    "args": {"document_id": "doc-1", "offset": 35, "limit": 29},
                    "id": "call-read",
                    "type": "tool_call",
                }
            ],
        ),
        ToolMessage(content='{"ok": true}', tool_call_id="call-read"),
    ]

    assert messages_to_zai_payload(messages) == [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "question"},
        {
            "role": "assistant",
            "content": "visible",
            "reasoning_content": "think-1think-2",
            "tool_calls": [
                {
                    "id": "call-read",
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "arguments": ('{"document_id":"doc-1","offset":35,"limit":29}'),
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call-read", "content": '{"ok": true}'},
    ]


def test_zai_request_payload_uses_raw_litellm_fields() -> None:
    model = ZaiChatModel(
        model="glm-5.1",
        api_key="key",
        base_url="https://api.z.ai/api/paas/v4/",
        request_timeout=1200,
        max_retries=5,
        extra_body={"thinking": {"type": "enabled", "clear_thinking": False}},
    )

    payload = model._request_payload(
        [HumanMessage(content="question")],
        stop=None,
        stream=True,
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read file",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ],
        tool_choice="auto",
    )

    assert payload == {
        "model": "glm-5.1",
        "messages": [{"role": "user", "content": "question"}],
        "custom_llm_provider": "zai",
        "base_url": "https://api.z.ai/api/paas/v4/",
        "api_key": "key",
        "timeout": 1200.0,
        "max_retries": 5,
        "stream": True,
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read file",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ],
        "tool_choice": "auto",
        "extra_body": {
            "thinking": {"type": "enabled", "clear_thinking": False},
            "tool_stream": True,
        },
    }


def test_zai_generate_calls_raw_litellm_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded_payload: dict[str, Any] = {}

    def fake_completion(**payload: Any) -> SimpleNamespace:
        recorded_payload.update(payload)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="visible",
                        reasoning_content="private",
                    )
                )
            ]
        )

    monkeypatch.setattr(zai_chat_model_module, "completion", fake_completion)
    model = ZaiChatModel(
        model="glm-5.1",
        api_key="key",
        base_url="https://api.z.ai/api/paas/v4/",
        request_timeout=1200,
        max_retries=5,
        extra_body={"thinking": {"type": "enabled", "clear_thinking": False}},
    )

    result = model._generate([HumanMessage(content="question")], stop=["END"])

    assert recorded_payload == {
        "model": "glm-5.1",
        "messages": [{"role": "user", "content": "question"}],
        "custom_llm_provider": "zai",
        "base_url": "https://api.z.ai/api/paas/v4/",
        "api_key": "key",
        "timeout": 1200.0,
        "max_retries": 5,
        "stop": ["END"],
        "extra_body": {"thinking": {"type": "enabled", "clear_thinking": False}},
    }
    assert result.generations[0].message.content == [
        {"type": "reasoning", "reasoning": "private"},
        {"type": "text", "text": "visible"},
    ]


async def test_zai_astream_calls_raw_litellm_acompletion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded_payload: dict[str, Any] = {}

    async def fake_stream():
        yield {
            "choices": [
                {
                    "delta": {
                        "reasoning_content": "private",
                        "content": "visible",
                    }
                }
            ]
        }

    async def fake_acompletion(**payload: Any):
        recorded_payload.update(payload)
        return fake_stream()

    monkeypatch.setattr(zai_chat_model_module, "acompletion", fake_acompletion)
    model = ZaiChatModel(
        model="glm-5.1",
        api_key="key",
        base_url="https://api.z.ai/api/paas/v4/",
        request_timeout=1200,
        max_retries=5,
        extra_body={"thinking": {"type": "enabled", "clear_thinking": False}},
    )

    chunks = [
        chunk async for chunk in model._astream([HumanMessage(content="question")])
    ]

    assert recorded_payload == {
        "model": "glm-5.1",
        "messages": [{"role": "user", "content": "question"}],
        "custom_llm_provider": "zai",
        "base_url": "https://api.z.ai/api/paas/v4/",
        "api_key": "key",
        "timeout": 1200.0,
        "max_retries": 5,
        "stream": True,
        "extra_body": {"thinking": {"type": "enabled", "clear_thinking": False}},
    }
    assert chunks[0].message.content_blocks == [
        {"type": "reasoning", "reasoning": "private"}
    ]
    assert chunks[1].text == "visible"


def test_zai_non_streaming_response_parses_reasoning_and_tool_calls() -> None:
    message = SimpleNamespace(
        content="visible",
        reasoning_content="private",
        tool_calls=[
            SimpleNamespace(
                id="call-read",
                function=SimpleNamespace(
                    name="read_file",
                    arguments='{"document_id": "doc-1"}',
                ),
            )
        ],
    )

    parsed = zai_chat_model_module._message_from_zai_response(message)

    assert parsed.content == [
        {"type": "reasoning", "reasoning": "private"},
        {"type": "text", "text": "visible"},
    ]
    assert parsed.additional_kwargs == {"reasoning_content": "private"}
    assert parsed.tool_calls == [
        {
            "name": "read_file",
            "args": {"document_id": "doc-1"},
            "id": "call-read",
            "type": "tool_call",
        }
    ]


def test_zai_streaming_chunk_parses_reasoning_text_and_tool_call_chunks() -> None:
    chunk = SimpleNamespace(
        choices=[
            SimpleNamespace(
                delta=SimpleNamespace(
                    reasoning_content="private",
                    content="visible",
                    tool_calls=[
                        SimpleNamespace(
                            id="call-read",
                            index=0,
                            function=SimpleNamespace(
                                name="read_file",
                                arguments='{"document_id"',
                            ),
                        )
                    ],
                )
            )
        ]
    )

    chunks = zai_chat_model_module._generation_chunks_from_zai_chunk(chunk)

    assert len(chunks) == 3
    assert chunks[0].message.content_blocks == [
        {"type": "reasoning", "reasoning": "private"}
    ]
    assert chunks[1].text == "visible"
    assert chunks[1].message.content_blocks == [{"type": "text", "text": "visible"}]
    assert chunks[2].message.tool_call_chunks == [
        {
            "name": "read_file",
            "args": '{"document_id"',
            "id": "call-read",
            "index": 0,
            "type": "tool_call_chunk",
        }
    ]


async def test_list_project_documents_returns_project_documents(
    client, session_factory, pdf_bytes: bytes
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "LangAgent"})).json()
    first_document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("first.pdf", pdf_bytes, "application/pdf")},
        )
    ).json()
    second_document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("second.pdf", pdf_bytes, "application/pdf")},
        )
    ).json()
    async with session_factory() as session:
        document = await session.get(Document, UUID(first_document["id"]))
        assert document is not None
        document.status = DocumentStatus.ocr_ready
        await session.commit()

    documents = await list_project_documents_impl(
        session_factory=session_factory,
        scope=_chat_scope(project["id"]),
    )
    documents_by_id = {document.id: document for document in documents}

    assert {document.id for document in documents} == {
        first_document["id"],
        second_document["id"],
    }
    assert documents_by_id[first_document["id"]].status == "ocr_markdown_no_rag_chunks"
    assert documents_by_id[second_document["id"]].status == "no_ocr_markdown"
    assert all(not hasattr(document, "has_ocr") for document in documents)


async def test_retrieve_project_context_defaults_to_project_and_can_filter_document(
    client,
    session_factory,
    pdf_bytes: bytes,
    monkeypatch,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Project Retrieval"})
    ).json()
    first_document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("first.pdf", pdf_bytes, "application/pdf")},
        )
    ).json()
    second_document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("second.pdf", pdf_bytes, "application/pdf")},
        )
    ).json()
    other_project = (
        await client.post("/api/v1/projects", json={"name": "Other Project"})
    ).json()
    other_document = (
        await client.post(
            f"/api/v1/projects/{other_project['id']}/documents/upload",
            files={"file": ("other.pdf", pdf_bytes, "application/pdf")},
        )
    ).json()
    monkeypatch.setattr("app.rag.retrieval.embed_query", lambda query: [1.0, 0.0])

    async with session_factory() as session:
        session.add_all(
            [
                DocumentChunk(
                    document_id=UUID(first_document["id"]),
                    chunk_id="first-chunk",
                    text="First document context.",
                    search_text="first document context",
                    embedding=[0.5, 0.0],
                ),
                DocumentChunk(
                    document_id=UUID(second_document["id"]),
                    chunk_id="second-chunk",
                    text="Second document context.",
                    search_text="second document context",
                    markdown_start_offset=5,
                    markdown_end_offset=28,
                    markdown_start_line=2,
                    markdown_end_line=3,
                    page_indices_json=[0],
                    pdf_regions_json=[
                        {
                            "page_index": 0,
                            "page_number": 1,
                            "bbox_2d": [1, 2, 3, 4],
                            "x0": 1,
                            "y0": 2,
                            "x1": 3,
                            "y1": 4,
                            "source": "ocr_block",
                        }
                    ],
                    line_regions_json=[
                        {
                            "page_index": 0,
                            "page_number": 1,
                            "bbox_2d": [2, 3, 4, 5],
                            "x0": 2,
                            "y0": 3,
                            "x1": 4,
                            "y1": 5,
                            "source": "alignment",
                        }
                    ],
                    statement_indices_json=[9],
                    math_spans_json=["inline_math"],
                    embedding=[2.0, 0.0],
                ),
                DocumentStatement(
                    document_id=UUID(second_document["id"]),
                    statement_index=8,
                    statement_type="Lemma",
                    author_label="8",
                    statement_text="Lemma 8. Referenced metadata.",
                ),
                DocumentStatement(
                    document_id=UUID(second_document["id"]),
                    statement_index=9,
                    statement_type="Theorem",
                    author_label="9",
                    statement_text="Theorem 9. Retrieval metadata.",
                    proof_text="Proof of Theorem 9 retrieval metadata.",
                    markdown_start_offset=50,
                    markdown_end_offset=80,
                    markdown_start_line=11,
                    markdown_end_line=13,
                    page_indices_json=[4],
                    pdf_regions_json=[
                        {
                            "page_index": 4,
                            "page_number": 5,
                            "bbox_2d": [10, 20, 30, 40],
                            "source": "statement_highlight",
                        }
                    ],
                    line_regions_json=[
                        {
                            "page_index": 4,
                            "page_number": 5,
                            "bbox_2d": [11, 21, 31, 41],
                            "source": "alignment",
                        }
                    ],
                    proof_markdown_start_offset=81,
                    proof_markdown_end_offset=120,
                    proof_markdown_start_line=14,
                    proof_markdown_end_line=16,
                    proof_page_indices_json=[5],
                    proof_pdf_regions_json=[
                        {
                            "page_index": 5,
                            "page_number": 6,
                            "bbox_2d": [12, 22, 32, 42],
                            "source": "statement_highlight",
                        }
                    ],
                    proof_line_regions_json=[
                        {
                            "page_index": 5,
                            "page_number": 6,
                            "bbox_2d": [13, 23, 33, 43],
                            "source": "alignment",
                        }
                    ],
                    references=[8],
                    used_by=[10],
                ),
                DocumentStatement(
                    document_id=UUID(second_document["id"]),
                    statement_index=10,
                    statement_type="Corollary",
                    author_label="10",
                    statement_text="Corollary 10. Uses theorem 9.",
                ),
            ]
        )
        await session.commit()

    scope = _chat_scope(project["id"])

    project_results, project_artifact = await retrieve_project_context_impl(
        session_factory=session_factory,
        scope=scope,
        query="context",
        limit=2,
        tool_call_id="call-rag",
    )
    document_results, document_artifact = await retrieve_project_context_impl(
        session_factory=session_factory,
        scope=scope,
        query="context",
        document_id=second_document["id"],
        limit=2,
    )

    assert [item["chunk_id"] for item in project_results] == [
        "second-chunk",
        "first-chunk",
    ]
    assert [item["chunk_id"] for item in document_results] == ["second-chunk"]
    assert project_artifact["toolCallId"] == "call-rag"
    assert [source["chunkId"] for source in project_artifact["sources"]] == [
        "second-chunk",
        "first-chunk",
    ]
    assert [source["chunkId"] for source in document_artifact["sources"]] == [
        "second-chunk"
    ]
    assert (
        project_results[0]["citation_id"]
        == f"{second_document['id']}:chunk:second-chunk"
    )
    assert project_results[0]["document_title"] == "second"
    assert project_results[0]["markdown_location"] == {
        "start_line": 2,
        "end_line": 3,
        "start_offset": 5,
        "end_offset": 28,
    }
    assert "page_indices" not in project_results[0]
    assert "pdf_regions" not in project_results[0]
    assert "line_regions" not in project_results[0]
    assert "statement_indices" not in project_results[0]
    assert "math_spans" not in project_results[0]
    assert project_artifact["sources"][0]["sourceId"] == (
        f"{second_document['id']}:chunk:second-chunk"
    )
    assert project_artifact["sources"][0]["documentId"] == second_document["id"]
    assert project_artifact["sources"][0]["documentTitle"] == "second"
    assert project_artifact["sources"][0]["citationId"] == (
        f"{second_document['id']}:chunk:second-chunk"
    )
    assert project_artifact["sources"][0]["title"] == "second"
    assert project_artifact["sources"][0]["pageIndices"] == [0]
    assert project_artifact["sources"][0]["pdf_regions"] == [
        {"page_index": 0, "bbox_2d": [1.0, 2.0, 3.0, 4.0]}
    ]
    assert project_artifact["sources"][0]["line_regions"] == [
        {"page_index": 0, "bbox_2d": [2.0, 3.0, 4.0, 5.0]}
    ]
    assert project_artifact["sources"][0]["markdownStartLine"] == 2
    assert project_artifact["sources"][0]["markdownEndLine"] == 3
    assert project_artifact["sources"][0]["snippet"] == "Second document context."
    assert project_results[0]["statements"][0]["name"] == "Theorem 9"
    assert "canonicalName" not in project_results[0]["statements"][0]
    assert "document_id" not in project_results[0]["statements"][0]
    assert "document_title" not in project_results[0]["statements"][0]
    assert "statement_index" not in project_results[0]["statements"][0]
    assert "snippet" not in project_results[0]["statements"][0]
    assert project_results[0]["statements"][0]["markdown_location"] == {
        "start_line": 11,
        "end_line": 13,
    }
    assert project_results[0]["statements"][0]["statement"] == (
        "Theorem 9. Retrieval metadata."
    )
    assert project_results[0]["statements"][0]["proof"] == (
        "Proof of Theorem 9 retrieval metadata."
    )
    assert project_results[0]["statements"][0]["proof_markdown_location"] == {
        "start_line": 14,
        "end_line": 16,
        "start_offset": 81,
        "end_offset": 120,
    }
    assert "page_indices" not in project_results[0]["statements"][0]
    assert "line_regions" not in project_results[0]["statements"][0]
    assert "pdf_regions" not in project_results[0]["statements"][0]
    assert "references" not in project_results[0]["statements"][0]
    assert "used_by" not in project_results[0]["statements"][0]
    assert project_results[0]["statements"][0]["reference_names"] == ["Lemma 8"]
    assert project_results[0]["statements"][0]["used_by_names"] == ["Corollary 10"]
    assert "metadata" not in project_results[0]

    with pytest.raises(ValueError, match="not linked"):
        await retrieve_project_context_impl(
            session_factory=session_factory,
            scope=scope,
            query="context",
            document_id=other_document["id"],
            limit=2,
        )


async def test_retrieve_project_context_statement_relationships_use_names_only(
    client,
    session_factory,
    pdf_bytes: bytes,
    monkeypatch,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Named Relationships"})
    ).json()
    document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("relationships.pdf", pdf_bytes, "application/pdf")},
        )
    ).json()
    monkeypatch.setattr("app.rag.retrieval.embed_query", lambda query: [1.0, 0.0])

    document_id = UUID(document["id"])
    async with session_factory() as session:
        session.add_all(
            [
                DocumentChunk(
                    document_id=document_id,
                    chunk_id="relationship-chunk",
                    text="Lemma 4.5 depends on two earlier statements.",
                    search_text="lemma 4 5 depends on two earlier statements",
                    statement_indices_json=[3],
                    embedding=[1.0, 0.0],
                ),
                DocumentStatement(
                    document_id=document_id,
                    statement_index=1,
                    statement_type="Lemma",
                    author_label="4.1",
                    statement_text="Lemma 4.1.",
                ),
                DocumentStatement(
                    document_id=document_id,
                    statement_index=2,
                    statement_type="Proposition",
                    author_label="4.3",
                    statement_text="Proposition 4.3.",
                ),
                DocumentStatement(
                    document_id=document_id,
                    statement_index=3,
                    statement_type="Lemma",
                    author_label="4.5",
                    statement_text="Lemma 4.5.",
                    references=[1, 2],
                    used_by=[4],
                ),
                DocumentStatement(
                    document_id=document_id,
                    statement_index=4,
                    statement_type="Theorem",
                    author_label="4.7",
                    statement_text="Theorem 4.7.",
                    references=[3],
                ),
            ]
        )
        await session.commit()

    results, artifact = await retrieve_project_context_impl(
        session_factory=session_factory,
        scope=_chat_scope(project["id"]),
        query="lemma",
        limit=1,
    )

    statement = results[0]["statements"][0]
    assert statement["name"] == "Lemma 4.5"
    assert statement["reference_names"] == ["Lemma 4.1", "Proposition 4.3"]
    assert statement["used_by_names"] == ["Theorem 4.7"]
    assert "references" not in statement
    assert "used_by" not in statement
    assert artifact["sources"][0]["chunkId"] == "relationship-chunk"


async def test_statement_search_defaults_to_current_pdf_and_returns_slim_payload_with_source(
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Statement Search"})
    ).json()
    current_document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("current.pdf", pdf_bytes, "application/pdf")},
        )
    ).json()
    other_document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("other.pdf", pdf_bytes, "application/pdf")},
        )
    ).json()
    external_project = (
        await client.post("/api/v1/projects", json={"name": "External Statements"})
    ).json()
    external_document = (
        await client.post(
            f"/api/v1/projects/{external_project['id']}/documents/upload",
            files={"file": ("external.pdf", pdf_bytes, "application/pdf")},
        )
    ).json()

    async with session_factory() as session:
        repository = StatementIndexRepository(session)
        await repository.replace_for_document(
            document_id=UUID(current_document["id"]),
            app_resolved_statements=AppResolvedStatements.from_pipeline_payload(
                {
                    "statements": [
                        {
                            "index": 0,
                            "type": "Lemma",
                            "author_label": "4.4",
                            "statement": "Lemma 4.4. A preparatory bound.",
                        },
                        {
                            "index": 1,
                            "type": "Theorem",
                            "author_label": "4.5",
                            "statement": "Theorem 4.5. Main current result.",
                            "proof": "Proof uses the preparatory bound.",
                            "markdown_start_offset": 5,
                            "markdown_end_offset": 35,
                            "markdown_start_line": 2,
                            "markdown_end_line": 4,
                            "page_indices": [2],
                            "pdf_regions": [
                                {
                                    "page_index": 2,
                                    "bbox_2d": [1, 2, 3, 4],
                                }
                            ],
                            "line_regions": [{"page_index": 2, "global_line_index": 9}],
                            "proof_markdown_start_offset": 36,
                            "proof_markdown_end_offset": 72,
                            "proof_markdown_start_line": 5,
                            "proof_markdown_end_line": 7,
                            "proof_pdf_regions": [
                                {
                                    "page_index": 3,
                                    "bbox_2d": [5, 6, 7, 8],
                                }
                            ],
                            "proof_line_regions": [
                                {"page_index": 3, "global_line_index": 12}
                            ],
                            "equations": ["4.5"],
                            "references": [0],
                        },
                        {
                            "index": 2,
                            "type": "Corollary",
                            "author_label": "4.6",
                            "statement": "Corollary 4.6. Uses Theorem 4.5.",
                            "references": [1],
                        },
                    ]
                }
            ),
        )
        await repository.replace_for_document(
            document_id=UUID(other_document["id"]),
            app_resolved_statements=AppResolvedStatements.from_pipeline_payload(
                {
                    "statements": [
                        {
                            "index": 0,
                            "type": "Theorem",
                            "author_label": "4.5",
                            "statement": "Theorem 4.5. Other project document result.",
                        }
                    ]
                }
            ),
        )
        await repository.replace_for_document(
            document_id=UUID(external_document["id"]),
            app_resolved_statements=AppResolvedStatements.from_pipeline_payload(
                {
                    "statements": [
                        {
                            "index": 0,
                            "type": "Theorem",
                            "author_label": "4.5",
                            "statement": "Theorem 4.5. External result.",
                        }
                    ]
                }
            ),
        )
        await session.commit()

    scope = _chat_scope(project["id"])
    context = _pdf_chat_context(
        project_id=project["id"],
        current_pdf_document_id=current_document["id"],
    )
    current_document_id = resolve_statement_search_document_id(context, None)
    current_results = await statement_search_impl(
        session_factory=session_factory,
        scope=scope,
        query="Theorem 4.5",
        document_id=current_document_id,
        tool_call_id="call-current",
    )
    document_results = await statement_search_impl(
        session_factory=session_factory,
        scope=scope,
        query="Theorem 4.5",
        document_id=other_document["id"],
        tool_call_id="call-other",
    )
    missing_result = await statement_search_impl(
        session_factory=session_factory,
        scope=scope,
        query="Theorem 9.9",
        document_id=current_document_id,
    )

    assert current_results is not None
    result, artifact = current_results
    assert (result["document_title"], result["name"]) == ("current", "Theorem 4.5")
    assert result["name"] == "Theorem 4.5"
    assert result["statement"] == "Theorem 4.5. Main current result."
    assert result["proof"] == "Proof uses the preparatory bound."
    assert result["markdown_location"] == {
        "start_line": 2,
        "end_line": 4,
        "start_offset": 5,
        "end_offset": 35,
    }
    assert result["proof_markdown_location"] == {
        "start_line": 5,
        "end_line": 7,
        "start_offset": 36,
        "end_offset": 72,
    }
    assert result["equations"] == ["4.5"]
    assert result["references"] == ["Lemma 4.4"]
    assert result["used_by"] == ["Corollary 4.6"]
    assert "pdf_regions" not in result
    assert artifact == {
        "toolCallId": "call-current",
        "document_id": current_document["id"],
        "document_title": "current",
        "statement_index": 1,
        "name": "Theorem 4.5",
        "targets": [
            {
                "kind": "statement",
                "label": "Highlight statement",
                "page_indices": [2],
                "line_regions": [
                    {"page_index": 2, "bbox_2d": None, "global_line_index": 9}
                ],
                "pdf_regions": [{"page_index": 2, "bbox_2d": [1.0, 2.0, 3.0, 4.0]}],
            },
            {
                "kind": "proof",
                "label": "Highlight proof",
                "page_indices": [3],
                "line_regions": [
                    {"page_index": 3, "bbox_2d": None, "global_line_index": 12}
                ],
                "pdf_regions": [{"page_index": 3, "bbox_2d": [5.0, 6.0, 7.0, 8.0]}],
            },
        ],
    }
    assert document_results is not None
    document_model, document_artifact = document_results
    assert (document_model["document_title"], document_model["name"]) == (
        "other",
        "Theorem 4.5",
    )
    assert document_artifact["toolCallId"] == "call-other"
    assert document_artifact["document_title"] == "other"
    assert document_artifact["statement_index"] == 0
    assert missing_result is None

    with pytest.raises(ValueError, match="not linked"):
        await statement_search_impl(
            session_factory=session_factory,
            scope=scope,
            query="Theorem 4.5",
            document_id=external_document["id"],
        )


async def test_read_file_reads_default_window(
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Markdown Read"})
    ).json()
    document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        )
    ).json()
    markdown = "\n".join(f"Line {index}" for index in range(1, 602))
    await _seed_ready_document(session_factory, document["id"], markdown=markdown)

    result = await read_file_impl(
        session_factory=session_factory,
        scope=_chat_scope(project["id"]),
        document_id=document["id"],
    )

    assert result["content_type"] == "ocr_markdown"
    assert result["line_numbering"] == "1-indexed"
    assert result["offset"] == 1
    assert result["limit"] == 200
    assert result["total_lines"] == 601
    assert result["start_line"] == 1
    assert result["end_line"] == 200
    assert result["has_more"] is True
    assert result["next_offset"] == 201
    assert result["truncated_by"] == "line_limit"
    assert result["text"].splitlines()[0] == "00001 | Line 1"
    assert result["text"].splitlines()[-1] == "00200 | Line 200"


async def test_read_file_allows_project_document(
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Project Markdown Read"})
    ).json()
    await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        files={"file": ("first.pdf", pdf_bytes, "application/pdf")},
    )
    second_document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("second.pdf", pdf_bytes, "application/pdf")},
        )
    ).json()
    await _seed_ready_document(
        session_factory,
        second_document["id"],
        markdown="Second document markdown.",
    )

    result = await read_file_impl(
        session_factory=session_factory,
        scope=_chat_scope(project["id"]),
        document_id=second_document["id"],
    )

    assert result["document_id"] == second_document["id"]
    assert result["text"] == "00001 | Second document markdown."


async def test_read_file_honors_source_line_limit_and_splits_long_lines(
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Markdown Slice"})
    ).json()
    document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        )
    ).json()
    await _seed_ready_document(
        session_factory,
        document["id"],
        markdown="\n".join(
            ["Alpha", "Beta", "x" * (MAX_READ_FILE_LINE_CHARS + 1), "Delta"]
        ),
    )

    result = await read_file_impl(
        session_factory=session_factory,
        scope=_chat_scope(project["id"]),
        document_id=document["id"],
        offset=3,
        limit=1,
    )

    lines = result["text"].splitlines()
    assert result["start_line"] == 3
    assert result["end_line"] == 3
    assert result["has_more"] is True
    assert result["next_offset"] == 4
    assert result["truncated_by"] == "line_limit"
    assert lines[0].startswith("00003 | ")
    assert len(lines[0].removeprefix("00003 | ")) == MAX_READ_FILE_LINE_CHARS
    assert lines[1] == "00003.1 | x"


async def test_read_file_reports_line_limit_truncation(
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Markdown Line Limit"})
    ).json()
    document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        )
    ).json()
    await _seed_ready_document(
        session_factory,
        document["id"],
        markdown="\n".join(["Alpha", "Beta", "Gamma"]),
    )

    result = await read_file_impl(
        session_factory=session_factory,
        scope=_chat_scope(project["id"]),
        document_id=document["id"],
        limit=2,
    )

    assert result["end_line"] == 2
    assert result["has_more"] is True
    assert result["next_offset"] == 3
    assert result["truncated_by"] == "line_limit"
    assert result["text"].splitlines() == ["00001 | Alpha", "00002 | Beta"]


async def test_read_file_reports_total_char_truncation(
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Markdown Char Limit"})
    ).json()
    document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        )
    ).json()
    await _seed_ready_document(
        session_factory,
        document["id"],
        markdown="\n".join("x" * 2000 for _ in range(30)),
    )

    result = await read_file_impl(
        session_factory=session_factory,
        scope=_chat_scope(project["id"]),
        document_id=document["id"],
        limit=30,
    )

    text = result["text"]
    assert len(text) <= MAX_READ_FILE_TOTAL_CHARS
    assert result["end_line"] == 24
    assert result["has_more"] is True
    assert result["next_offset"] == 25
    assert result["truncated_by"] == "total_chars"
    assert len(text.splitlines()) == 24


async def test_read_file_truncates_single_line_that_exceeds_total_char_limit(
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Huge Markdown Line"})
    ).json()
    document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        )
    ).json()
    await _seed_ready_document(
        session_factory,
        document["id"],
        markdown="\n".join(["x" * (MAX_READ_FILE_TOTAL_CHARS + 1000), "Beta"]),
    )

    result = await read_file_impl(
        session_factory=session_factory,
        scope=_chat_scope(project["id"]),
        document_id=document["id"],
        limit=2,
    )

    text = result["text"]
    assert len(text) <= MAX_READ_FILE_TOTAL_CHARS
    assert result["start_line"] == 1
    assert result["end_line"] == 1
    assert result["has_more"] is True
    assert result["next_offset"] == 2
    assert result["truncated_by"] == "total_chars"
    assert text.startswith("00001 | ")
    assert text.endswith("[line truncated to fit read_file total char limit]")


async def test_read_file_clamps_limit(
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Markdown Clamp"})
    ).json()
    document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        )
    ).json()
    markdown = "\n".join(f"Line {index}" for index in range(1, 2102))
    await _seed_ready_document(session_factory, document["id"], markdown=markdown)

    result = await read_file_impl(
        session_factory=session_factory,
        scope=_chat_scope(project["id"]),
        document_id=document["id"],
        limit=9999,
    )

    assert result["limit"] == 2000
    assert result["end_line"] == 2000
    assert result["has_more"] is True
    assert result["next_offset"] == 2001
    assert result["truncated_by"] == "line_limit"


async def test_read_file_rejects_unlinked_document(
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    first_project = (
        await client.post("/api/v1/projects", json={"name": "First"})
    ).json()
    second_project = (
        await client.post("/api/v1/projects", json={"name": "Second"})
    ).json()
    document = (
        await client.post(
            f"/api/v1/projects/{first_project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        )
    ).json()
    await _seed_ready_document(session_factory, document["id"])

    with pytest.raises(ValueError, match="not linked to the configured project"):
        await read_file_impl(
            session_factory=session_factory,
            scope=_chat_scope(second_project["id"]),
            document_id=document["id"],
        )


async def test_read_file_rejects_document_without_ocr(
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "No OCR"})).json()
    document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        )
    ).json()

    with pytest.raises(ValueError, match="OCR markdown"):
        await read_file_impl(
            session_factory=session_factory,
            scope=_chat_scope(project["id"]),
            document_id=document["id"],
        )


async def test_read_file_rejects_offset_beyond_document(
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Offset Beyond"})
    ).json()
    document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        )
    ).json()
    await _seed_ready_document(session_factory, document["id"], markdown="Alpha\nBeta")

    with pytest.raises(ValueError, match="2 lines total"):
        await read_file_impl(
            session_factory=session_factory,
            scope=_chat_scope(project["id"]),
            document_id=document["id"],
            offset=3,
        )


async def test_agent_uses_retrieval_tool_for_one_turn(
    client, session_factory, pdf_bytes: bytes
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "PDF Chat Agent"})
    ).json()
    document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        )
    ).json()
    await _seed_ready_document(session_factory, document["id"])

    fake_model = ScriptedToolChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "retrieve_project_context",
                        "args": {"query": "theorem statement", "limit": 3},
                        "id": "call-retrieve",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="The theorem statement is stored in the retrieved chunk."
            ),
        ]
    )
    agent = create_pdf_chat_agent(
        model=fake_model,
        checkpointer=create_memory_checkpointer(),
        session_factory_provider=lambda: session_factory,
    )
    config = {
        "configurable": {
            "thread_id": "thread-1",
        }
    }
    context = _pdf_chat_context(project_id=project["id"])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = await agent.ainvoke(
            {"messages": [HumanMessage(content="Find the theorem statement")]},
            config=config,
            context=context,
        )

    assert isinstance(result["messages"][-1], AIMessage)
    assert "retrieved chunk" in result["messages"][-1].content.lower()
    assert any(isinstance(message, ToolMessage) for message in result["messages"])
    assert not [
        warning
        for warning in caught
        if "PydanticSerializationUnexpectedValue" in str(warning.message)
    ]


async def test_agent_allows_tool_from_custom_middleware() -> None:
    @tool
    def custom_lookup(query: str) -> str:
        """Look up custom middleware data."""
        return f"custom lookup result for {query}"

    class CustomToolMiddleware(AgentMiddleware):
        tools = [custom_lookup]

    class ObservingToolChatModel(ScriptedToolChatModel):
        def _generate(
            self,
            messages,
            stop=None,
            run_manager=None,
            **kwargs,
        ):
            if self.i == 1:
                assert any(
                    isinstance(message, ToolMessage)
                    and "custom lookup result for theorem" in str(message.content)
                    for message in messages
                )
            return super()._generate(
                messages,
                stop=stop,
                run_manager=run_manager,
                **kwargs,
            )

    fake_model = ObservingToolChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "custom_lookup",
                        "args": {"query": "theorem"},
                        "id": "call-custom",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Observed custom lookup result."),
        ]
    )
    agent = create_pdf_chat_agent(
        model=fake_model,
        checkpointer=create_memory_checkpointer(),
        middleware=[CustomToolMiddleware()],
    )

    result = await agent.ainvoke(
        {"messages": [HumanMessage(content="Use the custom lookup")]},
        config={"configurable": {"thread_id": "custom-tool-thread"}},
        context=_pdf_chat_context(project_id=str(uuid4())),
    )

    tool_messages = [
        message for message in result["messages"] if isinstance(message, ToolMessage)
    ]
    assert result["messages"][-1].content == "Observed custom lookup result."
    assert any(
        "custom lookup result for theorem" in str(message.content)
        for message in tool_messages
    )
    assert not any(message.name == "invalid_tool" for message in tool_messages)


async def test_agent_hides_invalid_tool_from_model_bound_tools() -> None:
    @tool
    def custom_lookup(query: str) -> str:
        """Look up custom middleware data."""
        return f"custom lookup result for {query}"

    class CustomToolMiddleware(AgentMiddleware):
        tools = [custom_lookup]

    bound_tool_names: set[str] = set()

    class RecordingToolChatModel(ScriptedToolChatModel):
        def bind_tools(self, tools, *, tool_choice=None, **kwargs) -> Runnable:
            del tool_choice, kwargs
            for tool_like in tools:
                assert isinstance(tool_like, BaseTool)
                bound_tool_names.add(tool_like.name)
            return self

    agent = create_pdf_chat_agent(
        model=RecordingToolChatModel(responses=[AIMessage(content="Done.")]),
        checkpointer=create_memory_checkpointer(),
        middleware=[CustomToolMiddleware()],
    )

    await agent.ainvoke(
        {"messages": [HumanMessage(content="Answer without tools")]},
        config={"configurable": {"thread_id": "hidden-invalid-tool-thread"}},
        context=_pdf_chat_context(project_id=str(uuid4())),
    )

    assert "invalid_tool" not in bound_tool_names
    assert {
        "list_project_documents",
        "retrieve_project_context",
        "statement_search",
        "read_file",
        "custom_lookup",
    } <= bound_tool_names


async def test_agent_retrieval_scope_current_pdf_uses_runtime_context(
    client,
    session_factory,
    pdf_bytes: bytes,
    monkeypatch,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "PDF Chat Current RAG"})
    ).json()
    current_document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("current.pdf", pdf_bytes, "application/pdf")},
        )
    ).json()
    other_document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("other.pdf", pdf_bytes, "application/pdf")},
        )
    ).json()
    monkeypatch.setattr("app.rag.retrieval.embed_query", lambda query: [1.0, 0.0])

    async with session_factory() as session:
        session.add_all(
            [
                DocumentChunk(
                    document_id=UUID(current_document["id"]),
                    chunk_id="current-chunk",
                    text="Current PDF retrieval context.",
                    search_text="current pdf retrieval context",
                    embedding=[0.5, 0.0],
                ),
                DocumentChunk(
                    document_id=UUID(other_document["id"]),
                    chunk_id="other-chunk",
                    text="Other PDF retrieval context.",
                    search_text="other pdf retrieval context",
                    embedding=[2.0, 0.0],
                ),
            ]
        )
        await session.commit()

    fake_model = ScriptedToolChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "retrieve_project_context",
                        "args": {
                            "query": "retrieval context",
                            "scope": "current_pdf",
                            "limit": 2,
                        },
                        "id": "call-retrieve-current",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="The current PDF context was retrieved."),
        ]
    )
    agent = create_pdf_chat_agent(
        model=fake_model,
        checkpointer=create_memory_checkpointer(),
        session_factory_provider=lambda: session_factory,
    )

    result = await agent.ainvoke(
        {"messages": [HumanMessage(content="Search the open PDF")]},
        config={"configurable": {"thread_id": "thread-current-retrieval"}},
        context=_pdf_chat_context(
            project_id=project["id"],
            current_pdf_document_id=current_document["id"],
        ),
    )

    tool_messages = [
        message for message in result["messages"] if isinstance(message, ToolMessage)
    ]
    assert tool_messages
    assert "Current PDF retrieval context." in tool_messages[-1].content
    assert "Other PDF retrieval context." not in tool_messages[-1].content


async def test_agent_can_read_file_before_answering(
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "PDF Chat Agent"})
    ).json()
    document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        )
    ).json()
    await _seed_ready_document(
        session_factory, document["id"], markdown="Alpha\nBeta\nGamma"
    )

    fake_model = ScriptedToolChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "read_file",
                        "args": {
                            "document_id": document["id"],
                            "offset": 2,
                            "limit": 1,
                        },
                        "id": "call-read-markdown",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="The requested markdown line says Beta."),
        ]
    )
    agent = create_pdf_chat_agent(
        model=fake_model,
        checkpointer=create_memory_checkpointer(),
        session_factory_provider=lambda: session_factory,
    )

    result = await agent.ainvoke(
        {"messages": [HumanMessage(content="Read line 2")]},
        config={"configurable": {"thread_id": "thread-read-markdown"}},
        context=_pdf_chat_context(project_id=project["id"]),
    )

    tool_messages = [
        message for message in result["messages"] if isinstance(message, ToolMessage)
    ]
    assert tool_messages
    assert "00002 | Beta" in tool_messages[-1].content
    assert "beta" in result["messages"][-1].content.lower()


async def test_agent_read_file_defaults_to_current_pdf_document(
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "PDF Chat Current"})
    ).json()
    document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        )
    ).json()
    await _seed_ready_document(session_factory, document["id"], markdown="Alpha\nBeta")

    fake_model = ScriptedToolChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "read_file",
                        "args": {"offset": 2, "limit": 1},
                        "id": "call-read-current",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="The current PDF line says Beta."),
        ]
    )
    agent = create_pdf_chat_agent(
        model=fake_model,
        checkpointer=create_memory_checkpointer(),
        session_factory_provider=lambda: session_factory,
    )

    result = await agent.ainvoke(
        {"messages": [HumanMessage(content="Read line 2 of the open PDF")]},
        config={"configurable": {"thread_id": "thread-read-current"}},
        context=_pdf_chat_context(
            project_id=project["id"],
            current_pdf_document_id=document["id"],
        ),
    )

    tool_messages = [
        message for message in result["messages"] if isinstance(message, ToolMessage)
    ]
    assert tool_messages
    assert "00002 | Beta" in tool_messages[-1].content


async def test_agent_can_make_multiple_tool_calls_before_answering(
    client, session_factory, pdf_bytes: bytes
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "PDF Chat Agent"})
    ).json()
    document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        )
    ).json()
    await _seed_ready_document(session_factory, document["id"])

    fake_model = ScriptedToolChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "retrieve_project_context",
                        "args": {"query": "theorem statement", "limit": 3},
                        "id": "call-retrieve",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "read_file",
                        "args": {
                            "document_id": document["id"],
                            "offset": 1,
                            "limit": 2,
                        },
                        "id": "call-read-file",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="The theorem statement is confirmed by retrieval and OCR lines."
            ),
        ]
    )
    agent = create_pdf_chat_agent(
        model=fake_model,
        checkpointer=create_memory_checkpointer(),
        session_factory_provider=lambda: session_factory,
    )
    context = _pdf_chat_context(project_id=project["id"])

    result = await agent.ainvoke(
        {"messages": [HumanMessage(content="Find and confirm the theorem statement")]},
        config={"configurable": {"thread_id": "thread-multi-tool"}},
        context=context,
    )

    tool_messages = [
        message for message in result["messages"] if isinstance(message, ToolMessage)
    ]
    assert len(tool_messages) == 2
    assert [(message.name, message.tool_call_id) for message in tool_messages] == [
        ("retrieve_project_context", "call-retrieve"),
        ("read_file", "call-read-file"),
    ]

    retrieval_results = json.loads(tool_messages[0].content)
    assert retrieval_results == [
        {
            "document_id": document["id"],
            "document_title": "paper",
            "chunk_id": "chunk-1",
            "citation_id": f"{document['id']}:chunk:chunk-1",
            "score": 0.03278688524590164,
            "text": "This theorem statement is stored for retrieval.",
            "markdown_location": {
                "start_line": 1,
                "end_line": 2,
                "start_offset": 0,
                "end_offset": 41,
            },
            "statements": [],
        }
    ]
    assert json.loads(tool_messages[1].content) == {
        "document_id": document["id"],
        "title": "paper",
        "content_type": "ocr_markdown",
        "line_numbering": "1-indexed",
        "offset": 1,
        "limit": 2,
        "total_lines": 2,
        "start_line": 1,
        "end_line": 2,
        "has_more": False,
        "next_offset": None,
        "truncated_by": None,
        "text": (
            "00001 | Selected text appears in markdown.\n"
            "00002 | This theorem statement is stored for retrieval."
        ),
    }
    assert isinstance(result["messages"][-1], AIMessage)
    assert (
        result["messages"][-1].content
        == "The theorem statement is confirmed by retrieval and OCR lines."
    )


async def test_agent_uses_selection_prompt_context_and_persists_messages(
    client, session_factory, pdf_bytes: bytes
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "PDF Chat Agent"})
    ).json()
    document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        )
    ).json()
    await _seed_ready_document(session_factory, document["id"])

    fake_model = ScriptedToolChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "retrieve_project_context",
                        "args": {"query": "theorem statement", "limit": 3},
                        "id": "call-retrieve",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="The theorem statement is stored in the retrieved chunk."
            ),
            AIMessage(
                content="The selected snippet resolves to the OCR block containing Selected text."
            ),
        ]
    )
    agent = create_pdf_chat_agent(
        model=fake_model,
        checkpointer=create_memory_checkpointer(),
        session_factory_provider=lambda: session_factory,
    )
    config = {
        "configurable": {
            "thread_id": "thread-1",
        }
    }
    context = _pdf_chat_context(project_id=project["id"])

    first = await agent.ainvoke(
        {"messages": [HumanMessage(content="Find the theorem statement")]},
        config=config,
        context=context,
    )
    assert "theorem statement" in first["messages"][-1].content.lower()

    selection: SelectionInput = {
        "document_id": document["id"],
        "pages": [
            {
                "page_index": 0,
                "rects": [{"x0": 0, "y0": 0, "x1": 50, "y1": 10}],
            }
        ],
        "text": "Selected text",
    }
    second = await agent.ainvoke(
        {"messages": [HumanMessage(content="Use the selected snippet")]},
        config=config,
        context=_pdf_chat_context(
            project_id=project["id"],
            selection=selection,
        ),
    )

    assert "selected text" in second["messages"][-1].content.lower()
    all_messages = second["messages"]
    assert any(isinstance(message, ToolMessage) for message in all_messages)
    assert len(all_messages) >= 6


async def test_pdf_chat_agent_can_switch_models_per_turn_with_context(
    monkeypatch,
) -> None:
    first_model = ScriptedToolChatModel(
        responses=[AIMessage(content="Answered by first model.")]
    )
    second_model = ScriptedToolChatModel(
        responses=[AIMessage(content="Answered by second model.")]
    )

    def create_model_from_context(*, context, **kwargs):
        del kwargs
        return first_model if context["agentModel"] == "first" else second_model

    monkeypatch.setattr(
        "app.chat.agent.pdf_chat.create_chat_model", create_model_from_context
    )
    agent = create_pdf_chat_agent(checkpointer=create_memory_checkpointer())
    config = {"configurable": {"thread_id": "thread-model-switch"}}

    first = await agent.ainvoke(
        {"messages": [HumanMessage(content="Use model one")]},
        config=config,
        context=_pdf_chat_context(
            project_id="9db6430f-139d-4c7d-a5ea-1659c16fe3d4",
            agent_model="first",
        ),
    )
    second = await agent.ainvoke(
        {"messages": [HumanMessage(content="Use model two")]},
        config=config,
        context=_pdf_chat_context(
            project_id="9db6430f-139d-4c7d-a5ea-1659c16fe3d4",
            agent_model="second",
        ),
    )

    assert "first model" in first["messages"][-1].content
    assert "second model" in second["messages"][-1].content
    assert any(
        isinstance(message, AIMessage) and "first model" in message.content
        for message in second["messages"]
    )
