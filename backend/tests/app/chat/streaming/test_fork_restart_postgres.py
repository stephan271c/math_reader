"""A fork survives normal source deletion and a closed/reopened PostgreSQL runtime."""

from contextlib import asynccontextmanager
from uuid import UUID

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg import sql

from app.chat.agent.runtime import close_pdf_chat_agent, start_pdf_chat_agent
from app.chat.agent.runtime_config import pdf_chat_agent_config
from app.chat.repository import ChatRepository
from app.chat.virtual_paths import document_virtual_path
from app.documents.models import Document, DocumentAlignmentPage, DocumentArtifact
from doc_processing.selection.alignment import ALIGNMENT_VERSION
from tests.app.chat_agent_helpers import (
    ScriptedToolChatModel,
    create_test_pdf_chat_agent,
)
from tests.app.chat.streaming.test_chat_forking import (
    _create_thread,
    _fork,
    _messages,
    _run,
    _workspace_state,
)
from tests.app.chat.test_chat_postgres_contracts import _postgres_checkpointer_conninfo


def _call(name: str, args: dict, call_id: str) -> AIMessage:
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": call_id}]
    )


async def test_fork_reopens_after_source_deletion_with_transcript_citations_and_files(
    client,
    app,
    app_factory,
    session_factory,
    postgres_database,
    monkeypatch,
) -> None:
    (
        project_id,
        document_id,
    ) = await app_factory.create_project_with_alignment_ready_document(
        title="Evidence.pdf", markdown_text="Original document evidence."
    )
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        assert document is not None and artifact is not None
        session.add(
            DocumentAlignmentPage(
                document_id=document_id,
                page_index=0,
                alignment_version=ALIGNMENT_VERSION,
                pipeline_generation_id=document.pipeline_generation_id,
                ocr_revision=artifact.ocr_revision,
                alignment_json={
                    "mappings": [
                        {
                            "markdown_start": 0,
                            "markdown_end": len(artifact.ocr_markdown),
                            "global_pdf_line_index": 0,
                        }
                    ],
                },
            )
        )
        await session.commit()
    model = ScriptedToolChatModel(
        responses=[
            _call(
                "write_file",
                {"file_path": "/notes/proof.md", "content": "Committed project proof"},
                "save-note",
            ),
            _call(
                "read_file",
                {
                    "file_path": document_virtual_path(document_id),
                    "start_line": 1,
                    "limit": 1,
                },
                "read-evidence",
            ),
            AIMessage(content="Evidence is available."),
            AIMessage(content="Annotation reviewed."),
            _call(
                "edit_file",
                {
                    "file_path": "/notes/proof.md",
                    "old_string": "Committed project proof",
                    "new_string": "Current committed project proof",
                },
                "change-note",
            ),
            AIMessage(content="Later source suffix."),
        ]
    )
    conninfo = _postgres_checkpointer_conninfo(postgres_database)
    opened_savers = []

    @asynccontextmanager
    async def persistent_checkpointer():
        async with AsyncPostgresSaver.from_conn_string(conninfo) as saver:
            await saver.setup()
            opened_savers.append(saver)
            yield saver

    def assembled_agent(*, checkpointer, session_factory, **kwargs):
        agent = create_test_pdf_chat_agent(
            model=model, checkpointer=checkpointer, session_factory=session_factory
        )
        seed_turn_input = agent.aseed_turn_input

        async def seed_checkpoint_files(agent_input, config):
            seeded = await seed_turn_input(agent_input, config)
            # Checkpoint file state is internal; public writes only save notes.
            content = {
                "Prepare the evidence": "Private working evidence",
                "Make a later change": "Later private source change",
            }.get(agent_input["messages"][-1].content)
            if content is None:
                return seeded
            return await agent.aupdate_state(
                seeded,
                {
                    "files": {
                        "/scratch/work.md": {"content": content, "encoding": "utf-8"}
                    }
                },
                as_node="__start__",
            )

        monkeypatch.setattr(agent, "aseed_turn_input", seed_checkpoint_files)
        return agent

    monkeypatch.setattr(
        "app.chat.agent.runtime.generate_checkpointer", persistent_checkpointer
    )
    monkeypatch.setattr("app.chat.agent.runtime.create_pdf_chat_agent", assembled_agent)
    await close_pdf_chat_agent(app)
    await start_pdf_chat_agent(app)
    source = await _create_thread(client, str(project_id), title="Persistent source")
    await _run(client, app, source["id"], "Prepare the evidence")
    first_messages = await _messages(client, source["id"])
    first_assistant = first_messages[-1]
    citations = [
        part
        for part in first_assistant["parts"]
        if part["type"] == "data-read-file-result" and part["data"].get("source")
    ]
    assert len(citations) == 1, first_assistant
    citation = citations[0]
    assert "Original document evidence." in citation["data"]["preview"]
    assert citation["data"]["source"]["documentId"] == str(document_id)
    assert citation["data"]["source"]["regions"]
    annotation = {
        "id": "explain-evidence",
        "source_role": "assistant",
        "source_message_id": first_assistant["id"],
        "selected_text": "Evidence is available.",
        "comment": "Explain this evidence",
        "locator": {
            "body_index": next(
                index
                for index, part in enumerate(first_assistant["parts"])
                if part["type"] == "text"
            ),
            "start": 0,
            "end": 22,
        },
    }
    response = await client.post(
        f"/api/v1/chat/threads/{source['id']}/stream",
        json={
            "command": "submit",
            "text": "Review annotation",
            "workspaceState": _workspace_state(),
            "selections": [],
            "chat_annotations": [annotation],
        },
    )
    assert response.status_code == 200, response.text
    prefix = await _messages(client, source["id"])
    await _run(client, app, source["id"], "Make a later change")
    artifacts_response = await client.get(f"/api/v1/projects/{project_id}/artifacts")
    assert artifacts_response.status_code == 200
    artifact_id = artifacts_response.json()["items"][0]["id"]
    artifact_response = await client.get(
        f"/api/v1/projects/{project_id}/artifacts/{artifact_id}"
    )
    assert artifact_response.status_code == 200
    committed_artifact = artifact_response.json()
    assert committed_artifact["content"] == "Current committed project proof"

    fork = await _fork(client, source["id"], prefix[-1]["id"])
    inherited = await _messages(client, fork["id"])
    assert [message["content"] for message in inherited] == [
        message["content"] for message in prefix
    ]
    assert (
        inherited[2]["chat_annotations"][0]["source_message_id"] == inherited[1]["id"]
    )
    assert citation in inherited[1]["parts"]
    async with session_factory() as session:
        seed_row = await ChatRepository(session).get_message(
            UUID(fork["id"]), UUID(inherited[-1]["id"])
        )
        assert seed_row is not None
        seed_checkpoint_id = seed_row.metadata_json["checkpoint_id"]
    source_delete = await client.delete(
        f"/api/v1/projects/{project_id}/chat/threads/{source['id']}"
    )
    assert source_delete.status_code == 204, source_delete.text
    await close_pdf_chat_agent(app)
    assert opened_savers[0].conn.closed
    assert app.state.pdf_chat_agent is None
    model = ScriptedToolChatModel(
        responses=[
            _call("read_file", {"file_path": "/scratch/work.md"}, "recover-scratch"),
            AIMessage(content="Recovered private working evidence."),
            _call("read_file", {"file_path": "/scratch/work.md"}, "recover-nested"),
            AIMessage(content="Recovered nested evidence."),
        ]
    )
    await start_pdf_chat_agent(app)
    assert len(opened_savers) == 2 and opened_savers[0] is not opened_savers[1]
    reopened_saver = opened_savers[1]
    source_checkpoint_thread = pdf_chat_agent_config(source["id"])["configurable"][
        "thread_id"
    ]
    for table in ("checkpoints", "checkpoint_blobs", "checkpoint_writes"):
        cursor = await reopened_saver.conn.execute(
            sql.SQL("SELECT COUNT(*) AS count FROM {} WHERE thread_id = %s").format(
                sql.Identifier(table)
            ),
            (source_checkpoint_thread,),
        )
        assert (await cursor.fetchone())["count"] == 0
    assert await _messages(client, fork["id"]) == inherited
    seed = await app.state.pdf_chat_agent.aget_state(
        pdf_chat_agent_config(fork["id"], checkpoint_id=seed_checkpoint_id)
    )
    assert seed.next == ()
    assert (
        seed.values["files"]["/scratch/work.md"]["content"]
        == "Private working evidence"
    )
    assert "/notes/proof.md" not in seed.values["files"]
    assert not any(
        message.content == "Later source suffix." for message in seed.values["messages"]
    )
    await _run(client, app, fork["id"], "Recover the evidence")
    recovered = await app.state.pdf_chat_agent.aget_state(
        pdf_chat_agent_config(fork["id"])
    )
    recovered_tool = next(
        message
        for message in recovered.values["messages"]
        if isinstance(message, ToolMessage)
        and message.tool_call_id == "recover-scratch"
    )
    assert "Private working evidence" in recovered_tool.content
    assert "Later private source change" not in recovered_tool.content
    continued = await _messages(client, fork["id"])
    assert continued[:-2] == inherited
    assert (
        await client.get(f"/api/v1/projects/{project_id}/artifacts/{artifact_id}")
    ).json() == committed_artifact

    nested = await _fork(client, fork["id"], continued[-1]["id"])
    delete_fork = await client.delete(
        f"/api/v1/projects/{project_id}/chat/threads/{fork['id']}"
    )
    assert delete_fork.status_code == 204, delete_fork.text
    await _run(client, app, nested["id"], "Recover nested evidence")
    nested_state = await app.state.pdf_chat_agent.aget_state(
        pdf_chat_agent_config(nested["id"])
    )
    nested_tool = next(
        message
        for message in nested_state.values["messages"]
        if isinstance(message, ToolMessage) and message.tool_call_id == "recover-nested"
    )
    assert "Private working evidence" in nested_tool.content
    nested_messages = await _messages(client, nested["id"])
    assert citation in nested_messages[1]["parts"]
    assert (
        nested_messages[2]["chat_annotations"][0]["source_message_id"]
        == nested_messages[1]["id"]
    )
