from dataclasses import replace
from uuid import uuid4
import xml.etree.ElementTree as ET

import pytest
from pydantic import ValidationError
from sqlalchemy import select

from app.chat.context.chat_annotation_types import (
    ArtifactAnnotation,
    ChatAnnotation,
    chat_annotations_from_storage,
    chat_annotations_to_storage,
    remap_chat_annotation_sources,
)
from app.chat.context.message_metadata_types import human_metadata_from_storage
from app.chat.context.rendering import render_chat_annotations_context
from app.chat.exceptions import ChatAnnotationContextInvalidError
from app.chat.models import ChatMessage
from app.chat.routes import _serialize_public_message
from app.chat.runs.chat_annotation_admission import admit_text_annotations
from app.chat.runs.service import ChatRunService
from app.chat.schemas import ChatStreamSubmitRequest
from app.documents.models import DocumentChatAnchor
from app.projects.artifacts import ProjectArtifactService
from tests.app.chat_request_helpers import (
    chat_run_settings,
    chat_submit_command,
    empty_workspace_state_payload,
)
from tests.app.chat_run_service_helpers import _FakeCheckpointHistory


def artifact_annotation(**changes):
    return ArtifactAnnotation.model_validate(
        {
            "id": "artifact-quote",
            "source_role": "artifact",
            "source_artifact_id": str(uuid4()),
            "source_filename": "notes.md",
            "source_updated_at": "2026-09-11T12:00:00Z",
            "selected_text": "Quoted 🧮 </selected_text> & text",
            "comment": "Explain <this> step",
            "locator": {"body_index": 0, "start": 2, "end": 40},
        }
        | changes
    )


def test_artifact_snapshot_round_trips_and_forks_without_becoming_a_chat_source():
    artifact = artifact_annotation()
    assistant_id, cloned_id = uuid4(), uuid4()
    chat = ChatAnnotation(
        id="chat-quote",
        source_role="assistant",
        source_message_id=assistant_id,
        selected_text="Previous answer",
        locator={"body_index": 0, "start": 0, "end": 15},
    )
    snapshots = (artifact, chat)
    assert (
        chat_annotations_from_storage(chat_annotations_to_storage(snapshots))
        == snapshots
    )
    remapped = remap_chat_annotation_sources(
        snapshots, {assistant_id: cloned_id, artifact.source_artifact_id: uuid4()}
    )
    assert remapped[0] == artifact
    assert remapped[1].source_message_id == cloned_id
    context = ET.fromstring(render_chat_annotations_context(snapshots))
    node = context.find("chat_annotation")
    assert node.attrib["source_artifact_id"] == str(artifact.source_artifact_id)
    assert node.attrib["filename"] == "notes.md"
    assert "source_message_id" not in node.attrib
    assert node.findtext("selected_text") == artifact.selected_text
    assert node.findtext("user_comment") == artifact.comment
    request = ChatStreamSubmitRequest.model_validate(
        {
            "command": "submit",
            "text": "",
            "workspaceState": empty_workspace_state_payload(),
            "chat_annotations": list(snapshots),
        }
    )
    assert tuple(request.chat_annotations) == snapshots


@pytest.mark.parametrize(
    "changes",
    [
        {"locator": {"body_index": 1, "start": 0, "end": 1}},
        {"source_message_id": str(uuid4())},
        {"source_updated_at": "2026-09-11T12:00:00"},
        {"source_artifact_id": "invalid"},
        {"selected_text": " "},
        {"comment": "😀" * 20_001},
    ],
)
def test_artifact_annotation_rejects_invalid_snapshot(changes):
    with pytest.raises(ValidationError):
        artifact_annotation(**changes)


@pytest.mark.parametrize("invalid_source", ["foreign_project", "wrong_filename"])
async def test_artifact_annotation_admission_requires_a_project_owned_file(
    session_factory, app_factory, invalid_source
):
    project_id, thread_id = await app_factory.create_thread()
    other_id, _ = await app_factory.create_thread()
    artifact = await ProjectArtifactService(session_factory).write_file(
        other_id if invalid_source == "foreign_project" else project_id,
        "notes.md",
        "Text",
    )
    annotation = artifact_annotation(
        source_artifact_id=artifact.id,
        source_filename="different.md"
        if invalid_source == "wrong_filename"
        else artifact.filename,
    )
    async with session_factory() as session:
        with pytest.raises(ChatAnnotationContextInvalidError):
            await admit_text_annotations(
                requests=[annotation],
                session=session,
                project_id=project_id,
                thread_id=thread_id,
                latest_message=None,
            )


@pytest.mark.parametrize("source_change", ["overwrite", "delete"])
async def test_artifact_only_first_turn_keeps_captured_version_after_source_change(
    session_factory, app_factory, source_change
):
    project_id, thread_id = await app_factory.create_thread()
    service = ProjectArtifactService(session_factory)
    artifact = await service.write_file(
        project_id, "notes.md", "Original **rendered** quote"
    )
    annotation = artifact_annotation(
        source_artifact_id=artifact.id,
        source_updated_at=artifact.updated_at,
        selected_text="Original rendered quote",
    )
    if source_change == "delete":
        await service.delete(project_id, artifact.id)
        # A replacement at the same filename must not inherit the old quotation.
        replacement = await service.write_file(project_id, "notes.md", "New content")
        assert replacement.id != artifact.id
    else:
        await service.write_file(project_id, "notes.md", "New content")
    async with session_factory() as session:
        prepared = await ChatRunService(
            session, _FakeCheckpointHistory(), settings=chat_run_settings()
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=replace(
                chat_submit_command(message=""), chat_annotations=(annotation,)
            ),
        )
        await session.commit()
        message = await session.get(ChatMessage, prepared.human_message_id)
        assert human_metadata_from_storage(message.metadata_json).chat_annotations == (
            annotation,
        )
        assert _serialize_public_message(message).model_dump(mode="json")[
            "chat_annotations"
        ] == [annotation.model_dump(mode="json")]
        assert (
            await session.scalar(
                select(DocumentChatAnchor).where(
                    DocumentChatAnchor.thread_id == thread_id
                )
            )
            is None
        )
    assert prepared.agent_input["messages"][-1].content == ""
    context = prepared.agent_input["messages"][-2].content
    assert annotation.selected_text in context
    assert str(artifact.id) in context
    assert "New content" not in context
