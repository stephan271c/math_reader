from uuid import UUID

from sqlalchemy import select

from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage, ChatThread
from app.documents.enums import DocumentStatus
from app.documents.models import Document
from app.projects.models import Project, ProjectDocument


async def test_app_owned_uuid_columns_round_trip_as_uuids(session_factory) -> None:
    async with session_factory() as session:
        project = Project(name="UUID ORM contract")
        document = Document(
            title="UUID contract.pdf",
            original_filename="uuid-contract.pdf",
            file_size=1,
            checksum_sha256="a" * 64,
            status=DocumentStatus.uploaded,
        )
        session.add_all([project, document])
        await session.flush()
        await session.refresh(project)

        assert isinstance(project.id, UUID)
        assert isinstance(document.id, UUID)

        project_id = project.id
        document_id = document.id
        session.add(ProjectDocument(project_id=project_id, document_id=document_id))
        thread = ChatThread(project_id=project_id, title="UUID contract")
        session.add(thread)
        await session.flush()

        human = ChatMessage(
            thread_id=thread.id,
            role=ChatMessageRole.human,
            content="Question",
        )
        session.add(human)
        await session.flush()

        generated_context = ChatMessage(
            thread_id=thread.id,
            role=ChatMessageRole.context,
            content="Context",
            context_human_message_id=human.id,
        )
        assistant = ChatMessage(
            thread_id=thread.id,
            role=ChatMessageRole.ai,
            content="Answer",
        )
        session.add_all([generated_context, assistant])
        await session.flush()

        generated_context_id = generated_context.id
        assistant_id = assistant.id
        human_id = human.id
        await session.commit()

    async with session_factory() as session:
        membership = await session.get(
            ProjectDocument,
            {"project_id": project_id, "document_id": document_id},
        )
        assert membership is not None
        assert isinstance(membership.project_id, UUID)
        assert isinstance(membership.document_id, UUID)

        reloaded_context = await session.get(ChatMessage, generated_context_id)
        assert reloaded_context is not None
        assert reloaded_context.context_human_message_id == human_id
        assert isinstance(reloaded_context.context_human_message_id, UUID)

        reloaded_assistant = await session.get(ChatMessage, assistant_id)
        assert reloaded_assistant is not None
        assert reloaded_assistant.context_human_message_id is None

        scalar_document_ids = list(
            await session.scalars(
                select(ProjectDocument.document_id).where(
                    ProjectDocument.project_id == project_id
                )
            )
        )
        assert scalar_document_ids == [document_id]
        assert all(isinstance(value, UUID) for value in scalar_document_ids)
