from uuid import UUID, uuid4

from sqlalchemy import select

from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage, ChatThread
from app.documents.enums import DocumentStatus
from app.documents.models import Document
from app.projects.models import Project, ProjectDocument
from tests.app.chat_message_test_support import synthetic_chat_message_storage_fields


async def test_app_owned_uuid_columns_round_trip_as_uuids(session_factory) -> None:
    async with session_factory() as session:
        project = Project(name="UUID ORM contract")
        document = Document(
            title="UUID contract.pdf",
            original_filename="uuid-contract.pdf",
            status=DocumentStatus.uploaded,
        )
        session.add_all([project, document])
        await session.flush()
        await session.refresh(project)

        assert isinstance(project.id, UUID)
        assert isinstance(document.id, UUID)

        project_id = project.id
        document_id = document.id
        session.add(
            ProjectDocument(
                project_id=project_id,
                original_filename=select(Document.original_filename)
                .where(Document.id == document_id)
                .scalar_subquery(),
                document_id=document_id,
            )
        )
        thread = ChatThread(project_id=project_id, title="UUID contract")
        session.add(thread)
        await session.flush()

        human_id = uuid4()
        human = ChatMessage(
            id=human_id,
            thread_id=thread.id,
            role=ChatMessageRole.human,
            **synthetic_chat_message_storage_fields(
                message_id=human_id,
                role=ChatMessageRole.human,
                content="Question",
            ),
        )
        session.add(human)
        await session.flush()

        assistant_id = uuid4()
        assistant = ChatMessage(
            id=assistant_id,
            thread_id=thread.id,
            role=ChatMessageRole.ai,
            **synthetic_chat_message_storage_fields(
                message_id=assistant_id,
                role=ChatMessageRole.ai,
                content="Answer",
            ),
        )
        session.add(assistant)
        await session.flush()

        await session.commit()

    async with session_factory() as session:
        membership = await session.get(
            ProjectDocument,
            {"project_id": project_id, "document_id": document_id},
        )
        assert membership is not None
        assert isinstance(membership.project_id, UUID)
        assert isinstance(membership.document_id, UUID)

        reloaded_human = await session.get(ChatMessage, human_id)
        assert reloaded_human is not None
        assert isinstance(reloaded_human.id, UUID)

        reloaded_assistant = await session.get(ChatMessage, assistant_id)
        assert reloaded_assistant is not None
        assert isinstance(reloaded_assistant.id, UUID)

        scalar_document_ids = list(
            await session.scalars(
                select(ProjectDocument.document_id).where(
                    ProjectDocument.project_id == project_id
                )
            )
        )
        assert scalar_document_ids == [document_id]
        assert all(isinstance(value, UUID) for value in scalar_document_ids)
