"""Compose project application services from the shared runtime dependencies."""

from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_session
from app.chat.runs.mutation import ChatMutationAuthority, get_chat_mutation_authority
from app.chat.runs.retained import RetainedChatRunManager, get_retained_chat_run_manager
from app.projects.lifecycle import ProjectLifecycleService


def get_project_lifecycle_service(
    session: AsyncSession = Depends(get_session),
    authority: ChatMutationAuthority = Depends(get_chat_mutation_authority),
    manager: RetainedChatRunManager = Depends(get_retained_chat_run_manager),
) -> ProjectLifecycleService:
    return ProjectLifecycleService(session, authority, manager)
