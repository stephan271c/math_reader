"""Import all ORM models so SQLAlchemy metadata is populated."""

from app.chat.models import ChatMessage, ChatThread
from app.documents.models import (
    Document,
    DocumentAlignmentPage,
    DocumentArtifact,
    DocumentChatAnchor,
)
from app.projects.models import Project, ProjectDocument
from app.rag.models import DocumentChunk

__all__ = [
    "ChatMessage",
    "ChatThread",
    "Document",
    "DocumentAlignmentPage",
    "DocumentArtifact",
    "DocumentChatAnchor",
    "DocumentChunk",
    "Project",
    "ProjectDocument",
]
