"""Import all ORM models so SQLAlchemy metadata is populated."""

from app.chat.models import ChatMessage, ChatThread
from app.documents.models import Document, DocumentArtifact, DocumentChatAnchor
from app.projects.models import Project, ProjectDocument
from app.rag.models import DocumentChunk

__all__ = [
    "ChatMessage",
    "ChatThread",
    "Document",
    "DocumentArtifact",
    "DocumentChatAnchor",
    "DocumentChunk",
    "Project",
    "ProjectDocument",
]
