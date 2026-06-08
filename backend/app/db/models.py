"""Import all ORM models so SQLAlchemy metadata is populated."""

from app.chat.models import ChatMessage, ChatThread
from app.documents.models import (
    Document,
    DocumentAlignmentPage,
    DocumentArtifact,
    DocumentChatAnchor,
    DocumentStatementExtractionPart,
)
from app.ingestion.models import ExtractionPipelineConfigRecord
from app.observability.models import LlmUsageEvent, ObservabilityEvent
from app.projects.models import Project, ProjectDocument
from app.rag.models import DocumentChunk
from app.statement_index.models import DocumentStatement, DocumentStatementLabel

__all__ = [
    "ChatMessage",
    "ChatThread",
    "Document",
    "DocumentAlignmentPage",
    "DocumentArtifact",
    "DocumentChatAnchor",
    "DocumentChunk",
    "DocumentStatementExtractionPart",
    "ExtractionPipelineConfigRecord",
    "DocumentStatement",
    "DocumentStatementLabel",
    "LlmUsageEvent",
    "ObservabilityEvent",
    "Project",
    "ProjectDocument",
]
