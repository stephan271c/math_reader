"""Populate SQLAlchemy metadata with every app-owned ORM model.

Alembic, startup, and tests import this module for its side effects before
reading ``Base.metadata``; keep model imports explicit so missing tables fail
at import review time instead of during migration generation.
"""

from app.chat.models import ChatMessage, ChatThread, ChatThreadCreationRequest
from app.arxiv.models import ArxivDocumentSource
from app.documents.models import (
    Document,
    DocumentAlignmentPage,
    DocumentArtifact,
    DocumentChatAnchor,
    DocumentStatementExtractionPart,
)
from app.ingestion.models import ExtractionPipelineConfigRecord
from app.llm_registry.models import (
    LlmProvider,
    LlmProviderConnection,
    LlmProviderModel,
    LlmTaskSelection,
)
from app.observability.models import LlmUsageEvent, ObservabilityEvent
from app.projects.models import Project, ProjectDocument
from app.rag.models import DocumentChunk
from app.external_sources.models import (
    ExternalSourceSetting,
    ExternalSourceSyncState,
    ExternalSourceDocument,
    ExternalSourceLinkOccurrence,
    ExternalSourceSearchChunk,
    ExternalSourceSection,
)
from app.statement_index.models import DocumentStatement, DocumentStatementLabel

__all__ = [
    "ChatMessage",
    "ChatThread",
    "ChatThreadCreationRequest",
    "ArxivDocumentSource",
    "Document",
    "DocumentAlignmentPage",
    "DocumentArtifact",
    "DocumentChatAnchor",
    "DocumentChunk",
    "DocumentStatementExtractionPart",
    "ExtractionPipelineConfigRecord",
    "LlmProvider",
    "LlmProviderConnection",
    "LlmProviderModel",
    "LlmTaskSelection",
    "DocumentStatement",
    "DocumentStatementLabel",
    "LlmUsageEvent",
    "ObservabilityEvent",
    "Project",
    "ProjectDocument",
    "ExternalSourceSyncState",
    "ExternalSourceSetting",
    "ExternalSourceDocument",
    "ExternalSourceLinkOccurrence",
    "ExternalSourceSearchChunk",
    "ExternalSourceSection",
]
