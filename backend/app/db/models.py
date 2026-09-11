"""Populate SQLAlchemy metadata with every app-owned ORM model.

Alembic, startup, and tests import this module for its side effects before
reading ``Base.metadata``; keep model imports explicit so missing tables fail
at import review time instead of during migration generation.
"""

from app.chat.models import ChatMessage, ChatThread, ChatThreadCreationRequest
from app.arxiv.models import (
    ArxivDocumentSource,
    ArxivReadSnapshot,
    ArxivReadSnapshotChatReference,
)
from app.documents.models import (
    Document,
    DocumentAlignmentPage,
    DocumentArtifact,
    DocumentSearchMetadata,
    DocumentChatAnchor,
    DocumentStatementExtractionCheckpoint,
    DocumentTexSourceCheckpoint,
)
from app.llm_registry.models import (
    LlmModelContextPreference,
    LlmProvider,
    LlmProviderConnection,
    LlmProviderModel,
    LlmTaskSelection,
)
from app.projects.models import Project, ProjectDocument, ProjectMarkdownArtifact
from app.rag.models import DocumentChunk
from app.external_sources.models import (
    ExternalSourceCatalogIdentity,
    ExternalSourceSetting,
    ExternalSourceSyncState,
    ExternalSourceDocument,
    ExternalSourceNlabAlias,
    ExternalSourceReferenceEdge,
    ExternalSourceSearchChunk,
    ExternalSourceSection,
    ExternalSourceResolutionDependency,
    ExternalSourceProjectionGeneration,
    ExternalSourceProjectionStale,
)
from app.statement_index.models import (
    DocumentStatement,
    DocumentStatementEdge,
    DocumentStatementLabel,
)

__all__ = [
    "ChatMessage",
    "ChatThread",
    "ChatThreadCreationRequest",
    "ArxivDocumentSource",
    "ArxivReadSnapshot",
    "ArxivReadSnapshotChatReference",
    "Document",
    "DocumentAlignmentPage",
    "DocumentArtifact",
    "DocumentSearchMetadata",
    "DocumentChatAnchor",
    "DocumentChunk",
    "DocumentStatementExtractionCheckpoint",
    "DocumentTexSourceCheckpoint",
    "LlmProvider",
    "LlmModelContextPreference",
    "LlmProviderConnection",
    "LlmProviderModel",
    "LlmTaskSelection",
    "DocumentStatement",
    "DocumentStatementEdge",
    "DocumentStatementLabel",
    "Project",
    "ProjectDocument",
    "ProjectMarkdownArtifact",
    "ExternalSourceSyncState",
    "ExternalSourceSetting",
    "ExternalSourceDocument",
    "ExternalSourceNlabAlias",
    "ExternalSourceReferenceEdge",
    "ExternalSourceSearchChunk",
    "ExternalSourceSection",
    "ExternalSourceCatalogIdentity",
    "ExternalSourceResolutionDependency",
    "ExternalSourceProjectionGeneration",
    "ExternalSourceProjectionStale",
]
