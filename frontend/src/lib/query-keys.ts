import type { CanonicalThreadId } from "@/lib/chat/canonical-thread-id";

export const queryKeys = {
  llmProviders: () => ["backend", "llm", "providers"] as const,
  llmConnection: (providerSlug: string) =>
    [...queryKeys.llmProviders(), providerSlug, "connection"] as const,
  llmModels: (providerSlug: string) =>
    [...queryKeys.llmProviders(), providerSlug, "models"] as const,
  llmProviderCatalog: (providerSlug: string, search: string, offset: number) =>
    [...queryKeys.llmModels(providerSlug), { search, offset }] as const,
  llmRouteOptions: () => ["backend", "llm", "route-options"] as const,
  llmModelContext: (providerSlug: string, remoteModelId: string) =>
    [
      ...queryKeys.llmProviders(),
      providerSlug,
      "model-context",
      remoteModelId,
    ] as const,
  llmTaskSelections: () => ["backend", "llm", "task-selections"] as const,
  llmChatModelCatalog: () => ["backend", "llm", "chat-model-catalog"] as const,
  extractionSettings: () => ["backend", "settings", "extraction"] as const,
  ocrSettings: () => ["backend", "settings", "ocr"] as const,
  vectorEmbeddingSettings: () =>
    ["backend", "settings", "vector-embeddings"] as const,
  externalSourceSettings: () =>
    ["backend", "settings", "external-sources"] as const,
  projects: () => ["backend", "projects"] as const,
  projectDocuments: (projectId: string) =>
    ["backend", "projects", projectId, "documents"] as const,
  projectArtifacts: (projectId: string) =>
    ["backend", "projects", projectId, "artifacts"] as const,
  projectArtifact: (projectId: string, artifactId: string) =>
    [...queryKeys.projectArtifacts(projectId), artifactId] as const,
  projectDocumentsPagination: (projectId: string) =>
    [...queryKeys.projectDocuments(projectId), "pagination"] as const,
  projectDocumentStatuses: (
    projectId: string,
    documentIds: readonly string[],
  ) =>
    [
      ...queryKeys.projectDocuments(projectId),
      "statuses",
      ...documentIds,
    ] as const,
  projectDocumentSummaries: (
    projectId: string,
    documentIds: readonly string[],
  ) =>
    [
      ...queryKeys.projectDocuments(projectId),
      "summaries",
      ...documentIds,
    ] as const,
  projectDocumentHydrationIds: (projectId: string) =>
    [...queryKeys.projectDocuments(projectId), "hydration-only-ids"] as const,
  projectThreadsRoot: (projectId: string) =>
    ["backend", "projects", projectId, "threads"] as const,
  projectThreads: (projectId: string) =>
    queryKeys.projectThreadsRoot(projectId),
  // `profile` is a stable pagination cache contract, not display copy.
  projectThreadsInfinite: (projectId: string, profile: string) =>
    [...queryKeys.projectThreadsRoot(projectId), "infinite", profile] as const,
  chatThread: (threadId: CanonicalThreadId) =>
    ["backend", "threads", threadId] as const,
  threadMessages: (threadId: CanonicalThreadId) =>
    ["backend", "threads", threadId, "messages"] as const,
  threadContexts: () => ["backend", "threads", "context"] as const,
  threadContext: (
    threadId: CanonicalThreadId,
    canonicalRevision: number,
    providerSlug: string,
    remoteModelId: string,
  ) =>
    [
      ...queryKeys.threadContexts(),
      threadId,
      canonicalRevision,
      providerSlug,
      remoteModelId,
    ] as const,
  documentChatAnchorsRoot: () => ["backend", "document-chat-anchors"] as const,
  documentChatAnchorsForDocument: (documentId: string) =>
    [...queryKeys.documentChatAnchorsRoot(), documentId] as const,
  documentChatAnchors: (
    documentId: string,
    pageStart: number,
    pageEnd: number,
  ) =>
    [
      ...queryKeys.documentChatAnchorsForDocument(documentId),
      "pages",
      pageStart,
      pageEnd,
    ] as const,
  threadSelectionHighlightsRoot: (
    projectId: string,
    threadId: CanonicalThreadId,
  ) =>
    [
      "backend",
      "projects",
      projectId,
      "threads",
      threadId,
      "selection-highlights",
    ] as const,
  threadSelectionHighlightsForDocument: (
    projectId: string,
    threadId: CanonicalThreadId,
    documentId: string,
  ) =>
    [
      ...queryKeys.threadSelectionHighlightsRoot(projectId, threadId),
      documentId,
    ] as const,
  threadSelectionHighlights: (
    projectId: string,
    threadId: CanonicalThreadId,
    documentId: string,
    pageStart: number,
    pageEnd: number,
  ) =>
    [
      ...queryKeys.threadSelectionHighlightsForDocument(
        projectId,
        threadId,
        documentId,
      ),
      "pages",
      pageStart,
      pageEnd,
    ] as const,
  documentStatementCitationTargetsRoot: (documentId: string) =>
    ["backend", "documents", documentId, "statement-citation-targets"] as const,
  documentStatementCitationTarget: (
    documentId: string,
    statementIndex: number,
  ) =>
    [
      ...queryKeys.documentStatementCitationTargetsRoot(documentId),
      statementIndex,
    ] as const,
};

export const mutationKeys = {
  llmConnection: () => ["backend", "llm", "connection-mutation"] as const,
  llmModelCatalog: () => ["backend", "llm", "model-catalog-mutation"] as const,
  llmTaskSelection: () => ["backend", "llm", "task-selection-update"] as const,
  ocrSettings: () => ["backend", "settings", "ocr", "update"] as const,
  vectorEmbeddingSettings: () =>
    ["backend", "settings", "vector-embeddings", "update"] as const,
  externalSourceSettings: () =>
    ["backend", "settings", "external-sources", "update"] as const,
  externalSourceSetting: (source: string) =>
    [...mutationKeys.externalSourceSettings(), source] as const,
  documentProcessingRetry: () =>
    ["backend", "documents", "processing-retry"] as const,
  importArxivDocument: () =>
    ["backend", "projects", "documents", "arxiv-import"] as const,
  uploadDocument: () => ["backend", "projects", "documents", "upload"] as const,
  removeProjectDocument: () =>
    ["backend", "projects", "documents", "remove"] as const,
  updateProjectArtifact: () =>
    ["backend", "projects", "artifacts", "update"] as const,
  deleteProjectArtifact: () =>
    ["backend", "projects", "artifacts", "delete"] as const,
};
