import type { CanonicalThreadId } from "@/lib/chat/canonical-thread-id";

export const queryKeys = {
  llmProviders: (apiUrl: string) =>
    ["backend", apiUrl, "llm", "providers"] as const,
  llmConnection: (apiUrl: string, providerSlug: string) =>
    [...queryKeys.llmProviders(apiUrl), providerSlug, "connection"] as const,
  llmModels: (apiUrl: string, providerSlug: string) =>
    [...queryKeys.llmProviders(apiUrl), providerSlug, "models"] as const,
  llmTaskSelections: (apiUrl: string) =>
    ["backend", apiUrl, "llm", "task-selections"] as const,
  llmChatModelCatalog: (apiUrl: string) =>
    ["backend", apiUrl, "llm", "chat-model-catalog"] as const,
  extractionSettings: (apiUrl: string) =>
    ["backend", apiUrl, "settings", "extraction"] as const,
  ocrSettings: (apiUrl: string) =>
    ["backend", apiUrl, "settings", "ocr"] as const,
  vectorEmbeddingSettings: (apiUrl: string) =>
    ["backend", apiUrl, "settings", "vector-embeddings"] as const,
  externalSourceSettings: (apiUrl: string) =>
    ["backend", apiUrl, "settings", "external-sources"] as const,
  projects: (apiUrl: string) => ["backend", apiUrl, "projects"] as const,
  projectDocuments: (apiUrl: string, projectId: string) =>
    ["backend", apiUrl, "projects", projectId, "documents"] as const,
  projectDocumentsPagination: (apiUrl: string, projectId: string) =>
    [...queryKeys.projectDocuments(apiUrl, projectId), "pagination"] as const,
  projectDocumentStatuses: (
    apiUrl: string,
    projectId: string,
    documentIds: readonly string[],
  ) =>
    [
      ...queryKeys.projectDocuments(apiUrl, projectId),
      "statuses",
      ...documentIds,
    ] as const,
  projectDocumentSummaries: (
    apiUrl: string,
    projectId: string,
    documentIds: readonly string[],
  ) =>
    [
      ...queryKeys.projectDocuments(apiUrl, projectId),
      "summaries",
      ...documentIds,
    ] as const,
  projectDocumentHydrationIds: (apiUrl: string, projectId: string) =>
    [
      ...queryKeys.projectDocuments(apiUrl, projectId),
      "hydration-only-ids",
    ] as const,
  projectThreadsRoot: (apiUrl: string, projectId: string) =>
    ["backend", apiUrl, "projects", projectId, "threads"] as const,
  projectThreads: (apiUrl: string, projectId: string) =>
    queryKeys.projectThreadsRoot(apiUrl, projectId),
  // `profile` is a stable pagination cache contract, not display copy.
  projectThreadsInfinite: (
    apiUrl: string,
    projectId: string,
    profile: string,
  ) =>
    [
      ...queryKeys.projectThreadsRoot(apiUrl, projectId),
      "infinite",
      profile,
    ] as const,
  chatThread: (apiUrl: string, threadId: CanonicalThreadId) =>
    ["backend", apiUrl, "threads", threadId] as const,
  threadMessages: (apiUrl: string, threadId: CanonicalThreadId) =>
    ["backend", apiUrl, "threads", threadId, "messages"] as const,
  documentChatAnchorsRoot: (apiUrl: string) =>
    ["backend", apiUrl, "document-chat-anchors"] as const,
  documentChatAnchorsForDocument: (apiUrl: string, documentId: string) =>
    [...queryKeys.documentChatAnchorsRoot(apiUrl), documentId] as const,
  documentChatAnchors: (
    apiUrl: string,
    documentId: string,
    pageStart: number,
    pageEnd: number,
  ) =>
    [
      ...queryKeys.documentChatAnchorsForDocument(apiUrl, documentId),
      "pages",
      pageStart,
      pageEnd,
    ] as const,
  threadSelectionHighlightsRoot: (
    apiUrl: string,
    projectId: string,
    threadId: CanonicalThreadId,
  ) =>
    [
      "backend",
      apiUrl,
      "projects",
      projectId,
      "threads",
      threadId,
      "selection-highlights",
    ] as const,
  threadSelectionHighlightsForDocument: (
    apiUrl: string,
    projectId: string,
    threadId: CanonicalThreadId,
    documentId: string,
  ) =>
    [
      ...queryKeys.threadSelectionHighlightsRoot(apiUrl, projectId, threadId),
      documentId,
    ] as const,
  threadSelectionHighlights: (
    apiUrl: string,
    projectId: string,
    threadId: CanonicalThreadId,
    documentId: string,
    pageStart: number,
    pageEnd: number,
  ) =>
    [
      ...queryKeys.threadSelectionHighlightsForDocument(
        apiUrl,
        projectId,
        threadId,
        documentId,
      ),
      "pages",
      pageStart,
      pageEnd,
    ] as const,
  documentStatementCitationTargetsRoot: (apiUrl: string, documentId: string) =>
    [
      "backend",
      apiUrl,
      "documents",
      documentId,
      "statement-citation-targets",
    ] as const,
  documentStatementCitationTarget: (
    apiUrl: string,
    documentId: string,
    statementIndex: number,
  ) =>
    [
      ...queryKeys.documentStatementCitationTargetsRoot(apiUrl, documentId),
      statementIndex,
    ] as const,
};

export const mutationKeys = {
  llmConnection: (apiUrl: string) =>
    ["backend", apiUrl, "llm", "connection-mutation"] as const,
  llmModelCatalog: (apiUrl: string) =>
    ["backend", apiUrl, "llm", "model-catalog-mutation"] as const,
  llmTaskSelection: (apiUrl: string) =>
    ["backend", apiUrl, "llm", "task-selection-update"] as const,
  ocrSettings: (apiUrl: string) =>
    ["backend", apiUrl, "settings", "ocr", "update"] as const,
  vectorEmbeddingSettings: (apiUrl: string) =>
    ["backend", apiUrl, "settings", "vector-embeddings", "update"] as const,
  externalSourceSettings: (apiUrl: string) =>
    ["backend", apiUrl, "settings", "external-sources", "update"] as const,
  externalSourceSetting: (apiUrl: string, source: string) =>
    [...mutationKeys.externalSourceSettings(apiUrl), source] as const,
  documentProcessingRetry: (apiUrl: string) =>
    ["backend", apiUrl, "documents", "processing-retry"] as const,
  importArxivDocument: (apiUrl: string) =>
    ["backend", apiUrl, "projects", "documents", "arxiv-import"] as const,
  uploadDocument: (apiUrl: string) =>
    ["backend", apiUrl, "projects", "documents", "upload"] as const,
  removeProjectDocument: (apiUrl: string) =>
    ["backend", apiUrl, "projects", "documents", "remove"] as const,
};
