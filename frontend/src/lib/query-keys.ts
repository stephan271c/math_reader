export const queryKeys = {
  projects: (apiUrl: string) => ["backend", apiUrl, "projects"] as const,
  projectDocuments: (apiUrl: string, projectId: string) =>
    ["backend", apiUrl, "projects", projectId, "documents"] as const,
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
  chatThread: (apiUrl: string, threadId: string) =>
    ["backend", apiUrl, "threads", threadId] as const,
  threadMessages: (apiUrl: string, threadId: string) =>
    ["backend", apiUrl, "threads", threadId, "messages"] as const,
  documentChatAnchorsRoot: (apiUrl: string) =>
    ["backend", apiUrl, "document-chat-anchors"] as const,
  documentChatAnchors: (apiUrl: string, documentId: string) =>
    [...queryKeys.documentChatAnchorsRoot(apiUrl), documentId] as const,
  documentStatementCatalogRoot: (apiUrl: string) =>
    ["backend", apiUrl, "document-statement-catalog"] as const,
  documentStatementCatalog: (apiUrl: string, documentId: string) =>
    [...queryKeys.documentStatementCatalogRoot(apiUrl), documentId] as const,
  documentStatementDetailsRoot: (apiUrl: string, documentId: string) =>
    ["backend", apiUrl, "documents", documentId, "statements"] as const,
  documentStatementDetail: (
    apiUrl: string,
    documentId: string,
    statementIndex: number,
  ) =>
    [
      ...queryKeys.documentStatementDetailsRoot(apiUrl, documentId),
      statementIndex,
    ] as const,
};

export const mutationKeys = {
  documentProcessingRetry: (apiUrl: string) =>
    ["backend", apiUrl, "documents", "processing-retry"] as const,
  uploadDocument: (apiUrl: string) =>
    ["backend", apiUrl, "projects", "documents", "upload"] as const,
  updateChatThreadWorkspaceState: (apiUrl: string, threadId: string) =>
    [
      "backend",
      apiUrl,
      "threads",
      threadId,
      "workspace-state",
      "update",
    ] as const,
};
