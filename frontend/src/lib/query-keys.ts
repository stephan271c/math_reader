export const queryKeys = {
  projects: (apiUrl: string) => ["backend", apiUrl, "projects"] as const,
  projectDocuments: (apiUrl: string, projectId: string) =>
    ["backend", apiUrl, "projects", projectId, "documents"] as const,
  projectThreads: (apiUrl: string, projectId: string) =>
    ["backend", apiUrl, "projects", projectId, "threads"] as const,
  threadMessages: (apiUrl: string, threadId: string) =>
    ["backend", apiUrl, "threads", threadId, "messages"] as const,
  documentChatAnchors: (apiUrl: string, documentId: string) =>
    ["backend", apiUrl, "documents", documentId, "chat-anchors"] as const,
  documentStatementCatalog: (apiUrl: string, documentId: string) =>
    ["backend", apiUrl, "documents", documentId, "statements"] as const,
  documentStatementDetail: (
    apiUrl: string,
    documentId: string,
    statementIndex: number,
  ) =>
    [
      "backend",
      apiUrl,
      "documents",
      documentId,
      "statements",
      statementIndex,
    ] as const,
};
