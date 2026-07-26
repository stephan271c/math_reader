import type { CanonicalThreadId } from "@/lib/chat/canonical-thread-id";

export const queryKeys = {
  ocrSettings: (apiUrl: string) =>
    ["backend", apiUrl, "settings", "ocr"] as const,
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
  chatThread: (apiUrl: string, threadId: CanonicalThreadId) =>
    ["backend", apiUrl, "threads", threadId] as const,
  threadMessages: (apiUrl: string, threadId: CanonicalThreadId) =>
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
  ocrSettings: (apiUrl: string) =>
    ["backend", apiUrl, "settings", "ocr", "update"] as const,
  documentProcessingRetry: (apiUrl: string) =>
    ["backend", apiUrl, "documents", "processing-retry"] as const,
  importArxivDocument: (apiUrl: string) =>
    ["backend", apiUrl, "projects", "documents", "arxiv-import"] as const,
  uploadDocument: (apiUrl: string) =>
    ["backend", apiUrl, "projects", "documents", "upload"] as const,
};
