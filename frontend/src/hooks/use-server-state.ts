"use client";

import { useQuery, type UseQueryOptions } from "@tanstack/react-query";

import {
  getDocumentStatementDetail,
  listDocumentChatAnchors,
  listDocumentStatementCatalog,
  listProjectDocuments,
  listProjects,
  type DocumentChatAnchorRead,
  type DocumentRead,
  type DocumentStatementCatalogItem,
  type DocumentStatementDetailRead,
  type ProjectRead,
} from "@/lib/backend-api";
import {
  listChatThreadMessagesForApi,
  listProjectChatThreadsForApi,
} from "@/lib/chat-api";
import type { ChatThread, PdfChatMessage } from "@/lib/chat-types";
import { queryKeys } from "@/lib/query-keys";

type ServerQueryOptions<TData> = Omit<
  UseQueryOptions<TData, Error, TData, readonly unknown[]>,
  "enabled" | "queryFn" | "queryKey"
> & {
  enabled?: boolean;
};

function queryEnabled(
  requiredValues: string[],
  optionsEnabled: boolean | undefined,
): boolean {
  return requiredValues.every(Boolean) && optionsEnabled !== false;
}

export function useProjects(
  apiUrl: string,
  options?: ServerQueryOptions<ProjectRead[]>,
) {
  return useQuery<ProjectRead[], Error>({
    ...options,
    queryKey: queryKeys.projects(apiUrl),
    queryFn: ({ signal }) => listProjects(apiUrl, { signal }),
    enabled: queryEnabled([apiUrl], options?.enabled),
  });
}

export function useProjectDocuments(
  apiUrl: string,
  projectId: string,
  options?: ServerQueryOptions<DocumentRead[]>,
) {
  return useQuery<DocumentRead[], Error>({
    ...options,
    queryKey: queryKeys.projectDocuments(apiUrl, projectId),
    queryFn: ({ signal }) => listProjectDocuments(apiUrl, projectId, { signal }),
    enabled: queryEnabled([apiUrl, projectId], options?.enabled),
  });
}

export function useProjectThreads(
  apiUrl: string,
  projectId: string,
  options?: ServerQueryOptions<ChatThread[]>,
) {
  return useQuery<ChatThread[], Error>({
    ...options,
    queryKey: queryKeys.projectThreads(apiUrl, projectId),
    queryFn: ({ signal }) =>
      listProjectChatThreadsForApi(apiUrl, projectId, { signal }),
    enabled: queryEnabled([apiUrl, projectId], options?.enabled),
  });
}

export function useThreadMessages(
  apiUrl: string,
  threadId: string,
  options?: ServerQueryOptions<PdfChatMessage[]>,
) {
  return useQuery<PdfChatMessage[], Error>({
    ...options,
    queryKey: queryKeys.threadMessages(apiUrl, threadId),
    queryFn: ({ signal }) =>
      listChatThreadMessagesForApi(apiUrl, threadId, { signal }),
    enabled: queryEnabled([apiUrl, threadId], options?.enabled),
  });
}

export function useDocumentChatAnchors(
  apiUrl: string,
  documentId: string,
  options?: ServerQueryOptions<DocumentChatAnchorRead[]>,
) {
  return useQuery<DocumentChatAnchorRead[], Error>({
    ...options,
    queryKey: queryKeys.documentChatAnchors(apiUrl, documentId),
    queryFn: ({ signal }) =>
      listDocumentChatAnchors(apiUrl, documentId, { signal }),
    enabled: queryEnabled([apiUrl, documentId], options?.enabled),
  });
}

export function useDocumentStatementCatalog(
  apiUrl: string,
  documentId: string,
  options?: ServerQueryOptions<DocumentStatementCatalogItem[]>,
) {
  return useQuery<DocumentStatementCatalogItem[], Error>({
    ...options,
    queryKey: queryKeys.documentStatementCatalog(apiUrl, documentId),
    queryFn: ({ signal }) =>
      listDocumentStatementCatalog(apiUrl, documentId, { signal }),
    enabled: queryEnabled([apiUrl, documentId], options?.enabled),
  });
}

export function useDocumentStatementDetail(
  apiUrl: string,
  documentId: string,
  statementIndex: number,
  options?: ServerQueryOptions<DocumentStatementDetailRead>,
) {
  return useQuery<DocumentStatementDetailRead, Error>({
    ...options,
    queryKey: queryKeys.documentStatementDetail(
      apiUrl,
      documentId,
      statementIndex,
    ),
    queryFn: ({ signal }) =>
      getDocumentStatementDetail(apiUrl, documentId, statementIndex, {
        signal,
      }),
    enabled:
      queryEnabled([apiUrl, documentId], options?.enabled) &&
      Number.isInteger(statementIndex) &&
      statementIndex >= 0,
  });
}
