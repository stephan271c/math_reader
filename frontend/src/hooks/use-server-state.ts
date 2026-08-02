"use client";

import { useCallback, useMemo } from "react";
import {
  queryOptions,
  useInfiniteQuery,
  useQuery,
  useQueryClient,
  type QueryClient,
  type UseQueryOptions,
} from "@tanstack/react-query";

import {
  type DocumentChatAnchorRead,
  type DocumentRead,
  type DocumentStatementCatalogItem,
  type DocumentStatementDetailRead,
  type ProjectRead,
} from "@/lib/api/backend";
import {
  getDocumentStatementDetail,
  listDocumentChatAnchors,
  listDocumentStatementCatalog,
} from "@/lib/api-client/sdk.gen";
import { backendClient, responseData } from "@/lib/api/client";
import {
  getChatThreadForApi,
  listChatThreadMessagesForApi,
  type CanonicalChatHistory,
} from "@/lib/api/chat";
import type { ChatThread, ChatThreadSummary } from "@/lib/chat/types";
import type { CanonicalThreadId } from "@/lib/chat/canonical-thread-id";
import {
  type ProjectThreadPaginationProfile,
  renderedProjectThreadsFromInfiniteData,
} from "@/lib/chat/threads/pagination";
import { queryKeys } from "@/lib/query-keys";
import { findCachedChatThread } from "@/lib/chat/threads/list-cache";
import {
  projectDocumentsQueryOptions,
  projectsQueryOptions,
  projectThreadsInfiniteQueryOptions,
} from "@/lib/workspace/query-options";

const STATEMENT_DETAIL_STALE_TIME_MS = 60_000;

type ServerQueryOptions<TData> = Omit<
  UseQueryOptions<TData, Error, TData, readonly unknown[]>,
  "enabled" | "queryFn" | "queryKey"
> & {
  enabled?: boolean;
};

type ProjectThreadInfiniteOptions = Pick<
  ServerQueryOptions<ChatThreadSummary[]>,
  "enabled"
>;

type ThreadMessagesOptions = ServerQueryOptions<CanonicalChatHistory> &
  Readonly<{
    requiredCanonicalRevision?: () => number;
  }>;

class CanonicalHistoryBelowRequiredRevisionError extends Error {
  constructor(actual: number, required: number) {
    super(
      `Canonical chat history revision ${actual} is below required revision ${required}.`,
    );
    this.name = "CanonicalHistoryBelowRequiredRevisionError";
  }
}

export function newestCanonicalHistory(
  current: CanonicalChatHistory | undefined,
  incoming: CanonicalChatHistory,
  requiredCanonicalRevision = -1,
): CanonicalChatHistory {
  const newest =
    current && current.canonicalRevision > incoming.canonicalRevision
      ? current
      : incoming;
  if (newest.canonicalRevision < requiredCanonicalRevision) {
    throw new CanonicalHistoryBelowRequiredRevisionError(
      newest.canonicalRevision,
      requiredCanonicalRevision,
    );
  }
  return newest;
}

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
    ...projectsQueryOptions(apiUrl),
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
    ...projectDocumentsQueryOptions(apiUrl, projectId),
    enabled: queryEnabled([apiUrl, projectId], options?.enabled),
  });
}

export function useProjectThreadsInfinite(
  apiUrl: string,
  projectId: string,
  profile: ProjectThreadPaginationProfile,
  options?: ProjectThreadInfiniteOptions,
) {
  const enabled = queryEnabled([apiUrl, projectId], options?.enabled);
  const threadsQuery = useInfiniteQuery({
    ...projectThreadsInfiniteQueryOptions(apiUrl, projectId, profile),
    enabled,
  });
  const {
    data,
    error,
    fetchNextPage,
    hasNextPage,
    isFetchingNextPage,
    isLoading,
  } = threadsQuery;

  const loadMore = useCallback(() => {
    if (!enabled || !hasNextPage || isFetchingNextPage) {
      return;
    }
    void fetchNextPage();
  }, [enabled, fetchNextPage, hasNextPage, isFetchingNextPage]);

  const threads = useMemo(
    () => renderedProjectThreadsFromInfiniteData(profile.pagination, data),
    [data, profile.pagination],
  );

  return {
    error,
    hasMore: hasNextPage,
    isFetchingMore: isFetchingNextPage,
    isLoadingInitial: isLoading,
    loadMore,
    profile: profile.key,
    threads,
  };
}

export function useChatThread(
  apiUrl: string,
  threadId: CanonicalThreadId | null,
  options?: ServerQueryOptions<ChatThread>,
) {
  const queryClient = useQueryClient();
  return useQuery<ChatThread, Error>({
    ...options,
    ...(threadId === null
      ? {
          queryKey: ["backend", apiUrl, "threads", null] as const,
          queryFn: () => {
            throw new Error("No canonical chat thread is selected.");
          },
        }
      : chatThreadQueryOptions(apiUrl, threadId)),
    enabled: threadId !== null && queryEnabled([apiUrl], options?.enabled),
    placeholderData: () =>
      threadId === null
        ? undefined
        : findCachedChatThread(queryClient, apiUrl, threadId),
  });
}

export function chatThreadQueryOptions(
  apiUrl: string,
  threadId: CanonicalThreadId,
) {
  return queryOptions<ChatThread, Error, ChatThread, readonly unknown[]>({
    queryKey: queryKeys.chatThread(apiUrl, threadId),
    queryFn: ({ signal }) => getChatThreadForApi(apiUrl, threadId, { signal }),
  });
}

export function fetchChatThreadDetail(
  queryClient: QueryClient,
  apiUrl: string,
  threadId: CanonicalThreadId,
): Promise<ChatThread> {
  return queryClient.fetchQuery(chatThreadQueryOptions(apiUrl, threadId));
}

export function isSelectedThreadQueryAuthoritative(
  result: Pick<
    ReturnType<typeof useChatThread>,
    "isFetchedAfterMount" | "isPlaceholderData"
  >,
): boolean {
  return result.isFetchedAfterMount && !result.isPlaceholderData;
}

export function setChatThreadDetailCache(
  queryClient: QueryClient,
  apiUrl: string,
  thread: ChatThread,
): void {
  queryClient.setQueryData<ChatThread>(
    queryKeys.chatThread(apiUrl, thread.id),
    thread,
  );
}

export function useThreadMessages(
  apiUrl: string,
  threadId: CanonicalThreadId | null,
  options?: ThreadMessagesOptions,
) {
  const queryClient = useQueryClient();
  const { requiredCanonicalRevision, ...queryOptions } = options ?? {};
  const queryKey =
    threadId === null
      ? (["backend", apiUrl, "threads", null, "messages"] as const)
      : queryKeys.threadMessages(apiUrl, threadId);
  return useQuery<CanonicalChatHistory, Error>({
    ...queryOptions,
    queryKey,
    queryFn: async ({ signal }) => {
      if (threadId === null) {
        throw new Error("No canonical chat thread is selected.");
      }
      const history = await listChatThreadMessagesForApi(apiUrl, threadId, {
        signal,
      });
      const current = queryClient.getQueryData<CanonicalChatHistory>(queryKey);
      return newestCanonicalHistory(
        current,
        history,
        requiredCanonicalRevision?.() ?? -1,
      );
    },
    enabled: threadId !== null && queryEnabled([apiUrl], queryOptions.enabled),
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
      responseData(
        listDocumentChatAnchors({
          client: backendClient(apiUrl),
          path: { document_id: documentId },
          signal,
        }),
      ),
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
    ...documentStatementCatalogQueryOptions(apiUrl, documentId),
    enabled: queryEnabled([apiUrl, documentId], options?.enabled),
  });
}

export function documentStatementCatalogQueryOptions(
  apiUrl: string,
  documentId: string,
) {
  return queryOptions<DocumentStatementCatalogItem[], Error>({
    queryKey: queryKeys.documentStatementCatalog(apiUrl, documentId),
    queryFn: ({ signal }) =>
      responseData(
        listDocumentStatementCatalog({
          client: backendClient(apiUrl),
          path: { document_id: documentId },
          signal,
        }),
      ),
  });
}

export function documentStatementDetailQueryOptions(
  apiUrl: string,
  documentId: string,
  statementIndex: number,
) {
  return queryOptions<DocumentStatementDetailRead, Error>({
    queryKey: queryKeys.documentStatementDetail(
      apiUrl,
      documentId,
      statementIndex,
    ),
    queryFn: ({ signal }) =>
      responseData(
        getDocumentStatementDetail({
          client: backendClient(apiUrl),
          path: {
            document_id: documentId,
            statement_index: statementIndex,
          },
          signal,
        }),
      ),
    staleTime: STATEMENT_DETAIL_STALE_TIME_MS,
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
    ...documentStatementDetailQueryOptions(apiUrl, documentId, statementIndex),
    enabled:
      queryEnabled([apiUrl, documentId], options?.enabled) &&
      Number.isInteger(statementIndex) &&
      statementIndex >= 0,
  });
}
