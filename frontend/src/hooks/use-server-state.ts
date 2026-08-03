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
  type ProjectRead,
} from "@/lib/api/backend";
import {
  getDocumentStatementCitationTarget,
  listDocumentChatAnchors,
} from "@/lib/api-client/sdk.gen";
import type { DocumentStatementCitationTargetRead } from "@/lib/api-client/types.gen";
import { backendClient } from "@/lib/api/client";
import {
  getChatThreadHistoryPageForApi,
  getChatThreadHistorySyncForApi,
  getChatThreadForApi,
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
  applyCanonicalHistorySync,
  canonicalHistoryFromPage,
  newestCanonicalHistory,
  prependCanonicalHistoryPage,
  type CanonicalChatHistory,
} from "@/lib/chat/threads/history-cache";
import {
  projectDocumentsQueryOptions,
  projectsQueryOptions,
  projectThreadsInfiniteQueryOptions,
} from "@/lib/workspace/query-options";

const STATEMENT_CITATION_TARGET_STALE_TIME_MS = 60_000;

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

export { newestCanonicalHistory } from "@/lib/chat/threads/history-cache";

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
      const history = canonicalHistoryFromPage(
        await getChatThreadHistoryPageForApi(apiUrl, threadId, { signal }),
      );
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

export async function synchronizeChatThreadMessages(
  queryClient: QueryClient,
  apiUrl: string,
  threadId: CanonicalThreadId,
  afterRevision: number,
  signal?: AbortSignal,
): Promise<CanonicalChatHistory> {
  const key = queryKeys.threadMessages(apiUrl, threadId);
  const incoming = await getChatThreadHistorySyncForApi(
    apiUrl,
    threadId,
    afterRevision,
    { signal },
  );
  let applied: CanonicalChatHistory | undefined;
  queryClient.setQueryData<CanonicalChatHistory>(key, (current) => {
    if (!current) return current;
    applied = applyCanonicalHistorySync(current, incoming);
    return applied;
  });
  if (!applied) {
    throw new Error("Canonical chat history cache is not hydrated.");
  }
  return applied;
}

export async function loadOlderChatThreadMessages(
  queryClient: QueryClient,
  apiUrl: string,
  threadId: CanonicalThreadId,
  signal?: AbortSignal,
): Promise<CanonicalChatHistory> {
  const key = queryKeys.threadMessages(apiUrl, threadId);
  const current = queryClient.getQueryData<CanonicalChatHistory>(key);
  const cursor = current?.olderCursor;
  if (!current || !cursor) {
    if (current) return current;
    throw new Error("Canonical chat history cache is not hydrated.");
  }
  const page = await getChatThreadHistoryPageForApi(apiUrl, threadId, {
    before: cursor,
    signal,
  });
  let applied: CanonicalChatHistory | undefined;
  queryClient.setQueryData<CanonicalChatHistory>(key, (latest) => {
    if (!latest) return latest;
    applied = prependCanonicalHistoryPage(latest, page, cursor);
    return applied;
  });
  if (!applied) {
    throw new Error("Canonical chat history cache is not hydrated.");
  }
  return applied;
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
      listDocumentChatAnchors({
        client: backendClient(apiUrl),
        path: { document_id: documentId },
        signal,
      }),
    enabled: queryEnabled([apiUrl, documentId], options?.enabled),
  });
}

export function documentStatementCitationTargetQueryOptions(
  apiUrl: string,
  documentId: string,
  statementIndex: number,
) {
  return queryOptions<DocumentStatementCitationTargetRead, Error>({
    queryKey: queryKeys.documentStatementCitationTarget(
      apiUrl,
      documentId,
      statementIndex,
    ),
    queryFn: ({ signal }) =>
      getDocumentStatementCitationTarget({
        client: backendClient(apiUrl),
        path: {
          document_id: documentId,
          statement_index: statementIndex,
        },
        signal,
      }),
    staleTime: STATEMENT_CITATION_TARGET_STALE_TIME_MS,
  });
}

export function useDocumentStatementCitationTarget(
  apiUrl: string,
  documentId: string,
  statementIndex: number,
  options?: ServerQueryOptions<DocumentStatementCitationTargetRead>,
) {
  return useQuery<DocumentStatementCitationTargetRead, Error>({
    ...options,
    ...documentStatementCitationTargetQueryOptions(
      apiUrl,
      documentId,
      statementIndex,
    ),
    enabled:
      queryEnabled([apiUrl, documentId], options?.enabled) &&
      Number.isInteger(statementIndex) &&
      statementIndex >= 0,
  });
}
