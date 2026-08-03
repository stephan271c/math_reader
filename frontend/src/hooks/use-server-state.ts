"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  queryOptions,
  useInfiniteQuery,
  useQuery,
  useQueryClient,
  type QueryClient,
  type UseQueryOptions,
} from "@tanstack/react-query";

import {
  type ChatAnchorOverlayRead,
  type ChatAnchorOverlayPageRead,
  type ProjectDocumentSummaryRead,
  type ProjectRead,
  type ThreadSelectionHighlightPageRead,
  type ThreadSelectionHighlightRead,
} from "@/lib/api/backend";
import {
  getProjectDocumentStatuses,
  getDocumentStatementCitationTarget,
  listDocumentChatAnchors,
  listDocumentChatThreadSelectionHighlights,
  listProjectDocuments,
} from "@/lib/api-client/sdk.gen";
import type {
  DocumentStatementCitationTargetRead,
  ProjectDocumentStatusRead,
} from "@/lib/api-client/types.gen";
import { backendClient } from "@/lib/api/client";
import { isDocumentProcessing } from "@/lib/document-status";
import {
  getChatThreadHistoryPageForApi,
  getChatThreadForApi,
} from "@/lib/api/chat";
import type { ChatThread, ChatThreadSummary } from "@/lib/chat/types";
import {
  canonicalThreadId,
  type CanonicalThreadId,
} from "@/lib/chat/canonical-thread-id";
import {
  type ProjectThreadPaginationProfile,
  renderedProjectThreadsFromInfiniteData,
} from "@/lib/chat/threads/pagination";
import { queryKeys } from "@/lib/query-keys";
import { findCachedChatThread } from "@/lib/chat/threads/list-cache";
import {
  canonicalHistoryFromPage,
  newestCanonicalHistory,
  prependCanonicalHistoryPage,
  type CanonicalChatHistory,
} from "@/lib/chat/threads/history-cache";
import {
  PROJECT_DOCUMENT_PAGE_SIZE,
  projectDocumentsQueryOptions,
  projectsQueryOptions,
  projectThreadsInfiniteQueryOptions,
} from "@/lib/workspace/query-options";
import { patchProjectDocumentStatuses } from "@/lib/workspace/project-document-cache";

const STATEMENT_CITATION_TARGET_STALE_TIME_MS = 60_000;
const DOCUMENT_STATUS_POLL_INTERVAL_MS = 5_000;
const DOCUMENT_STATUS_REQUEST_MAX_IDS = 100;
const EMPTY_CHAT_ANCHOR_OVERLAYS: ChatAnchorOverlayRead[] = [];
const EMPTY_THREAD_SELECTION_HIGHLIGHTS: ThreadSelectionHighlightRead[] = [];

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

type ProjectDocumentsOptions = ServerQueryOptions<
  ProjectDocumentSummaryRead[]
> &
  Readonly<{
    pollStatuses?: boolean;
  }>;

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
  options?: ProjectDocumentsOptions,
) {
  const { pollStatuses = false, ...queryOptions } = options ?? {};
  const queryClient = useQueryClient();
  const scopeKey = `${apiUrl}\u0000${projectId}`;
  const currentScopeRef = useRef(scopeKey);
  currentScopeRef.current = scopeKey;
  const [isFetchingMore, setIsFetchingMore] = useState(false);
  const [loadMoreError, setLoadMoreError] = useState<Error | null>(null);
  const fetchMoreScopeRef = useRef<string | null>(null);
  const documentsQuery = useQuery<ProjectDocumentSummaryRead[], Error>({
    ...queryOptions,
    ...projectDocumentsQueryOptions(apiUrl, projectId),
    enabled: queryEnabled([apiUrl, projectId], queryOptions.enabled),
  });
  const paginationKey = queryKeys.projectDocumentsPagination(apiUrl, projectId);
  const paginationQuery = useQuery<string | null>({
    queryKey: paginationKey,
    queryFn: () => null,
    enabled: false,
  });
  const activeDocumentIds = useMemo(
    () => activeProjectDocumentIds(documentsQuery.data),
    [documentsQuery.data],
  );
  const statusQuery = useQuery<ProjectDocumentStatusRead[], Error>({
    queryKey: queryKeys.projectDocumentStatuses(
      apiUrl,
      projectId,
      activeDocumentIds,
    ),
    queryFn: async ({ signal }) => {
      return getProjectDocumentStatuses({
        client: backendClient(apiUrl),
        body: { document_ids: activeDocumentIds },
        path: { project_id: projectId },
        signal,
      });
    },
    enabled:
      pollStatuses &&
      activeDocumentIds.length > 0 &&
      queryEnabled([apiUrl, projectId], queryOptions.enabled),
    refetchInterval:
      pollStatuses && activeDocumentIds.length > 0
        ? DOCUMENT_STATUS_POLL_INTERVAL_MS
        : false,
  });

  useEffect(() => {
    if (!pollStatuses || !statusQuery.data) return;
    queryClient.setQueryData<ProjectDocumentSummaryRead[]>(
      queryKeys.projectDocuments(apiUrl, projectId),
      (current) => patchProjectDocumentStatuses(current, statusQuery.data),
    );
  }, [apiUrl, pollStatuses, projectId, queryClient, statusQuery.data]);

  useEffect(() => {
    setIsFetchingMore(false);
    setLoadMoreError(null);
  }, [scopeKey]);

  const loadMore = useCallback(async () => {
    const cursor = queryClient.getQueryData<string | null>(paginationKey);
    if (!cursor || fetchMoreScopeRef.current === scopeKey) return;
    fetchMoreScopeRef.current = scopeKey;
    setIsFetchingMore(true);
    setLoadMoreError(null);
    try {
      const page = await listProjectDocuments({
        client: backendClient(apiUrl),
        path: { project_id: projectId },
        query: { cursor, limit: PROJECT_DOCUMENT_PAGE_SIZE },
      });
      const hydrationIdsKey = queryKeys.projectDocumentHydrationIds(
        apiUrl,
        projectId,
      );
      const hydrationIds =
        queryClient.getQueryData<string[]>(hydrationIdsKey) ?? [];
      queryClient.setQueryData<ProjectDocumentSummaryRead[]>(
        queryKeys.projectDocuments(apiUrl, projectId),
        (current) =>
          mergeProjectDocumentPage(current, page.items, hydrationIds),
      );
      const incomingIds = new Set(page.items.map((document) => document.id));
      queryClient.setQueryData(
        hydrationIdsKey,
        hydrationIds.filter((documentId) => !incomingIds.has(documentId)),
      );
      queryClient.setQueryData(paginationKey, page.next_cursor ?? null);
    } catch (error) {
      if (currentScopeRef.current === scopeKey) {
        setLoadMoreError(
          error instanceof Error
            ? error
            : new Error("Could not load more documents."),
        );
      }
    } finally {
      if (fetchMoreScopeRef.current === scopeKey) {
        fetchMoreScopeRef.current = null;
      }
      if (currentScopeRef.current === scopeKey) {
        setIsFetchingMore(false);
      }
    }
  }, [apiUrl, paginationKey, projectId, queryClient, scopeKey]);

  return {
    ...documentsQuery,
    hasMore: Boolean(paginationQuery.data),
    isFetchingMore,
    loadMoreError,
    loadMore,
  };
}

export function activeProjectDocumentIds(
  documents: readonly ProjectDocumentSummaryRead[] | undefined,
): string[] {
  if (!documents) return [];
  const ids = new Set<string>();
  for (const document of documents) {
    if (isDocumentProcessing(document)) ids.add(document.id);
  }
  return [...ids].slice(0, DOCUMENT_STATUS_REQUEST_MAX_IDS);
}

export function mergeProjectDocumentPage(
  current: ProjectDocumentSummaryRead[] | undefined,
  incoming: readonly ProjectDocumentSummaryRead[],
  hydrationOnlyIds: readonly string[] = [],
): ProjectDocumentSummaryRead[] {
  if (!current) return [...incoming];
  const incomingIds = new Set(incoming.map((document) => document.id));
  const hydrationIds = new Set(hydrationOnlyIds);
  return [
    ...current.filter(
      (document) =>
        !incomingIds.has(document.id) && !hydrationIds.has(document.id),
    ),
    ...incoming,
    ...current.filter(
      (document) =>
        !incomingIds.has(document.id) && hydrationIds.has(document.id),
    ),
  ];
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

export function documentChatAnchorRangeQueryOptions(
  apiUrl: string,
  documentId: string,
  pageStart: number,
  pageEnd: number,
  enabled = true,
) {
  return queryOptions<ChatAnchorOverlayRead[], Error>({
    queryKey: queryKeys.documentChatAnchors(
      apiUrl,
      documentId,
      pageStart,
      pageEnd,
    ),
    queryFn: async ({ signal }) => {
      const pages: ChatAnchorOverlayPageRead[] = [];
      const seenCursors = new Set<string>();
      let cursor: string | undefined;
      do {
        const page = await listDocumentChatAnchors({
          client: backendClient(apiUrl),
          path: { document_id: documentId },
          query: {
            ...(cursor ? { cursor } : {}),
            page_end: pageEnd,
            page_start: pageStart,
          },
          signal,
        });
        pages.push(page);
        cursor = page.next_cursor ?? undefined;
        if (cursor) {
          if (seenCursors.has(cursor)) {
            throw new Error(
              "Chat anchor pagination returned a repeated cursor.",
            );
          }
          seenCursors.add(cursor);
        }
      } while (cursor);
      return mergeDocumentChatAnchorPages(pages);
    },
    enabled: queryEnabled([apiUrl, documentId], enabled),
  });
}

export function mergeDocumentChatAnchorPages(
  pages: readonly (ChatAnchorOverlayPageRead | undefined)[],
): ChatAnchorOverlayRead[] {
  const anchorsById = new Map<string, ChatAnchorOverlayRead>();
  for (const page of pages) {
    for (const anchor of page?.items ?? []) {
      const existing = anchorsById.get(anchor.id);
      if (!existing) {
        anchorsById.set(anchor.id, anchor);
      }
    }
  }
  return [...anchorsById.values()];
}

export function useDocumentChatAnchors(
  apiUrl: string,
  documentId: string,
  pageStart: number,
  pageEnd: number,
  enabled = true,
) {
  const query = useQuery(
    documentChatAnchorRangeQueryOptions(
      apiUrl,
      documentId,
      pageStart,
      pageEnd,
      enabled,
    ),
  );
  return query.data ?? EMPTY_CHAT_ANCHOR_OVERLAYS;
}

export function threadSelectionHighlightRangeQueryOptions(
  apiUrl: string,
  projectId: string,
  threadId: CanonicalThreadId,
  documentId: string,
  pageStart: number,
  pageEnd: number,
  enabled = true,
) {
  return queryOptions<ThreadSelectionHighlightRead[], Error>({
    queryKey: queryKeys.threadSelectionHighlights(
      apiUrl,
      projectId,
      threadId,
      documentId,
      pageStart,
      pageEnd,
    ),
    queryFn: async ({ signal }) => {
      const pages: ThreadSelectionHighlightPageRead[] = [];
      const seenCursors = new Set<string>();
      let cursor: string | undefined;
      do {
        const page = await listDocumentChatThreadSelectionHighlights({
          client: backendClient(apiUrl),
          path: { document_id: documentId, thread_id: threadId },
          query: {
            ...(cursor ? { cursor } : {}),
            page_end: pageEnd,
            page_start: pageStart,
          },
          signal,
        });
        pages.push(page);
        cursor = page.next_cursor ?? undefined;
        if (cursor) {
          if (seenCursors.has(cursor)) {
            throw new Error(
              "Thread selection highlight pagination returned a repeated cursor.",
            );
          }
          seenCursors.add(cursor);
        }
      } while (cursor);
      return pages.flatMap((page) => page.items);
    },
    enabled:
      queryEnabled([apiUrl, projectId, threadId, documentId], enabled) &&
      pageStart >= 0 &&
      pageEnd >= pageStart,
  });
}

export function useThreadSelectionHighlights(
  apiUrl: string,
  projectId: string,
  threadId: CanonicalThreadId | null,
  documentId: string,
  pageStart: number,
  pageEnd: number,
  enabled = true,
) {
  const query = useQuery(
    threadSelectionHighlightRangeQueryOptions(
      apiUrl,
      projectId,
      threadId ?? canonicalThreadId("unselected-thread"),
      documentId,
      pageStart,
      pageEnd,
      enabled && threadId !== null,
    ),
  );
  return {
    ...query,
    data: query.data ?? EMPTY_THREAD_SELECTION_HIGHLIGHTS,
  };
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
