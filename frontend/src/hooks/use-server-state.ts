"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  queryOptions,
  useInfiniteQuery,
  useQuery,
  useQueries,
  useQueryClient,
  type QueryClient,
  type UseQueryOptions,
} from "@tanstack/react-query";

import {
  type ChatAnchorOverlayRead,
  type ChatAnchorOverlayPageRead,
  type ProjectDocumentSummaryRead,
  type ProjectRead,
} from "@/lib/api/backend";
import {
  getProjectDocumentStatuses,
  getDocumentStatementCitationTarget,
  listDocumentChatAnchors,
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
  PROJECT_DOCUMENT_PAGE_SIZE,
  projectDocumentsQueryOptions,
  projectsQueryOptions,
  projectThreadsInfiniteQueryOptions,
} from "@/lib/workspace/query-options";

const STATEMENT_CITATION_TARGET_STALE_TIME_MS = 60_000;
const DOCUMENT_STATUS_POLL_INTERVAL_MS = 5_000;
const DOCUMENT_STATUS_REQUEST_MAX_IDS = 100;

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

function sameProcessingProgress(
  left: ProjectDocumentSummaryRead["processing_progress"],
  right: ProjectDocumentStatusRead["processing_progress"],
): boolean {
  return (
    left?.phase === right?.phase &&
    left?.completed === right?.completed &&
    left?.total === right?.total &&
    left?.unit === right?.unit
  );
}

export function patchProjectDocumentStatuses(
  documents: ProjectDocumentSummaryRead[] | undefined,
  statuses: readonly ProjectDocumentStatusRead[],
): ProjectDocumentSummaryRead[] | undefined {
  if (!documents || statuses.length === 0) return documents;
  const statusById = new Map(statuses.map((status) => [status.id, status]));
  let changed = false;
  const patched = documents.map((document) => {
    const status = statusById.get(document.id);
    if (
      !status ||
      (document.status === status.status &&
        document.rag_indexing_state === status.rag_indexing_state &&
        sameProcessingProgress(
          document.processing_progress,
          status.processing_progress,
        ))
    ) {
      return document;
    }
    changed = true;
    return {
      ...document,
      processing_progress: status.processing_progress,
      rag_indexing_state: status.rag_indexing_state,
      status: status.status,
    };
  });
  return changed ? patched : documents;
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

export function documentChatAnchorPageQueryOptions(
  apiUrl: string,
  documentId: string,
  pageIndex: number,
  enabled = true,
) {
  return queryOptions<ChatAnchorOverlayPageRead, Error>({
    queryKey: queryKeys.documentChatAnchors(
      apiUrl,
      documentId,
      pageIndex,
      pageIndex,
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
            page_end: pageIndex,
            page_start: pageIndex,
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
      return {
        items: mergeDocumentChatAnchorPages(pages),
        next_cursor: null,
      };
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
        continue;
      }
      const pageIndexes = new Set(
        existing.pages.map((target) => target.page_index),
      );
      const addedTargets = anchor.pages.filter(
        (target) => !pageIndexes.has(target.page_index),
      );
      if (addedTargets.length > 0) {
        anchorsById.set(anchor.id, {
          ...existing,
          pages: [...existing.pages, ...addedTargets],
        });
      }
    }
  }
  return [...anchorsById.values()];
}

function combineDocumentChatAnchorPageResults(
  results: readonly { data?: ChatAnchorOverlayPageRead }[],
) {
  return mergeDocumentChatAnchorPages(results.map((result) => result.data));
}

export function useDocumentChatAnchors(
  apiUrl: string,
  documentId: string,
  pageIndexes: readonly number[],
  enabled = true,
) {
  return useQueries({
    queries: pageIndexes.map((pageIndex) =>
      documentChatAnchorPageQueryOptions(
        apiUrl,
        documentId,
        pageIndex,
        enabled,
      ),
    ),
    combine: combineDocumentChatAnchorPageResults,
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
