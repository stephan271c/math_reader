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
  getChatThreadForApi,
  listChatThreadMessagesForApi,
  listProjectChatThreadsForApi,
  updateChatThreadWorkspaceStateForApi,
  type ChatThreadWorkspaceStateUpdateForApi,
} from "@/lib/chat-api";
import type { ChatThreadWorkspaceStateRead } from "@/lib/api-client/types.gen";
import type { ChatThread, PdfChatMessage } from "@/lib/chat-types";
import { isDocumentProcessing } from "@/lib/document-status";
import {
  appendProjectThreadPageParam,
  initialProjectThreadPageParam,
  projectThreadPageHasContinuation,
  type ProjectThreadPaginationProfile,
  renderedProjectThreadsFromInfiniteData,
  renderedProjectThreadsFromPages,
  type ProjectThreadInfiniteData,
  type ProjectThreadPageParam,
} from "@/lib/project-thread-pagination";
import { queryKeys } from "@/lib/query-keys";
import { findCachedChatThread } from "@/lib/thread-list-cache";

const DOCUMENT_STATUS_POLL_INTERVAL_MS = 5000;
const STATEMENT_DETAIL_STALE_TIME_MS = 60_000;

type ServerQueryOptions<TData> = Omit<
  UseQueryOptions<TData, Error, TData, readonly unknown[]>,
  "enabled" | "queryFn" | "queryKey"
> & {
  enabled?: boolean;
};

type ProjectThreadInfiniteOptions = Pick<
  ServerQueryOptions<ChatThread[]>,
  "enabled"
>;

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

export function projectsQueryOptions(apiUrl: string) {
  return queryOptions<ProjectRead[], Error>({
    queryKey: queryKeys.projects(apiUrl),
    queryFn: ({ signal }) => listProjects(apiUrl, { signal }),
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
    queryFn: ({ signal }) =>
      listProjectDocuments(apiUrl, projectId, { signal }),
    enabled: queryEnabled([apiUrl, projectId], options?.enabled),
    refetchInterval: (query) =>
      query.state.data?.some(isDocumentProcessing)
        ? DOCUMENT_STATUS_POLL_INTERVAL_MS
        : false,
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

export function useProjectThreadsInfinite(
  apiUrl: string,
  projectId: string,
  profile: ProjectThreadPaginationProfile,
  options?: ProjectThreadInfiniteOptions,
) {
  const enabled = queryEnabled([apiUrl, projectId], options?.enabled);
  const initialPageParam = useMemo(
    () => initialProjectThreadPageParam(profile.pagination),
    [profile.pagination],
  );

  const threadsQuery = useInfiniteQuery<
    ChatThread[],
    Error,
    ProjectThreadInfiniteData,
    ReturnType<typeof queryKeys.projectThreadsInfinite>,
    ProjectThreadPageParam
  >({
    enabled,
    initialPageParam,
    queryKey: queryKeys.projectThreadsInfinite(apiUrl, projectId, profile.key),
    queryFn: ({ pageParam, signal }) =>
      listProjectChatThreadsForApi(apiUrl, projectId, {
        limit: pageParam.limit,
        offset: pageParam.offset,
        signal,
      }),
    getNextPageParam: (lastPage, allPages) => {
      if (
        !projectThreadPageHasContinuation(
          profile.pagination,
          lastPage,
          allPages.length - 1,
        )
      ) {
        return undefined;
      }
      return appendProjectThreadPageParam(
        profile.pagination,
        renderedProjectThreadsFromPages(profile.pagination, allPages).length,
      );
    },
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
  threadId: string,
  options?: ServerQueryOptions<ChatThread>,
) {
  const queryClient = useQueryClient();
  return useQuery<ChatThread, Error>({
    ...options,
    queryKey: queryKeys.chatThread(apiUrl, threadId),
    queryFn: ({ signal }) => getChatThreadForApi(apiUrl, threadId, { signal }),
    enabled: queryEnabled([apiUrl, threadId], options?.enabled),
    placeholderData: () => findCachedChatThread(queryClient, apiUrl, threadId),
  });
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

export function patchChatThreadWorkspaceStateInDetailCache(
  queryClient: QueryClient,
  apiUrl: string,
  threadId: string,
  workspaceState: ChatThreadWorkspaceStateRead,
): void {
  queryClient.setQueryData<ChatThread | undefined>(
    queryKeys.chatThread(apiUrl, threadId),
    (thread) => (thread ? { ...thread, workspaceState } : thread),
  );
}

export function useUpdateChatThreadWorkspaceState() {
  const queryClient = useQueryClient();
  const updateThreadWorkspaceState = useCallback(
    ({
      apiUrl,
      signal,
      threadId,
      workspaceState,
    }: {
      apiUrl: string;
      signal?: AbortSignal;
      threadId: string;
      workspaceState: ChatThreadWorkspaceStateUpdateForApi;
    }) =>
      updateChatThreadWorkspaceStateForApi(
        apiUrl,
        threadId,
        workspaceState,
        signal,
      ),
    [],
  );
  const installThreadWorkspaceState = useCallback(
    ({
      apiUrl,
      threadId,
      workspaceState,
    }: {
      apiUrl: string;
      threadId: string;
      workspaceState: ChatThreadWorkspaceStateRead;
    }) => {
      patchChatThreadWorkspaceStateInDetailCache(
        queryClient,
        apiUrl,
        threadId,
        workspaceState,
      );
    },
    [queryClient],
  );

  return useMemo(
    () => ({ installThreadWorkspaceState, updateThreadWorkspaceState }),
    [installThreadWorkspaceState, updateThreadWorkspaceState],
  );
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
      listDocumentStatementCatalog(apiUrl, documentId, { signal }),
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
      getDocumentStatementDetail(apiUrl, documentId, statementIndex, {
        signal,
      }),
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
