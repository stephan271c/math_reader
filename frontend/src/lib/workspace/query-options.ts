import { infiniteQueryOptions, queryOptions } from "@tanstack/react-query";

import type {
  ProjectDocumentSummaryRead,
  ProjectRead,
} from "@/lib/api/backend";
import { listProjectDocuments, listProjects } from "@/lib/api-client/sdk.gen";
import { backendClient } from "@/lib/api/client";
import { listProjectChatThreadsForApi } from "@/lib/api/chat";
import type { ChatThreadSummary } from "@/lib/chat/types";
import {
  appendProjectThreadPageParam,
  initialProjectThreadPageParam,
  projectThreadPageHasContinuation,
  projectThreadPageVisibleCount,
  type ProjectThreadInfiniteData,
  type ProjectThreadPageParam,
  type ProjectThreadPaginationProfile,
} from "@/lib/chat/threads/pagination";
import { queryKeys } from "@/lib/query-keys";

export const PROJECT_DOCUMENT_PAGE_SIZE = 50;
export const PROJECT_DOCUMENT_APPEND_SIZE = 20;

export type WorkspaceQueryRequestOptions = Pick<RequestInit, "cache"> & {
  transportApiUrl?: string;
};

export function projectsQueryOptions(
  apiUrl: string,
  requestOptions: WorkspaceQueryRequestOptions = {},
) {
  const { transportApiUrl = apiUrl, ...fetchOptions } = requestOptions;
  return queryOptions<ProjectRead[], Error>({
    queryKey: queryKeys.projects(),
    queryFn: ({ signal }) =>
      listProjects({
        client: backendClient(transportApiUrl),
        ...fetchOptions,
        signal,
      }),
  });
}

export function projectDocumentsQueryOptions(
  apiUrl: string,
  projectId: string,
  requestOptions: WorkspaceQueryRequestOptions = {},
) {
  const { transportApiUrl = apiUrl, ...fetchOptions } = requestOptions;
  return queryOptions<ProjectDocumentSummaryRead[], Error>({
    queryKey: queryKeys.projectDocuments(projectId),
    queryFn: async ({ client, signal }) => {
      const page = await listProjectDocuments({
        client: backendClient(transportApiUrl),
        path: { project_id: projectId },
        query: { limit: PROJECT_DOCUMENT_PAGE_SIZE },
        ...fetchOptions,
        signal,
      });
      client.setQueryData(
        queryKeys.projectDocumentsPagination(projectId),
        page.next_cursor ?? null,
      );
      const current = client.getQueryData<ProjectDocumentSummaryRead[]>(
        queryKeys.projectDocuments(projectId),
      );
      if (!current) return page.items;
      const incomingIds = new Set(page.items.map((document) => document.id));
      const hydrationIds = new Set(
        client.getQueryData<string[]>(
          queryKeys.projectDocumentHydrationIds(projectId),
        ) ?? [],
      );
      client.setQueryData(
        queryKeys.projectDocumentHydrationIds(projectId),
        [...hydrationIds].filter((documentId) => !incomingIds.has(documentId)),
      );
      return [
        ...page.items,
        ...current.filter(
          (document) =>
            !incomingIds.has(document.id) && !hydrationIds.has(document.id),
        ),
        ...current.filter(
          (document) =>
            !incomingIds.has(document.id) && hydrationIds.has(document.id),
        ),
      ];
    },
  });
}

export function projectThreadsInfiniteQueryOptions(
  apiUrl: string,
  projectId: string,
  profile: ProjectThreadPaginationProfile,
  requestOptions: WorkspaceQueryRequestOptions = {},
) {
  const { transportApiUrl = apiUrl, ...fetchOptions } = requestOptions;
  return infiniteQueryOptions<
    ChatThreadSummary[],
    Error,
    ProjectThreadInfiniteData,
    ReturnType<typeof queryKeys.projectThreadsInfinite>,
    ProjectThreadPageParam
  >({
    initialPageParam: initialProjectThreadPageParam(profile.pagination),
    queryKey: queryKeys.projectThreadsInfinite(projectId, profile.key),
    queryFn: ({ pageParam, signal }) =>
      listProjectChatThreadsForApi(transportApiUrl, projectId, {
        ...fetchOptions,
        limit: pageParam.limit,
        offset: pageParam.offset,
        signal,
      }),
    getNextPageParam: (lastPage, allPages, lastPageParam) => {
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
        lastPageParam.offset +
          projectThreadPageVisibleCount(
            profile.pagination,
            allPages.length - 1,
          ),
      );
    },
  });
}
