import { infiniteQueryOptions, queryOptions } from "@tanstack/react-query";

import type { DocumentRead, ProjectRead } from "@/lib/api/backend";
import { listProjectDocuments, listProjects } from "@/lib/api-client/sdk.gen";
import { backendClient, responseData } from "@/lib/api/client";
import { listProjectChatThreadsForApi } from "@/lib/api/chat";
import type { ChatThreadSummary } from "@/lib/chat/types";
import { isDocumentProcessing } from "@/lib/document-status";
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

const DOCUMENT_STATUS_POLL_INTERVAL_MS = 5000;

export type WorkspaceQueryRequestOptions = Pick<RequestInit, "cache">;

export function projectsQueryOptions(
  apiUrl: string,
  requestOptions: WorkspaceQueryRequestOptions = {},
) {
  return queryOptions<ProjectRead[], Error>({
    queryKey: queryKeys.projects(apiUrl),
    queryFn: ({ signal }) =>
      responseData(
        listProjects({
          client: backendClient(apiUrl),
          ...requestOptions,
          signal,
        }),
      ),
  });
}

export function projectDocumentsQueryOptions(
  apiUrl: string,
  projectId: string,
  requestOptions: WorkspaceQueryRequestOptions = {},
) {
  return queryOptions<DocumentRead[], Error>({
    queryKey: queryKeys.projectDocuments(apiUrl, projectId),
    queryFn: ({ signal }) =>
      responseData(
        listProjectDocuments({
          client: backendClient(apiUrl),
          path: { project_id: projectId },
          ...requestOptions,
          signal,
        }),
      ),
    refetchInterval: (query) =>
      query.state.data?.some(isDocumentProcessing)
        ? DOCUMENT_STATUS_POLL_INTERVAL_MS
        : false,
  });
}

export function projectThreadsInfiniteQueryOptions(
  apiUrl: string,
  projectId: string,
  profile: ProjectThreadPaginationProfile,
  requestOptions: WorkspaceQueryRequestOptions = {},
) {
  return infiniteQueryOptions<
    ChatThreadSummary[],
    Error,
    ProjectThreadInfiniteData,
    ReturnType<typeof queryKeys.projectThreadsInfinite>,
    ProjectThreadPageParam
  >({
    initialPageParam: initialProjectThreadPageParam(profile.pagination),
    queryKey: queryKeys.projectThreadsInfinite(apiUrl, projectId, profile.key),
    queryFn: ({ pageParam, signal }) =>
      listProjectChatThreadsForApi(apiUrl, projectId, {
        ...requestOptions,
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
