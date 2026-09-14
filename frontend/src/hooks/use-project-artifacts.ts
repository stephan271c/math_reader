"use client";

import { useCallback, useMemo } from "react";
import { useInfiniteQuery, useQuery } from "@tanstack/react-query";

import {
  getProjectArtifact,
  listProjectArtifacts,
} from "@/lib/api-client/sdk.gen";
import { backendClient } from "@/lib/api/client";
import { isApiErrorCode } from "@/lib/api/errors";
import { queryKeys } from "@/lib/query-keys";

const ARTIFACT_PAGE_SIZE = 20;

export function useProjectArtifacts(apiUrl: string, projectId: string) {
  const query = useInfiniteQuery({
    queryKey: queryKeys.projectArtifacts(projectId),
    initialPageParam: null as string | null,
    queryFn: ({ pageParam, signal }) =>
      listProjectArtifacts({
        client: backendClient(apiUrl),
        path: { project_id: projectId },
        query: {
          limit: ARTIFACT_PAGE_SIZE,
          ...(pageParam ? { cursor: pageParam } : {}),
        },
        signal,
      }),
    getNextPageParam: (page) => page.next_cursor ?? undefined,
    enabled: Boolean(apiUrl && projectId),
  });
  const { fetchNextPage, hasNextPage, isFetching } = query;
  const loadMore = useCallback(async () => {
    if (hasNextPage && !isFetching) {
      await fetchNextPage({ cancelRefetch: false });
    }
  }, [fetchNextPage, hasNextPage, isFetching]);
  const artifacts = useMemo(
    () => query.data?.pages.flatMap((page) => page.items) ?? [],
    [query.data],
  );
  return { ...query, artifacts, loadMore };
}

export function useProjectArtifact(
  apiUrl: string,
  projectId: string,
  artifactId: string,
) {
  return useQuery({
    queryKey: queryKeys.projectArtifact(projectId, artifactId),
    queryFn: async ({ signal }) => {
      try {
        return await getProjectArtifact({
          client: backendClient(apiUrl),
          path: { project_id: projectId, artifact_id: artifactId },
          signal,
        });
      } catch (error) {
        // Quotations outlive their source file. A missing source has no viewer
        // or annotation markers, but its captured text remains usable in chat.
        if (isApiErrorCode(error, "project_artifact_not_found")) return null;
        throw error;
      }
    },
    enabled: Boolean(apiUrl && projectId && artifactId),
  });
}
