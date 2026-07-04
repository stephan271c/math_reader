import type { QueryClient } from "@tanstack/react-query";

import { listProjectChatThreadsForApi } from "@/lib/chat-api";
import type { ChatThread } from "@/lib/chat-types";
import type { ProjectThreadInfiniteData } from "@/lib/project-thread-pagination";
import { queryKeys } from "@/lib/query-keys";

export type ProjectThreadScope = {
  apiUrl: string;
  projectId: string;
};

function hasProjectThreadScope(scope: ProjectThreadScope): boolean {
  return Boolean(scope.apiUrl && scope.projectId);
}

function upsertThreadInCachedList(
  threads: ChatThread[],
  thread: ChatThread,
): ChatThread[] {
  return [
    thread,
    ...threads.filter((item) => item.id !== thread.id),
  ];
}

function upsertThreadInCanonicalRows(
  pages: ChatThread[][],
  thread: ChatThread,
): ChatThread[] {
  const seenThreadIds = new Set<string>([thread.id]);
  const nextThreads = [thread];
  for (const cachedThread of pages.flat()) {
    if (seenThreadIds.has(cachedThread.id)) {
      continue;
    }
    nextThreads.push(cachedThread);
    seenThreadIds.add(cachedThread.id);
  }
  return nextThreads;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value && typeof value === "object");
}

function isProjectThreadInfiniteData(
  value: unknown,
): value is ProjectThreadInfiniteData {
  return (
    isRecord(value) &&
    Array.isArray(value.pages) &&
    Array.isArray(value.pageParams)
  );
}

function isProjectThreadsListQuery(
  queryKey: readonly unknown[],
  rootKey: readonly unknown[],
): boolean {
  return queryKey.length === rootKey.length;
}

function upsertThreadInInfiniteData(
  data: ProjectThreadInfiniteData,
  thread: ChatThread,
): ProjectThreadInfiniteData {
  if (data.pages.length === 0) {
    return data;
  }

  const canonicalThreads = upsertThreadInCanonicalRows(data.pages, thread);
  return {
    ...data,
    pages: data.pages.map((page, index) => {
      const pageParam = data.pageParams[index];
      const offset = pageParam?.offset ?? 0;
      const limit = pageParam?.limit ?? page.length;
      return canonicalThreads.slice(offset, offset + limit);
    }),
  };
}

function removeThreadFromInfiniteData(
  data: ProjectThreadInfiniteData,
  threadId: string,
): ProjectThreadInfiniteData {
  let removed = false;
  const pages = data.pages.map((page) => {
    const nextPage = page.filter((thread) => thread.id !== threadId);
    if (nextPage.length !== page.length) {
      removed = true;
    }
    return nextPage;
  });
  return removed ? { ...data, pages } : data;
}

export function projectThreadsFromCachedQueryData(data: unknown): ChatThread[] {
  if (Array.isArray(data)) {
    return data;
  }
  if (isProjectThreadInfiniteData(data)) {
    return data.pages.flat();
  }
  return [];
}

export function upsertProjectThread(
  queryClient: QueryClient,
  scope: ProjectThreadScope,
  thread: ChatThread,
): void {
  if (!hasProjectThreadScope(scope)) {
    return;
  }
  if (thread.project_id !== scope.projectId) {
    throw new Error(
      `Cannot add thread "${thread.id}" from project "${thread.project_id}" to project "${scope.projectId}".`,
    );
  }

  const rootKey = queryKeys.projectThreadsRoot(scope.apiUrl, scope.projectId);
  let patchedExistingCache = false;

  for (const [queryKey, cachedData] of queryClient.getQueriesData<unknown>({
    queryKey: rootKey,
  })) {
    if (Array.isArray(cachedData)) {
      if (!isProjectThreadsListQuery(queryKey, rootKey)) {
        continue;
      }
      patchedExistingCache = true;
      queryClient.setQueryData<ChatThread[]>(
        queryKey,
        upsertThreadInCachedList(cachedData, thread),
      );
      continue;
    }

    if (!isProjectThreadInfiniteData(cachedData)) {
      continue;
    }

    patchedExistingCache = true;
    queryClient.setQueryData<ProjectThreadInfiniteData>(
      queryKey,
      upsertThreadInInfiniteData(cachedData, thread),
    );
  }

  if (!patchedExistingCache) {
    queryClient.setQueryData<ChatThread[]>(
      queryKeys.projectThreads(scope.apiUrl, scope.projectId),
      [thread],
    );
  }
}

export function removeProjectThread(
  queryClient: QueryClient,
  scope: ProjectThreadScope,
  threadId: string,
): void {
  if (!hasProjectThreadScope(scope)) {
    return;
  }

  const rootKey = queryKeys.projectThreadsRoot(scope.apiUrl, scope.projectId);
  for (const [queryKey, cachedData] of queryClient.getQueriesData<unknown>({
    queryKey: rootKey,
  })) {
    if (Array.isArray(cachedData)) {
      if (!isProjectThreadsListQuery(queryKey, rootKey)) {
        continue;
      }
      queryClient.setQueryData<ChatThread[]>(queryKey, () => {
        const next = cachedData.filter((thread) => thread.id !== threadId);
        return next.length === cachedData.length ? cachedData : next;
      });
      continue;
    }

    if (!isProjectThreadInfiniteData(cachedData)) {
      continue;
    }
    queryClient.setQueryData<ProjectThreadInfiniteData>(
      queryKey,
      removeThreadFromInfiniteData(cachedData, threadId),
    );
  }
}

export function invalidateProjectThreads(
  queryClient: QueryClient,
  scope: ProjectThreadScope,
): Promise<void> {
  if (!hasProjectThreadScope(scope)) {
    return Promise.resolve();
  }

  return queryClient.invalidateQueries({
    queryKey: queryKeys.projectThreadsRoot(scope.apiUrl, scope.projectId),
  });
}

export function fetchProjectThreads(
  queryClient: QueryClient,
  scope: ProjectThreadScope,
): Promise<ChatThread[]> {
  if (!hasProjectThreadScope(scope)) {
    return Promise.resolve([]);
  }

  return queryClient.fetchQuery({
    queryKey: queryKeys.projectThreads(scope.apiUrl, scope.projectId),
    queryFn: ({ signal }) =>
      listProjectChatThreadsForApi(scope.apiUrl, scope.projectId, { signal }),
    staleTime: 0,
  });
}
