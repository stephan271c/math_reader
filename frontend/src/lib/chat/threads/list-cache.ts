import type { QueryClient } from "@tanstack/react-query";

import type { ChatThread } from "@/lib/chat/types";
import type { ProjectThreadInfiniteData } from "@/lib/chat/threads/pagination";
import { queryKeys } from "@/lib/query-keys";

export type ProjectThreadScope = {
  apiUrl: string;
  projectId: string;
};

function hasProjectThreadScope(scope: ProjectThreadScope): boolean {
  return Boolean(scope.apiUrl && scope.projectId);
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

function upsertThreadInList(
  threads: ChatThread[],
  thread: ChatThread,
): ChatThread[] {
  return [thread, ...threads.filter((item) => item.id !== thread.id)];
}

function upsertThreadInInfiniteData(
  data: ProjectThreadInfiniteData,
  thread: ChatThread,
): ProjectThreadInfiniteData {
  const pages = data.pages.map((page) =>
    page.filter((item) => item.id !== thread.id),
  );
  const [firstPage = []] = pages;
  return {
    ...data,
    pages: [upsertThreadInList(firstPage, thread), ...pages.slice(1)],
  };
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

export function findCachedChatThread(
  queryClient: QueryClient,
  apiUrl: string,
  threadId: string,
): ChatThread | undefined {
  const singleThread = queryClient.getQueryData<ChatThread>(
    queryKeys.chatThread(apiUrl, threadId),
  );
  if (singleThread) {
    return singleThread;
  }

  for (const [queryKey, cachedData] of queryClient.getQueriesData<unknown>({
    queryKey: ["backend", apiUrl],
  })) {
    if (queryKey[2] !== "projects" || queryKey[4] !== "threads") {
      continue;
    }
    const thread = projectThreadsFromCachedQueryData(cachedData).find(
      (item) => item.id === threadId,
    );
    if (thread) {
      return thread;
    }
  }
  return undefined;
}

export function removeProjectThread(
  queryClient: QueryClient,
  scope: ProjectThreadScope,
  threadId: string,
): void {
  if (!hasProjectThreadScope(scope)) {
    return;
  }

  queryClient.removeQueries({
    exact: true,
    queryKey: queryKeys.chatThread(scope.apiUrl, threadId),
  });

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

export function upsertProjectThread(
  queryClient: QueryClient,
  scope: ProjectThreadScope,
  thread: ChatThread,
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
      queryClient.setQueryData<ChatThread[]>(queryKey, () =>
        upsertThreadInList(cachedData, thread),
      );
      continue;
    }

    if (!isProjectThreadInfiniteData(cachedData)) {
      continue;
    }
    queryClient.setQueryData<ProjectThreadInfiniteData>(
      queryKey,
      upsertThreadInInfiniteData(cachedData, thread),
    );
  }
}

export function patchProjectThreadWorkspaceState(
  queryClient: QueryClient,
  scope: ProjectThreadScope,
  threadId: string,
  workspaceState: ChatThread["workspaceState"],
): void {
  if (!hasProjectThreadScope(scope)) {
    return;
  }

  const patchThread = (thread: ChatThread) =>
    thread.id === threadId ? { ...thread, workspaceState } : thread;
  const rootKey = queryKeys.projectThreadsRoot(scope.apiUrl, scope.projectId);
  for (const [queryKey, cachedData] of queryClient.getQueriesData<unknown>({
    queryKey: rootKey,
  })) {
    if (Array.isArray(cachedData)) {
      if (!isProjectThreadsListQuery(queryKey, rootKey)) {
        continue;
      }
      queryClient.setQueryData<ChatThread[]>(queryKey, () =>
        cachedData.map(patchThread),
      );
      continue;
    }

    if (!isProjectThreadInfiniteData(cachedData)) {
      continue;
    }
    queryClient.setQueryData<ProjectThreadInfiniteData>(queryKey, {
      ...cachedData,
      pages: cachedData.pages.map((page) => page.map(patchThread)),
    });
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
