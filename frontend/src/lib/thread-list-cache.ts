import type { QueryClient } from "@tanstack/react-query";

import { listProjectChatThreadsForApi } from "@/lib/chat-api";
import type { ChatThread } from "@/lib/chat-types";
import type { ChatThreadWorkspaceStateRead } from "@/lib/api-client/types.gen";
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
  return [thread, ...threads.filter((item) => item.id !== thread.id)];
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

function replaceThreadWorkspaceState(
  thread: ChatThread,
  threadId: string,
  workspaceState: ChatThreadWorkspaceStateRead,
): ChatThread {
  return thread.id === threadId ? { ...thread, workspaceState } : thread;
}

function patchThreadWorkspaceStateInList(
  threads: ChatThread[],
  threadId: string,
  workspaceState: ChatThreadWorkspaceStateRead,
): ChatThread[] {
  let changed = false;
  const nextThreads = threads.map((thread) => {
    if (thread.id !== threadId) {
      return thread;
    }
    changed = true;
    return replaceThreadWorkspaceState(thread, threadId, workspaceState);
  });
  return changed ? nextThreads : threads;
}

function patchThreadWorkspaceStateInInfiniteData(
  data: ProjectThreadInfiniteData,
  threadId: string,
  workspaceState: ChatThreadWorkspaceStateRead,
): ProjectThreadInfiniteData {
  let changed = false;
  const pages = data.pages.map((page) => {
    const nextPage = patchThreadWorkspaceStateInList(
      page,
      threadId,
      workspaceState,
    );
    if (nextPage !== page) {
      changed = true;
    }
    return nextPage;
  });
  return changed ? { ...data, pages } : data;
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

  queryClient.setQueryData<ChatThread>(
    queryKeys.chatThread(scope.apiUrl, thread.id),
    thread,
  );
  queryClient.setQueryData<ChatThread[]>(
    queryKeys.projectThreads(scope.apiUrl, scope.projectId),
    (currentThreads) => upsertThreadInCachedList(currentThreads ?? [], thread),
  );

  const rootKey = queryKeys.projectThreadsRoot(scope.apiUrl, scope.projectId);
  for (const [queryKey, cachedData] of queryClient.getQueriesData<unknown>({
    queryKey: rootKey,
  })) {
    if (Array.isArray(cachedData)) {
      if (!isProjectThreadsListQuery(queryKey, rootKey)) {
        continue;
      }
      queryClient.setQueryData<ChatThread[]>(
        queryKey,
        upsertThreadInCachedList(cachedData, thread),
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

export function patchCachedChatThreadWorkspaceState(
  queryClient: QueryClient,
  scope: ProjectThreadScope,
  threadId: string,
  workspaceState: ChatThreadWorkspaceStateRead,
): void {
  if (!hasProjectThreadScope(scope) || !threadId) {
    return;
  }

  queryClient.setQueryData<ChatThread | undefined>(
    queryKeys.chatThread(scope.apiUrl, threadId),
    (thread) =>
      thread
        ? replaceThreadWorkspaceState(thread, threadId, workspaceState)
        : thread,
  );

  const rootKey = queryKeys.projectThreadsRoot(scope.apiUrl, scope.projectId);
  for (const [queryKey, cachedData] of queryClient.getQueriesData<unknown>({
    queryKey: rootKey,
  })) {
    if (Array.isArray(cachedData)) {
      if (!isProjectThreadsListQuery(queryKey, rootKey)) {
        continue;
      }
      queryClient.setQueryData<ChatThread[]>(
        queryKey,
        patchThreadWorkspaceStateInList(cachedData, threadId, workspaceState),
      );
      continue;
    }

    if (!isProjectThreadInfiniteData(cachedData)) {
      continue;
    }
    queryClient.setQueryData<ProjectThreadInfiniteData>(
      queryKey,
      patchThreadWorkspaceStateInInfiniteData(
        cachedData,
        threadId,
        workspaceState,
      ),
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
