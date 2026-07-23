import { InfiniteQueryObserver, type QueryClient } from "@tanstack/react-query";

import type { ChatThread } from "@/lib/chat/types";
import type { CanonicalThreadId } from "@/lib/chat/canonical-thread-id";
import {
  projectThreadPageHasContinuation,
  renderedProjectThreadsFromInfiniteData,
  type ProjectThreadInfiniteData,
  type ProjectThreadPaginationConfig,
  type ProjectThreadPaginationProfile,
} from "@/lib/chat/threads/pagination";
import { queryKeys } from "@/lib/query-keys";
import { projectThreadsInfiniteQueryOptions } from "@/lib/workspace/query-options";

export type ProjectThreadScope = {
  apiUrl: string;
  projectId: string;
};

export type ProjectThreadDirectorySnapshot = Readonly<{
  hasMore: boolean;
  threads: readonly ChatThread[];
}>;

export type ProjectThreadDirectoryPage = Readonly<{
  nextCursor?: string;
  threads: ChatThread[];
}>;

type ProjectThreadDirectorySource = Readonly<{
  ensure: () => Promise<ProjectThreadDirectorySnapshot>;
  loadMore: () => Promise<ProjectThreadDirectorySnapshot>;
  read: () => ProjectThreadDirectorySnapshot | undefined;
}>;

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

export function projectThreadDirectorySnapshot(
  config: ProjectThreadPaginationConfig,
  data: ProjectThreadInfiniteData | undefined,
): ProjectThreadDirectorySnapshot {
  if (!data || data.pages.length === 0) {
    return { hasMore: false, threads: [] };
  }
  const pageIndex = data.pages.length - 1;
  return {
    hasMore: projectThreadPageHasContinuation(
      config,
      data.pages[pageIndex] ?? [],
      pageIndex,
    ),
    threads: renderedProjectThreadsFromInfiniteData(config, data),
  };
}

export class ProjectThreadDirectory {
  readonly #source: ProjectThreadDirectorySource;
  readonly #deliveredThreadIds = new Set<CanonicalThreadId>();
  #cursorGeneration = 0;
  #nextCursor: string | undefined;

  constructor(source: ProjectThreadDirectorySource) {
    this.#source = source;
  }

  async list(after?: string): Promise<ProjectThreadDirectoryPage> {
    let snapshot: ProjectThreadDirectorySnapshot;
    if (after === undefined) {
      this.#deliveredThreadIds.clear();
      this.#cursorGeneration += 1;
      snapshot = await this.#source.ensure();
    } else {
      if (after !== this.#nextCursor) {
        throw new Error("The project thread directory cursor is stale.");
      }
      snapshot = this.#source.read() ?? (await this.#source.ensure());
      if (
        !snapshot.threads.some(
          (thread) => !this.#deliveredThreadIds.has(thread.id),
        ) &&
        snapshot.hasMore
      ) {
        snapshot = await this.#source.loadMore();
      }
    }

    const threads = snapshot.threads.filter((thread) => {
      if (this.#deliveredThreadIds.has(thread.id)) return false;
      this.#deliveredThreadIds.add(thread.id);
      return true;
    });
    this.#nextCursor = snapshot.hasMore
      ? `${this.#cursorGeneration}:${this.#deliveredThreadIds.size}`
      : undefined;
    return {
      threads,
      ...(this.#nextCursor ? { nextCursor: this.#nextCursor } : {}),
    };
  }
}

export function projectThreadDirectoryForQuery(
  queryClient: QueryClient,
  scope: ProjectThreadScope,
  profile: ProjectThreadPaginationProfile,
): ProjectThreadDirectory {
  const options = projectThreadsInfiniteQueryOptions(
    scope.apiUrl,
    scope.projectId,
    profile,
  );
  const snapshot = (data: ProjectThreadInfiniteData | undefined) =>
    projectThreadDirectorySnapshot(profile.pagination, data);
  return new ProjectThreadDirectory({
    ensure: async () =>
      snapshot(await queryClient.ensureInfiniteQueryData(options)),
    loadMore: async () => {
      const observer = new InfiniteQueryObserver(queryClient, options);
      try {
        return snapshot((await observer.fetchNextPage()).data);
      } finally {
        observer.destroy();
      }
    },
    read: () => snapshot(queryClient.getQueryData(options.queryKey)),
  });
}

function removeThreadFromInfiniteData(
  data: ProjectThreadInfiniteData,
  threadId: CanonicalThreadId,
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
  threadId: CanonicalThreadId,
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
  threadId: CanonicalThreadId,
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

export function invalidateProjectThreads(
  queryClient: QueryClient,
  scope: ProjectThreadScope,
): Promise<void> {
  if (!hasProjectThreadScope(scope)) {
    return Promise.resolve();
  }

  return queryClient.invalidateQueries(
    {
      queryKey: queryKeys.projectThreadsRoot(scope.apiUrl, scope.projectId),
    },
    { throwOnError: true },
  );
}
