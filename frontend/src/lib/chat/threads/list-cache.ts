import { InfiniteQueryObserver, type QueryClient } from "@tanstack/react-query";

import type { ChatThread } from "@/lib/chat/types";
import type { CanonicalThreadId } from "@/lib/chat/canonical-thread-id";
import {
  appendProjectThreadPageParam,
  projectThreadPageHasContinuation,
  projectThreadPageVisibleCount,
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

type ProjectThreadDirectorySourcePage = Readonly<{
  hasMore: boolean;
  nextOffset: number;
  pageIndex: number;
  threads: readonly ChatThread[];
  visibleCount: number;
}>;

export type ProjectThreadDirectoryPage = Readonly<{
  nextCursor?: string;
  threads: ChatThread[];
}>;

type ProjectThreadDirectorySource = Readonly<{
  ensure: () => Promise<void>;
  loadMore: (renderedThreadCount: number) => Promise<void>;
  readPage: (pageIndex: number) => ProjectThreadDirectorySourcePage | undefined;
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

function projectThreadDirectorySourcePage(
  config: ProjectThreadPaginationConfig,
  data: ProjectThreadInfiniteData | undefined,
  pageIndex: number,
): ProjectThreadDirectorySourcePage | undefined {
  const page = data?.pages[pageIndex];
  if (!page) {
    return undefined;
  }
  return {
    hasMore:
      pageIndex + 1 < data.pages.length ||
      projectThreadPageHasContinuation(config, page, pageIndex),
    nextOffset:
      data.pageParams[pageIndex + 1]?.offset ??
      (data.pageParams[pageIndex]?.offset ?? 0) +
        projectThreadPageVisibleCount(config, pageIndex),
    pageIndex,
    threads: page,
    visibleCount: projectThreadPageVisibleCount(config, pageIndex),
  };
}

export class ProjectThreadDirectory {
  readonly #source: ProjectThreadDirectorySource;
  readonly #deliveredThreadIds = new Set<CanonicalThreadId>();
  #cursorGeneration = 0;
  #firstProcessedPage: readonly ChatThread[] | undefined;
  #hasMore = false;
  #nextCursor: string | undefined;
  #nextOffset = 0;
  #processedPageCount = 0;

  constructor(source: ProjectThreadDirectorySource) {
    this.#source = source;
  }

  #rewindReplacedPages(): void {
    const firstPage = this.#source.readPage(0)?.threads;
    if (
      this.#processedPageCount > 0 &&
      firstPage !== this.#firstProcessedPage
    ) {
      this.#processedPageCount = 0;
      this.#hasMore = false;
      this.#nextOffset = 0;
    }
    this.#firstProcessedPage = firstPage;
  }

  #readAvailableThreads(): ChatThread[] {
    const threads: ChatThread[] = [];
    for (;;) {
      const page = this.#source.readPage(this.#processedPageCount);
      if (!page) {
        return threads;
      }
      let renderedFromPage = 0;
      for (const thread of page.threads) {
        if (this.#deliveredThreadIds.has(thread.id)) {
          continue;
        }
        this.#deliveredThreadIds.add(thread.id);
        threads.push(thread);
        renderedFromPage += 1;
        if (renderedFromPage >= page.visibleCount) {
          break;
        }
      }
      this.#processedPageCount = page.pageIndex + 1;
      this.#hasMore = page.hasMore;
      this.#nextOffset = page.nextOffset;
    }
  }

  async list(after?: string): Promise<ProjectThreadDirectoryPage> {
    if (after === undefined) {
      this.#deliveredThreadIds.clear();
      this.#cursorGeneration += 1;
      this.#firstProcessedPage = undefined;
      this.#hasMore = false;
      this.#nextOffset = 0;
      this.#processedPageCount = 0;
      await this.#source.ensure();
    } else {
      if (after !== this.#nextCursor) {
        throw new Error("The project thread directory cursor is stale.");
      }
    }

    this.#rewindReplacedPages();
    let threads = this.#readAvailableThreads();
    if (after !== undefined && threads.length === 0 && this.#hasMore) {
      await this.#source.loadMore(this.#nextOffset);
      this.#rewindReplacedPages();
      threads = this.#readAvailableThreads();
    }
    this.#nextCursor = this.#hasMore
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
  return new ProjectThreadDirectory({
    ensure: async () => {
      await queryClient.ensureInfiniteQueryData(options);
    },
    loadMore: async (renderedThreadCount) => {
      const observer = new InfiniteQueryObserver(queryClient, {
        ...options,
        getNextPageParam: (lastPage, allPages) =>
          projectThreadPageHasContinuation(
            profile.pagination,
            lastPage,
            allPages.length - 1,
          )
            ? appendProjectThreadPageParam(
                profile.pagination,
                renderedThreadCount,
              )
            : undefined,
      });
      try {
        await observer.fetchNextPage();
      } finally {
        observer.destroy();
      }
    },
    readPage: (pageIndex) =>
      projectThreadDirectorySourcePage(
        profile.pagination,
        queryClient.getQueryData(options.queryKey),
        pageIndex,
      ),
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
