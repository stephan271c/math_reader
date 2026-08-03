import {
  CancelledError,
  InfiniteQueryObserver,
  type QueryClient,
} from "@tanstack/react-query";

import type {
  ChatThread,
  ChatThreadRenameReceipt,
  ChatThreadSummary,
} from "@/lib/chat/types";
import type { CanonicalThreadId } from "@/lib/chat/canonical-thread-id";
import {
  prependProjectThreadToInfiniteData,
  projectThreadInfiniteData,
  projectThreadPageHasContinuation,
  projectThreadPageVisibleCount,
  type ProjectThreadInfiniteData,
  type ProjectThreadPaginationConfig,
  type ProjectThreadPaginationProfile,
} from "@/lib/chat/threads/pagination";
import { SELECTED_PROJECT_THREAD_HISTORY_PAGINATION } from "@/lib/chat/threads/history-cache";
import { queryKeys } from "@/lib/query-keys";
import { projectThreadsInfiniteQueryOptions } from "@/lib/workspace/query-options";
import {
  PROJECT_FOLDER_THREAD_PREVIEW_PAGINATION,
  PROJECT_FOLDER_THREAD_PREVIEW_PROFILE_KEY,
} from "@/sections/navigation/thread-pagination-profile";

export type ProjectThreadScope = {
  apiUrl: string;
  projectId: string;
};

type ProjectThreadDirectorySourcePage = Readonly<{
  hasMore: boolean;
  pageIndex: number;
  threads: readonly ChatThreadSummary[];
  visibleCount: number;
}>;

export type ProjectThreadDirectoryPage = Readonly<{
  nextCursor?: string;
  threads: ChatThreadSummary[];
}>;

type ProjectThreadDirectorySource = Readonly<{
  ensure: () => Promise<void>;
  loadMore: () => Promise<void>;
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
    pageIndex,
    threads: page,
    visibleCount: projectThreadPageVisibleCount(config, pageIndex),
  };
}

export class ProjectThreadDirectory {
  readonly #source: ProjectThreadDirectorySource;
  readonly #deliveredThreadIds = new Set<CanonicalThreadId>();
  readonly #projectedThreadIds = new Set<CanonicalThreadId>();
  #cursorGeneration = 0;
  #firstProcessedPage: readonly ChatThreadSummary[] | undefined;
  #hasMore = false;
  #nextCursor: string | undefined;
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
      this.#projectedThreadIds.clear();
      this.#hasMore = false;
    }
    this.#firstProcessedPage = firstPage;
  }

  #readAvailableThreads(): ChatThreadSummary[] {
    const threads: ChatThreadSummary[] = [];
    for (;;) {
      const page = this.#source.readPage(this.#processedPageCount);
      if (!page) {
        return threads;
      }
      let renderedFromPage = 0;
      for (const thread of page.threads) {
        if (this.#projectedThreadIds.has(thread.id)) {
          continue;
        }
        this.#projectedThreadIds.add(thread.id);
        renderedFromPage += 1;
        if (!this.#deliveredThreadIds.has(thread.id)) {
          this.#deliveredThreadIds.add(thread.id);
          threads.push(thread);
        }
        if (renderedFromPage >= page.visibleCount) {
          break;
        }
      }
      this.#processedPageCount = page.pageIndex + 1;
      this.#hasMore = page.hasMore;
    }
  }

  async list(after?: string): Promise<ProjectThreadDirectoryPage> {
    if (after === undefined) {
      this.#deliveredThreadIds.clear();
      this.#firstProcessedPage = undefined;
      this.#projectedThreadIds.clear();
      this.#hasMore = false;
      this.#nextCursor = undefined;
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
      await this.#source.loadMore();
      this.#rewindReplacedPages();
      threads = this.#readAvailableThreads();
    }
    this.#nextCursor = this.#hasMore
      ? String(++this.#cursorGeneration)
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
      try {
        await queryClient.ensureInfiniteQueryData(options);
      } catch (error) {
        if (!(error instanceof CancelledError)) throw error;
        await queryClient.ensureInfiniteQueryData(options);
      }
    },
    loadMore: async () => {
      const observer = new InfiniteQueryObserver(queryClient, options);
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
  threads: ChatThreadSummary[],
  thread: ChatThreadSummary,
): ChatThreadSummary[] {
  return [thread, ...threads.filter((item) => item.id !== thread.id)];
}

function paginationForProfileKey(
  profileKey: unknown,
): ProjectThreadPaginationConfig | null {
  if (profileKey === "selectedHistory") {
    return SELECTED_PROJECT_THREAD_HISTORY_PAGINATION;
  }
  if (profileKey === PROJECT_FOLDER_THREAD_PREVIEW_PROFILE_KEY) {
    return PROJECT_FOLDER_THREAD_PREVIEW_PAGINATION;
  }
  return null;
}

export function projectThreadsFromCachedQueryData(
  data: unknown,
): ChatThreadSummary[] {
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
  return queryClient.getQueryData<ChatThread>(
    queryKeys.chatThread(apiUrl, threadId),
  );
}

export function findCachedProjectThreadSummary(
  queryClient: QueryClient,
  apiUrl: string,
  threadId: CanonicalThreadId,
): ChatThreadSummary | undefined {
  const singleThread = findCachedChatThread(queryClient, apiUrl, threadId);
  if (singleThread) return singleThread;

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
      queryClient.setQueryData<ChatThreadSummary[]>(queryKey, () => {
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
  const summary: ChatThreadSummary = {
    id: thread.id,
    project_id: thread.project_id,
    title: thread.title,
    updated_at: thread.updated_at,
  };
  for (const [queryKey, cachedData] of queryClient.getQueriesData<unknown>({
    queryKey: rootKey,
  })) {
    if (cachedData === undefined) {
      if (isProjectThreadsListQuery(queryKey, rootKey)) {
        queryClient.setQueryData<ChatThreadSummary[]>(queryKey, [summary]);
        continue;
      }
      const pagination = paginationForProfileKey(queryKey.at(-1));
      if (pagination) {
        queryClient.setQueryData<ProjectThreadInfiniteData>(
          queryKey,
          projectThreadInfiniteData(pagination, [summary]),
        );
      }
      continue;
    }
    if (Array.isArray(cachedData)) {
      if (!isProjectThreadsListQuery(queryKey, rootKey)) {
        continue;
      }
      queryClient.setQueryData<ChatThreadSummary[]>(queryKey, () =>
        upsertThreadInList(cachedData, summary),
      );
      continue;
    }

    if (!isProjectThreadInfiniteData(cachedData)) {
      continue;
    }
    const pagination = paginationForProfileKey(queryKey.at(-1));
    if (!pagination) continue;
    queryClient.setQueryData<ProjectThreadInfiniteData>(
      queryKey,
      prependProjectThreadToInfiniteData(pagination, cachedData, summary),
    );
  }
}

function renamedThreadSummary(
  thread: ChatThreadSummary,
  receipt: ChatThreadRenameReceipt,
): ChatThreadSummary {
  return {
    ...thread,
    title: receipt.title,
    updated_at: receipt.updated_at,
  };
}

/** Patch rename consumers without replacing cached workspace detail. */
export async function publishProjectThreadRename(
  queryClient: QueryClient,
  scope: ProjectThreadScope,
  receipt: ChatThreadRenameReceipt,
): Promise<void> {
  if (!hasProjectThreadScope(scope)) return;

  const rootKey = queryKeys.projectThreadsRoot(scope.apiUrl, scope.projectId);
  const detailKey = queryKeys.chatThread(scope.apiUrl, receipt.id);
  await Promise.all([
    queryClient.cancelQueries({ queryKey: rootKey }),
    queryClient.cancelQueries({ exact: true, queryKey: detailKey }),
  ]);
  for (const [queryKey, cachedData] of queryClient.getQueriesData<unknown>({
    queryKey: rootKey,
  })) {
    if (Array.isArray(cachedData)) {
      if (!isProjectThreadsListQuery(queryKey, rootKey)) continue;
      queryClient.setQueryData<ChatThreadSummary[]>(queryKey, () => {
        const target = cachedData.find((thread) => thread.id === receipt.id);
        if (!target) return cachedData;
        return upsertThreadInList(
          cachedData,
          renamedThreadSummary(target, receipt),
        );
      });
      continue;
    }
    if (!isProjectThreadInfiniteData(cachedData)) continue;
    const pagination = paginationForProfileKey(queryKey.at(-1));
    if (!pagination) continue;
    const target = cachedData.pages
      .flat()
      .find((thread) => thread.id === receipt.id);
    if (!target) continue;
    queryClient.setQueryData<ProjectThreadInfiniteData>(
      queryKey,
      prependProjectThreadToInfiniteData(
        pagination,
        cachedData,
        renamedThreadSummary(target, receipt),
      ),
    );
  }

  queryClient.setQueryData<ChatThread>(
    detailKey,
    (current) =>
      current
        ? {
            ...current,
            title: receipt.title,
            updated_at: receipt.updated_at,
          }
        : current,
  );
}

export async function publishProjectThread(
  queryClient: QueryClient,
  scope: ProjectThreadScope,
  thread: ChatThread,
): Promise<void> {
  if (!hasProjectThreadScope(scope)) {
    return;
  }

  await queryClient.cancelQueries({
    queryKey: queryKeys.projectThreadsRoot(scope.apiUrl, scope.projectId),
  });
  upsertProjectThread(queryClient, scope, thread);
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
