import test from "node:test";
import assert from "node:assert/strict";
import {
  CancelledError,
  dehydrate,
  hydrate,
  QueryClient,
  QueryObserver,
} from "@tanstack/react-query";

import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import type { ChatThread, ChatThreadSummary } from "@/lib/chat/types";
import {
  prependProjectThreadToInfiniteData,
  projectThreadPageHasContinuation,
  projectThreadPageVisibleCount,
  renderedProjectThreadsFromInfiniteData,
  type ProjectThreadInfiniteData,
  type ProjectThreadPaginationConfig,
} from "@/lib/chat/threads/pagination";
import { SELECTED_PROJECT_THREAD_HISTORY_PAGINATION } from "@/lib/chat/threads/history-cache";
import { PROJECT_FOLDER_THREAD_PREVIEW_PAGINATION } from "@/sections/navigation/thread-pagination-profile";
import { queryKeys } from "@/lib/query-keys";
import {
  invalidateProjectThreads,
  findCachedChatThread,
  findCachedProjectThreadSummary,
  ProjectThreadDirectory,
  publishProjectThread,
  publishProjectThreadRename,
  projectThreadDirectoryForQuery,
  projectThreadsFromCachedQueryData,
  removeProjectThread,
  upsertProjectThread,
} from "@/lib/chat/threads/list-cache";

const now = "2026-06-22T12:00:00.000Z";
const scope = { apiUrl: "http://api.test", projectId: "project-1" };

function threadFixture(
  id: string,
  projectId = scope.projectId,
): ChatThreadSummary {
  return {
    id: canonicalThreadId(id),
    project_id: projectId,
    title: id,
    updated_at: now,
  };
}

function fullThreadFixture(
  id: string,
  projectId = scope.projectId,
): ChatThread {
  return {
    ...threadFixture(id, projectId),
    workspaceState: {
      activeDocumentId: null,
      openDocumentIds: [],
      pageByDocumentId: {},
    },
  };
}

function directorySourcePage(
  pagination: ProjectThreadPaginationConfig,
  data: ProjectThreadInfiniteData | undefined,
  pageIndex: number,
) {
  const page = data?.pages[pageIndex];
  if (!page) return undefined;
  return {
    hasMore:
      pageIndex + 1 < data.pages.length ||
      projectThreadPageHasContinuation(pagination, page, pageIndex),
    pageIndex,
    threads: page,
    visibleCount: projectThreadPageVisibleCount(pagination, pageIndex),
  };
}

function inspectionCountingPage(
  threads: ChatThreadSummary[],
  inspect: () => void,
): ChatThreadSummary[] {
  return new Proxy(threads, {
    get(target, property, receiver) {
      if (property !== Symbol.iterator) {
        return Reflect.get(target, property, receiver);
      }
      return function* () {
        for (const thread of target) {
          inspect();
          yield thread;
        }
      };
    },
  });
}

test("projectThreadsFromCachedQueryData reads list and infinite thread caches", () => {
  const threads = [threadFixture("thread-1"), threadFixture("thread-2")];
  const infiniteData: ProjectThreadInfiniteData = {
    pageParams: [
      { limit: 2, offset: 0 },
      { limit: 2, offset: 2 },
    ],
    pages: [[threads[0]], [threads[1]]],
  };

  assert.deepEqual(projectThreadsFromCachedQueryData(threads), threads);
  assert.deepEqual(projectThreadsFromCachedQueryData(infiniteData), threads);
  assert.deepEqual(projectThreadsFromCachedQueryData({}), []);
});

test("publishProjectThreadRename patches list and detail caches without replacing workspace state", async () => {
  const queryClient = new QueryClient();
  const detail = fullThreadFixture("thread-1");
  const listKey = queryKeys.projectThreads(scope.apiUrl, scope.projectId);
  queryClient.setQueryData(listKey, [threadFixture("thread-1")]);
  queryClient.setQueryData(
    queryKeys.chatThread(scope.apiUrl, detail.id),
    detail,
  );

  await publishProjectThreadRename(queryClient, scope, {
    id: detail.id,
    title: "Renamed",
    updated_at: "2026-06-23T12:00:00.000Z",
  });

  assert.deepEqual(queryClient.getQueryData<ChatThreadSummary[]>(listKey), [
    {
      ...threadFixture("thread-1"),
      title: "Renamed",
      updated_at: "2026-06-23T12:00:00.000Z",
    },
  ]);
  assert.deepEqual(
    queryClient.getQueryData<ChatThread>(
      queryKeys.chatThread(scope.apiUrl, detail.id),
    ),
    {
      ...detail,
      title: "Renamed",
      updated_at: "2026-06-23T12:00:00.000Z",
      workspaceState: detail.workspaceState,
    },
  );
});

test("publishProjectThreadRename fences a stale detail read before applying the receipt", async () => {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false, staleTime: 0 } },
  });
  const detail = fullThreadFixture("thread-1");
  const detailKey = queryKeys.chatThread(scope.apiUrl, detail.id);
  queryClient.setQueryData(detailKey, detail);

  let staleSignal: AbortSignal | undefined;
  let resolveStale!: (thread: ChatThread) => void;
  const staleResponse = new Promise<ChatThread>((resolve) => {
    resolveStale = resolve;
  });
  const staleFetch = queryClient.fetchQuery({
    queryFn: ({ signal }) => {
      staleSignal = signal;
      return staleResponse;
    },
    queryKey: detailKey,
  });
  const staleOutcome = staleFetch.then(
    () => "resolved",
    (error) => (error instanceof CancelledError ? "cancelled" : "failed"),
  );
  assert.equal(queryClient.getQueryState(detailKey)?.fetchStatus, "fetching");

  await publishProjectThreadRename(queryClient, scope, {
    id: detail.id,
    title: "Receipt title",
    updated_at: "2026-06-23T12:00:00.000Z",
  });
  assert.equal(staleSignal?.aborted, true);
  resolveStale({ ...detail, title: "Stale title" });
  assert.ok(["cancelled", "resolved"].includes(await staleOutcome));
  assert.deepEqual(queryClient.getQueryData<ChatThread>(detailKey), {
    ...detail,
    title: "Receipt title",
    updated_at: "2026-06-23T12:00:00.000Z",
    workspaceState: detail.workspaceState,
  });
});

test("list summaries never masquerade as full cached thread detail", () => {
  const queryClient = new QueryClient();
  const summary = threadFixture("thread-1");
  queryClient.setQueryData(
    queryKeys.projectThreads(scope.apiUrl, scope.projectId),
    [summary],
  );

  assert.equal(
    findCachedChatThread(queryClient, scope.apiUrl, summary.id),
    undefined,
  );
  assert.equal(
    findCachedProjectThreadSummary(queryClient, scope.apiUrl, summary.id),
    summary,
  );

  const detail = fullThreadFixture("thread-1");
  queryClient.setQueryData(
    queryKeys.chatThread(scope.apiUrl, detail.id),
    detail,
  );
  assert.equal(
    findCachedChatThread(queryClient, scope.apiUrl, detail.id),
    detail,
  );
});

test("removeProjectThread updates matching caches without mutating source data", () => {
  const queryClient = new QueryClient();
  const key = queryKeys.projectThreads(scope.apiUrl, scope.projectId);
  const threadId = canonicalThreadId("thread-1");
  const singleThreadKey = queryKeys.chatThread(scope.apiUrl, threadId);
  const infiniteKey = queryKeys.projectThreadsInfinite(
    scope.apiUrl,
    scope.projectId,
    "folderPreview",
  );
  const threads = [threadFixture("thread-1"), threadFixture("thread-2")];
  const infiniteData: ProjectThreadInfiniteData = {
    pageParams: [
      { limit: 2, offset: 0 },
      { limit: 2, offset: 1 },
    ],
    pages: [[threads[0], threads[1]], [threads[0]]],
  };

  queryClient.setQueryData(singleThreadKey, threads[0]);
  queryClient.setQueryData(key, threads);
  queryClient.setQueryData(infiniteKey, infiniteData);
  removeProjectThread(queryClient, scope, canonicalThreadId("missing"));

  assert.deepEqual(queryClient.getQueryData(singleThreadKey), threads[0]);
  assert.deepEqual(queryClient.getQueryData(key), threads);
  assert.deepEqual(queryClient.getQueryData(infiniteKey), infiniteData);

  removeProjectThread(queryClient, scope, threadId);

  assert.equal(queryClient.getQueryData(singleThreadKey), undefined);
  assert.deepEqual(queryClient.getQueryData(key), [threads[1]]);
  assert.deepEqual(queryClient.getQueryData(infiniteKey), {
    ...infiniteData,
    pages: [[threads[1]], []],
  });
  assert.deepEqual(threads, [
    threadFixture("thread-1"),
    threadFixture("thread-2"),
  ]);
  assert.deepEqual(infiniteData.pages, [
    [threads[0], threads[1]],
    [threads[0]],
  ]);
});

test("removeProjectThread leaves missing cache entries missing", () => {
  const queryClient = new QueryClient();

  removeProjectThread(queryClient, scope, canonicalThreadId("thread-1"));

  assert.equal(
    queryClient.getQueryData(
      queryKeys.projectThreads(scope.apiUrl, scope.projectId),
    ),
    undefined,
  );
});

test("invalidateProjectThreads targets the scoped query prefix", async (t) => {
  const queryClient = new QueryClient();
  const invalidations: unknown[] = [];
  t.mock.method(
    queryClient,
    "invalidateQueries",
    (filters: unknown, options: unknown) => {
      invalidations.push([filters, options]);
      return Promise.resolve();
    },
  );

  await invalidateProjectThreads(queryClient, scope);

  assert.deepEqual(invalidations, [
    [
      {
        queryKey: queryKeys.projectThreadsRoot(scope.apiUrl, scope.projectId),
      },
      { throwOnError: true },
    ],
  ]);
});

test("invalidateProjectThreads rejects a failed active refetch", async () => {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false, staleTime: Infinity } },
  });
  const queryKey = queryKeys.projectThreads(scope.apiUrl, scope.projectId);
  const failure = new Error("Project thread refetch failed.");
  queryClient.setQueryData(queryKey, [threadFixture("thread-1")]);
  const observer = new QueryObserver(queryClient, {
    queryFn: async () => {
      throw failure;
    },
    queryKey,
  });
  const unsubscribe = observer.subscribe(() => undefined);

  try {
    await assert.rejects(
      invalidateProjectThreads(queryClient, scope),
      (error) => error === failure,
    );
  } finally {
    unsubscribe();
  }
});

test("project thread directory hydrates every cached page and loads one bounded continuation without duplicates", async () => {
  const pagination = {
    appendLimit: 3,
    appendVisibleCount: 2,
    initialLimit: 3,
    initialVisibleCount: 2,
  };
  const key = queryKeys.projectThreadsInfinite(
    scope.apiUrl,
    scope.projectId,
    "directory-test",
  );
  const first = threadFixture("thread-1");
  const second = threadFixture("thread-2");
  const third = threadFixture("thread-3");
  const fourth = threadFixture("thread-4");
  const fifth = threadFixture("thread-5");
  const sixth = threadFixture("thread-6");
  const serverQueryClient = new QueryClient();
  serverQueryClient.setQueryData<ProjectThreadInfiniteData>(key, {
    pageParams: [
      { limit: 3, offset: 0 },
      { limit: 3, offset: 2 },
    ],
    pages: [
      [first, second, third],
      [third, fourth, fifth],
    ],
  });
  const queryClient = new QueryClient();
  hydrate(queryClient, dehydrate(serverQueryClient));
  let initialFetches = 0;
  let continuationFetches = 0;
  const readPage = (pageIndex: number) =>
    directorySourcePage(
      pagination,
      queryClient.getQueryData<ProjectThreadInfiniteData>(key),
      pageIndex,
    );
  const directory = new ProjectThreadDirectory({
    ensure: async () => {
      await queryClient.ensureInfiniteQueryData({
        getNextPageParam: () => undefined,
        initialPageParam: { limit: 3, offset: 0 },
        queryFn: async () => {
          initialFetches += 1;
          return [] as ChatThreadSummary[];
        },
        queryKey: key,
      });
    },
    loadMore: async () => {
      continuationFetches += 1;
      const current = queryClient.getQueryData<ProjectThreadInfiniteData>(key);
      assert.ok(current);
      queryClient.setQueryData<ProjectThreadInfiniteData>(key, {
        pageParams: [...current.pageParams, { limit: 3, offset: 4 }],
        pages: [...current.pages, [fifth, sixth]],
      });
    },
    readPage,
  });

  const initial = await directory.list();
  assert.deepEqual(
    initial.threads.map((thread) => thread.id),
    [first.id, second.id, third.id, fourth.id],
  );
  assert.ok(initial.nextCursor);
  assert.equal(initialFetches, 0);
  assert.equal(continuationFetches, 0);

  const continuation = await directory.list(initial.nextCursor);
  assert.deepEqual(
    continuation.threads.map((thread) => thread.id),
    [fifth.id, sixth.id],
  );
  assert.equal(continuation.nextCursor, undefined);
  assert.equal(continuationFetches, 1);
});

test("project thread directory publishes a page loaded by the shared cache exactly once", async () => {
  const pagination = {
    appendLimit: 2,
    appendVisibleCount: 1,
    initialLimit: 2,
    initialVisibleCount: 1,
  };
  const first = threadFixture("thread-1");
  const second = threadFixture("thread-2");
  const key = queryKeys.projectThreadsInfinite(
    scope.apiUrl,
    scope.projectId,
    "shared-page-test",
  );
  const queryClient = new QueryClient();
  queryClient.setQueryData<ProjectThreadInfiniteData>(key, {
    pageParams: [{ limit: 2, offset: 0 }],
    pages: [[first, second]],
  });
  let bridgeFetches = 0;
  const readPage = (pageIndex: number) =>
    directorySourcePage(
      pagination,
      queryClient.getQueryData<ProjectThreadInfiniteData>(key),
      pageIndex,
    );
  const directory = new ProjectThreadDirectory({
    ensure: async () => undefined,
    loadMore: async () => {
      bridgeFetches += 1;
    },
    readPage,
  });
  const initial = await directory.list();
  assert.deepEqual(initial.threads, [first]);
  assert.ok(initial.nextCursor);

  queryClient.setQueryData<ProjectThreadInfiniteData>(key, {
    pageParams: [
      { limit: 2, offset: 0 },
      { limit: 2, offset: 1 },
    ],
    pages: [[first, second], [second]],
  });
  const cachedContinuation = await directory.list(initial.nextCursor);

  assert.deepEqual(cachedContinuation.threads, [second]);
  assert.equal(cachedContinuation.nextCursor, undefined);
  assert.equal(bridgeFetches, 0);
});

test("project thread directory retries a failed continuation with the same cursor", async () => {
  const pagination = {
    appendLimit: 2,
    appendVisibleCount: 1,
    initialLimit: 2,
    initialVisibleCount: 1,
  };
  const first = threadFixture("thread-1");
  const second = threadFixture("thread-2");
  const pages: ChatThreadSummary[][] = [[first, second]];
  let continuationAttempts = 0;
  const directory = new ProjectThreadDirectory({
    ensure: async () => undefined,
    loadMore: async () => {
      continuationAttempts += 1;
      if (continuationAttempts === 1) {
        throw new Error("Continuation temporarily failed.");
      }
      pages.push([second]);
    },
    readPage: (pageIndex) => {
      const page = pages[pageIndex];
      return page
        ? {
            hasMore: pageIndex + 1 < pages.length || pageIndex === 0,
            pageIndex,
            threads: page,
            visibleCount:
              pageIndex === 0
                ? pagination.initialVisibleCount
                : pagination.appendVisibleCount,
          }
        : undefined;
    },
  });

  const initial = await directory.list();
  assert.deepEqual(initial.threads, [first]);
  assert.ok(initial.nextCursor);
  await assert.rejects(
    directory.list(initial.nextCursor),
    /Continuation temporarily failed/,
  );

  const retried = await directory.list(initial.nextCursor);
  assert.deepEqual(retried.threads, [second]);
  assert.equal(retried.nextCursor, undefined);
  assert.equal(continuationAttempts, 2);
});

test("query-backed directory reuses hydrated data and requests only bounded continuation pages", async (t) => {
  const profile = {
    key: "bounded-directory-test",
    pagination: {
      appendLimit: 2,
      appendVisibleCount: 1,
      initialLimit: 2,
      initialVisibleCount: 1,
    },
  };
  const first = threadFixture("thread-1");
  const second = threadFixture("thread-2");
  const third = threadFixture("thread-3");
  const key = queryKeys.projectThreadsInfinite(
    scope.apiUrl,
    scope.projectId,
    profile.key,
  );
  const serverQueryClient = new QueryClient();
  serverQueryClient.setQueryData<ProjectThreadInfiniteData>(key, {
    pageParams: [{ limit: 2, offset: 0 }],
    pages: [[first, second]],
  });
  const queryClient = new QueryClient();
  hydrate(queryClient, dehydrate(serverQueryClient));
  const requests: URL[] = [];
  const originalFetch = globalThis.fetch;
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    requests.push(url);
    const offset = Number(url.searchParams.get("offset"));
    return Response.json(offset === 1 ? [second, third] : [third]);
  };
  const directory = projectThreadDirectoryForQuery(queryClient, scope, profile);

  const initial = await directory.list();
  assert.deepEqual(initial.threads, [first]);
  assert.ok(initial.nextCursor);
  assert.equal(requests.length, 0);

  const secondPage = await directory.list(initial.nextCursor);
  assert.deepEqual(secondPage.threads, [second]);
  assert.ok(secondPage.nextCursor);
  const finalPage = await directory.list(secondPage.nextCursor);
  assert.deepEqual(finalPage.threads, [third]);
  assert.equal(finalPage.nextCursor, undefined);
  assert.deepEqual(
    requests.map((url) => ({
      limit: url.searchParams.get("limit"),
      offset: url.searchParams.get("offset"),
    })),
    [
      { limit: "2", offset: "1" },
      { limit: "2", offset: "2" },
    ],
  );
});

test("query-backed directory advances offsets from page parameters across duplicate boundaries", async (t) => {
  const profile = {
    key: "duplicate-offset-test",
    pagination: {
      appendLimit: 3,
      appendVisibleCount: 2,
      initialLimit: 3,
      initialVisibleCount: 2,
    },
  };
  const first = threadFixture("a");
  const second = threadFixture("b");
  const third = threadFixture("c");
  const fourth = threadFixture("d");
  const key = queryKeys.projectThreadsInfinite(
    scope.apiUrl,
    scope.projectId,
    profile.key,
  );
  const queryClient = new QueryClient();
  queryClient.setQueryData<ProjectThreadInfiniteData>(key, {
    pageParams: [{ limit: 3, offset: 0 }],
    pages: [[first, second, third]],
  });
  const requests: Array<{ limit: number; offset: number }> = [];
  const originalFetch = globalThis.fetch;
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    const limit = Number(url.searchParams.get("limit"));
    const offset = Number(url.searchParams.get("offset"));
    requests.push({ limit, offset });
    return Response.json(
      offset === 2 ? [second, third, second] : [third, fourth],
    );
  };
  const directory = projectThreadDirectoryForQuery(queryClient, scope, profile);

  const initial = await directory.list();
  assert.deepEqual(initial.threads, [first, second]);
  assert.ok(initial.nextCursor);

  const duplicateBoundary = await directory.list(initial.nextCursor);
  assert.deepEqual(duplicateBoundary.threads, [third]);
  assert.ok(duplicateBoundary.nextCursor);

  const finalPage = await directory.list(duplicateBoundary.nextCursor);
  assert.deepEqual(finalPage.threads, [fourth]);
  assert.equal(finalPage.nextCursor, undefined);
  assert.deepEqual(requests, [
    { limit: 3, offset: 2 },
    { limit: 3, offset: 4 },
  ]);
});

test("query-backed directory retries one Strict Mode cancellation at its cache boundary", async (t) => {
  const profile = {
    key: "cancelled-initial-load-test",
    pagination: {
      appendLimit: 2,
      appendVisibleCount: 1,
      initialLimit: 2,
      initialVisibleCount: 1,
    },
  };
  const first = threadFixture("strict-retry");
  const queryClient = new QueryClient();
  const originalFetch = globalThis.fetch;
  let requests = 0;
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async () => {
    requests += 1;
    if (requests === 1) throw new CancelledError();
    return Response.json([first]);
  };

  const directory = projectThreadDirectoryForQuery(queryClient, scope, profile);
  assert.deepEqual(await directory.list(), {
    threads: [first],
  });
  assert.equal(requests, 2);
});

test("project thread directory keeps moved duplicates and replacement sentinels in canonical order", async () => {
  const pagination = {
    appendLimit: 3,
    appendVisibleCount: 2,
    initialLimit: 3,
    initialVisibleCount: 2,
  };
  const first = threadFixture("a");
  const second = threadFixture("b");
  const third = threadFixture("c");
  const fourth = threadFixture("d");
  const fifth = threadFixture("e");
  const sixth = threadFixture("f");
  const key = queryKeys.projectThreadsInfinite(
    scope.apiUrl,
    scope.projectId,
    "replacement-rewind-test",
  );
  const queryClient = new QueryClient();
  queryClient.setQueryData<ProjectThreadInfiniteData>(key, {
    pageParams: [
      { limit: 3, offset: 0 },
      { limit: 3, offset: 2 },
    ],
    pages: [
      [first, second, third],
      [third, fourth, fifth],
    ],
  });
  const readPage = (pageIndex: number) =>
    directorySourcePage(
      pagination,
      queryClient.getQueryData<ProjectThreadInfiniteData>(key),
      pageIndex,
    );
  let continuationRequests = 0;
  const directory = new ProjectThreadDirectory({
    ensure: async () => undefined,
    loadMore: async () => {
      continuationRequests += 1;
      const current = queryClient.getQueryData<ProjectThreadInfiniteData>(key);
      assert.ok(current);
      queryClient.setQueryData<ProjectThreadInfiniteData>(key, {
        pageParams: [...current.pageParams, { limit: 3, offset: 4 }],
        pages: [...current.pages, [fourth, sixth]],
      });
    },
    readPage,
  });

  const initial = await directory.list();
  assert.deepEqual(initial.threads, [first, second, third, fourth]);
  assert.ok(initial.nextCursor);

  queryClient.setQueryData<ProjectThreadInfiniteData>(key, {
    pageParams: [
      { limit: 3, offset: 0 },
      { limit: 3, offset: 2 },
    ],
    pages: [
      [second, third, fourth],
      [first, fifth, sixth],
    ],
  });

  const repaired = await directory.list(initial.nextCursor);
  assert.deepEqual(repaired.threads, [fifth]);
  assert.ok(repaired.nextCursor);
  assert.equal(continuationRequests, 0);

  const continuation = await directory.list(repaired.nextCursor);
  assert.deepEqual(continuation.threads, [sixth]);
  assert.equal(continuation.nextCursor, undefined);
  assert.equal(continuationRequests, 1);
  assert.deepEqual(
    [...initial.threads, ...repaired.threads, ...continuation.threads],
    [first, second, third, fourth, fifth, sixth],
  );
});

test("canonical refetch after deletion uses query-owned continuation offsets", async (t) => {
  const profile = {
    key: "delete-repair-test",
    pagination: {
      appendLimit: 11,
      appendVisibleCount: 10,
      initialLimit: 51,
      initialVisibleCount: 50,
    },
  };
  const key = queryKeys.projectThreadsInfinite(
    scope.apiUrl,
    scope.projectId,
    profile.key,
  );
  const serverThreads = Array.from({ length: 62 }, (_, index) =>
    threadFixture(`thread-${index.toString().padStart(2, "0")}`),
  );
  const deleted = serverThreads[10]!;
  const survivors = serverThreads.filter((thread) => thread !== deleted);
  const queryClient = new QueryClient();
  queryClient.setQueryData<ProjectThreadInfiniteData>(key, {
    pageParams: [{ limit: 51, offset: 0 }],
    pages: [serverThreads.slice(0, 51)],
  });
  const requests: Array<{ limit: number; offset: number }> = [];
  const originalFetch = globalThis.fetch;
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    const limit = Number(url.searchParams.get("limit"));
    const offset = Number(url.searchParams.get("offset"));
    requests.push({ limit, offset });
    return Response.json(survivors.slice(offset, offset + limit));
  };
  const directory = projectThreadDirectoryForQuery(queryClient, scope, profile);

  const initial = await directory.list();
  assert.equal(initial.threads.length, 50);
  assert.ok(initial.nextCursor);

  removeProjectThread(queryClient, scope, deleted.id);
  queryClient.setQueryData<ProjectThreadInfiniteData>(key, {
    pageParams: [{ limit: 51, offset: 0 }],
    pages: [survivors.slice(0, 51)],
  });

  const repaired = await directory.list(initial.nextCursor);
  assert.deepEqual(repaired.threads, [survivors[49]]);
  assert.ok(repaired.nextCursor);

  const continuation = await directory.list(repaired.nextCursor);
  assert.deepEqual(continuation.threads, survivors.slice(50, 60));
  assert.ok(continuation.nextCursor);

  const finalPage = await directory.list(continuation.nextCursor);
  assert.deepEqual(finalPage.threads, survivors.slice(60));
  assert.equal(finalPage.nextCursor, undefined);

  assert.deepEqual(requests, [
    { limit: 11, offset: 50 },
    { limit: 11, offset: 60 },
  ]);
});

test("project thread directory inspects a linear number of threads across many pages", async () => {
  const threads = Array.from({ length: 250 }, (_, index) =>
    threadFixture(`linear-${index.toString().padStart(3, "0")}`),
  );
  let inspections = 0;
  const pages = Array.from(
    { length: Math.ceil(threads.length / 10) },
    (_, pageIndex) =>
      inspectionCountingPage(
        threads.slice(pageIndex * 10, pageIndex * 10 + 11),
        () => {
          inspections += 1;
        },
      ),
  );
  let availablePageCount = 1;
  const directory = new ProjectThreadDirectory({
    ensure: async () => undefined,
    loadMore: async () => {
      availablePageCount += 1;
    },
    readPage: (pageIndex) => {
      if (pageIndex >= availablePageCount) return undefined;
      const page = pages[pageIndex];
      assert.ok(page);
      return {
        hasMore: pageIndex + 1 < availablePageCount || page.length > 10,
        pageIndex,
        threads: page,
        visibleCount: 10,
      };
    },
  });

  const delivered: ChatThreadSummary[] = [];
  let page = await directory.list();
  delivered.push(...page.threads);
  while (page.nextCursor) {
    page = await directory.list(page.nextCursor);
    delivered.push(...page.threads);
  }

  assert.deepEqual(delivered, threads);
  assert.ok(inspections <= threads.length * 2);
});

test("project thread directory preserves order and rejects stale cursors across duplicate boundaries", async () => {
  const pagination = {
    appendLimit: 3,
    appendVisibleCount: 2,
    initialLimit: 3,
    initialVisibleCount: 2,
  };
  const [first, second, third, fourth, fifth] = [
    "first",
    "second",
    "third",
    "fourth",
    "fifth",
  ].map((id) => threadFixture(id));
  const pages = [
    [first!, second!, third!],
    [second!, third!, fourth!],
    [fourth!, fifth!],
  ];
  let availablePageCount = 1;
  const directory = new ProjectThreadDirectory({
    ensure: async () => undefined,
    loadMore: async () => {
      availablePageCount += 1;
    },
    readPage: (pageIndex) =>
      directorySourcePage(
        pagination,
        {
          pageParams: pages.slice(0, availablePageCount).map((_, index) => ({
            limit: 3,
            offset: index * 2,
          })),
          pages: pages.slice(0, availablePageCount),
        },
        pageIndex,
      ),
  });

  const initial = await directory.list();
  assert.deepEqual(initial.threads, [first, second]);
  assert.ok(initial.nextCursor);
  const continuation = await directory.list(initial.nextCursor);
  assert.deepEqual(continuation.threads, [third, fourth]);
  assert.ok(continuation.nextCursor);
  await assert.rejects(
    directory.list(initial.nextCursor),
    /directory cursor is stale/,
  );
  const finalPage = await directory.list(continuation.nextCursor);
  assert.deepEqual(finalPage.threads, [fifth]);
  assert.equal(finalPage.nextCursor, undefined);
});

test("project thread directory continues after a page with no unseen threads", async () => {
  const pagination = {
    appendLimit: 2,
    appendVisibleCount: 1,
    initialLimit: 2,
    initialVisibleCount: 1,
  };
  const first = threadFixture("first");
  const second = threadFixture("second");
  const pages = [[first, first], [first, first], [second]];
  let availablePageCount = 1;
  const directory = new ProjectThreadDirectory({
    ensure: async () => undefined,
    loadMore: async () => {
      availablePageCount += 1;
    },
    readPage: (pageIndex) =>
      directorySourcePage(
        pagination,
        {
          pageParams: pages.slice(0, availablePageCount).map((_, index) => ({
            limit: 2,
            offset: index,
          })),
          pages: pages.slice(0, availablePageCount),
        },
        pageIndex,
      ),
  });

  const initial = await directory.list();
  assert.deepEqual(initial.threads, [first]);
  const initialCursor = initial.nextCursor;
  assert.ok(initialCursor);

  const restarted = await directory.list();
  assert.deepEqual(restarted.threads, [first]);
  const firstCursor = restarted.nextCursor;
  assert.ok(firstCursor);
  assert.notEqual(firstCursor, initialCursor);
  await assert.rejects(
    directory.list(initialCursor),
    /directory cursor is stale/,
  );

  const emptyContinuation = await directory.list(firstCursor);
  assert.deepEqual(emptyContinuation.threads, []);
  const secondCursor = emptyContinuation.nextCursor;
  assert.ok(secondCursor);
  assert.notEqual(secondCursor, firstCursor);
  await assert.rejects(
    directory.list(firstCursor),
    /directory cursor is stale/,
  );
  const finalPage = await directory.list(secondCursor);
  assert.deepEqual(finalPage.threads, [second]);
  assert.equal(finalPage.nextCursor, undefined);

  const emptyDirectory = new ProjectThreadDirectory({
    ensure: async () => undefined,
    loadMore: async () => assert.fail("empty directory must not load more"),
    readPage: (pageIndex) =>
      directorySourcePage(
        pagination,
        { pageParams: [{ limit: 2, offset: 0 }], pages: [[]] },
        pageIndex,
      ),
  });
  assert.deepEqual(await emptyDirectory.list(), { threads: [] });
});

test("pagination-aware publication preserves the canonical prefix across sentinel pages", () => {
  const pagination = {
    appendLimit: 3,
    appendVisibleCount: 2,
    initialLimit: 3,
    initialVisibleCount: 2,
  };
  const [a, b, c, d, e, x] = ["a", "b", "c", "d", "e", "x"].map((id) =>
    threadFixture(id),
  );
  const data: ProjectThreadInfiniteData = {
    pageParams: [
      { limit: 3, offset: 0 },
      { limit: 3, offset: 2 },
    ],
    pages: [
      [a!, b!, c!],
      [c!, d!, e!],
    ],
  };

  const published = prependProjectThreadToInfiniteData(pagination, data, x!);

  assert.deepEqual(
    renderedProjectThreadsFromInfiniteData(pagination, published).map(
      ({ id }) => id,
    ),
    ["x", "a", "b", "c"],
  );
  assert.deepEqual(
    published.pages.map((page) => page.map(({ id }) => id)),
    [
      ["x", "a", "b"],
      ["b", "c", "d"],
    ],
  );
});

test("pagination-aware publication retains a terminal directory exactly once", () => {
  const pagination = {
    appendLimit: 3,
    appendVisibleCount: 2,
    initialLimit: 3,
    initialVisibleCount: 2,
  };
  const [a, b, c, d, x] = ["a", "b", "c", "d", "x"].map((id) =>
    threadFixture(id),
  );
  const data: ProjectThreadInfiniteData = {
    pageParams: [
      { limit: 3, offset: 0 },
      { limit: 3, offset: 2 },
    ],
    pages: [
      [a!, b!, c!],
      [c!, d!],
    ],
  };

  const published = prependProjectThreadToInfiniteData(pagination, data, x!);

  assert.deepEqual(
    renderedProjectThreadsFromInfiniteData(pagination, published).map(
      ({ id }) => id,
    ),
    ["x", "a", "b", "c", "d"],
  );
  assert.deepEqual(published.pageParams, [
    { limit: 3, offset: 0 },
    { limit: 3, offset: 2 },
    { limit: 3, offset: 4 },
  ]);
});

test("upsertProjectThread reflows production profiles and boundary duplicates", () => {
  const queryClient = new QueryClient();
  const selectedKey = queryKeys.projectThreadsInfinite(
    scope.apiUrl,
    scope.projectId,
    "selectedHistory",
  );
  const previewKey = queryKeys.projectThreadsInfinite(
    scope.apiUrl,
    scope.projectId,
    "folderPreview",
  );
  const threads = Array.from({ length: 62 }, (_, index) =>
    threadFixture(`thread-${index.toString().padStart(2, "0")}`),
  );
  queryClient.setQueryData<ProjectThreadInfiniteData>(selectedKey, {
    pageParams: [
      { limit: 51, offset: 0 },
      { limit: 11, offset: 50 },
    ],
    pages: [threads.slice(0, 51), threads.slice(50, 61)],
  });
  queryClient.setQueryData<ProjectThreadInfiniteData>(previewKey, {
    pageParams: [
      { limit: 6, offset: 0 },
      { limit: 11, offset: 5 },
    ],
    pages: [threads.slice(0, 6), threads.slice(5, 16)],
  });
  const renamed = { ...fullThreadFixture("thread-05"), title: "Renamed" };
  const forked = fullThreadFixture("thread-fork");

  upsertProjectThread(queryClient, scope, renamed);
  upsertProjectThread(queryClient, scope, forked);

  const selected =
    queryClient.getQueryData<ProjectThreadInfiniteData>(selectedKey);
  const preview =
    queryClient.getQueryData<ProjectThreadInfiniteData>(previewKey);
  assert.deepEqual(
    renderedProjectThreadsFromInfiniteData(
      SELECTED_PROJECT_THREAD_HISTORY_PAGINATION,
      selected,
    ).map(({ id }) => id),
    [
      "thread-fork",
      "thread-05",
      ...threads
        .slice(0, 59)
        .filter(({ id }) => id !== "thread-05")
        .map(({ id }) => id),
    ],
  );
  assert.deepEqual(
    renderedProjectThreadsFromInfiniteData(
      PROJECT_FOLDER_THREAD_PREVIEW_PAGINATION,
      preview,
    ).map(({ id }) => id),
    [
      "thread-fork",
      "thread-05",
      ...threads
        .slice(0, 14)
        .filter(({ id }) => id !== "thread-05")
        .map(({ id }) => id),
    ],
  );
  assert.equal(
    selected?.pages.flat().filter(({ id }) => id === "thread-49").length,
    2,
    "the canonical boundary overlap is preserved",
  );
});

test("publishProjectThread fences stale list reads before publishing every loaded page", async () => {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false, staleTime: 0 } },
  });
  const selectedKey = queryKeys.projectThreadsInfinite(
    scope.apiUrl,
    scope.projectId,
    "selectedHistory",
  );
  const previewKey = queryKeys.projectThreadsInfinite(
    scope.apiUrl,
    scope.projectId,
    "folderPreview",
  );
  const unrelatedKey = queryKeys.projectThreadsInfinite(
    scope.apiUrl,
    "project-2",
    "selectedHistory",
  );
  const old = threadFixture("old-thread");
  const created = fullThreadFixture("created-thread");
  const unrelated = threadFixture("unrelated-thread", "project-2");
  const selectedBefore: ProjectThreadInfiniteData = {
    pageParams: [{ limit: 51, offset: 0 }],
    pages: [[old, threadFixture("created-thread")]],
  };
  const previewBefore: ProjectThreadInfiniteData = {
    pageParams: [{ limit: 6, offset: 0 }],
    pages: [[old, threadFixture("created-thread")]],
  };
  queryClient.setQueryData(selectedKey, selectedBefore);
  queryClient.setQueryData(previewKey, previewBefore);
  queryClient.setQueryData<ProjectThreadInfiniteData>(unrelatedKey, {
    pageParams: [{ limit: 2, offset: 0 }],
    pages: [[unrelated]],
  });

  let resolveStale!: (threads: ChatThreadSummary[]) => void;
  let staleSignal: AbortSignal | undefined;
  const staleResponse = new Promise<ChatThreadSummary[]>((resolve) => {
    resolveStale = resolve;
  });
  const staleFetch = queryClient.fetchInfiniteQuery({
    getNextPageParam: () => undefined,
    initialPageParam: { limit: 2, offset: 0 },
    queryFn: ({ signal }) => {
      staleSignal = signal;
      return staleResponse;
    },
    queryKey: selectedKey,
  });
  const staleOutcome = staleFetch.then(
    () => "resolved",
    (error) => (error instanceof CancelledError ? "cancelled" : "failed"),
  );
  assert.equal(queryClient.getQueryState(selectedKey)?.fetchStatus, "fetching");

  await publishProjectThread(queryClient, scope, created);
  assert.equal(staleSignal?.aborted, true);
  const renamed = { ...created, title: "Renamed while stale" };
  await publishProjectThread(queryClient, scope, renamed);
  resolveStale([old]);

  assert.ok(["cancelled", "resolved"].includes(await staleOutcome));
  assert.deepEqual(
    queryClient.getQueryData<ProjectThreadInfiniteData>(selectedKey),
    {
      pageParams: selectedBefore.pageParams,
      pages: [
        [
          { ...threadFixture("created-thread"), title: "Renamed while stale" },
          old,
        ],
      ],
    },
  );
  assert.deepEqual(
    queryClient.getQueryData<ProjectThreadInfiniteData>(previewKey),
    {
      pageParams: previewBefore.pageParams,
      pages: [
        [
          { ...threadFixture("created-thread"), title: "Renamed while stale" },
          old,
        ],
      ],
    },
  );
  assert.deepEqual(
    queryClient.getQueryData<ProjectThreadInfiniteData>(unrelatedKey),
    {
      pageParams: [{ limit: 2, offset: 0 }],
      pages: [[unrelated]],
    },
  );

  const current = threadFixture("server-current");
  await queryClient.fetchInfiniteQuery({
    getNextPageParam: () => undefined,
    initialPageParam: { limit: 2, offset: 0 },
    queryFn: async () => [current],
    queryKey: selectedKey,
  });
  assert.deepEqual(
    queryClient.getQueryData<ProjectThreadInfiniteData>(selectedKey),
    {
      pageParams: [{ limit: 51, offset: 0 }],
      pages: [[current]],
    },
  );
});
