import test from "node:test";
import assert from "node:assert/strict";
import {
  dehydrate,
  hydrate,
  QueryClient,
  QueryObserver,
} from "@tanstack/react-query";

import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import type { ChatThread } from "@/lib/chat/types";
import type { ProjectThreadInfiniteData } from "@/lib/chat/threads/pagination";
import { queryKeys } from "@/lib/query-keys";
import {
  invalidateProjectThreads,
  ProjectThreadDirectory,
  projectThreadDirectoryForQuery,
  projectThreadDirectorySnapshot,
  projectThreadsFromCachedQueryData,
  removeProjectThread,
  upsertProjectThread,
} from "@/lib/chat/threads/list-cache";

const now = "2026-06-22T12:00:00.000Z";
const scope = { apiUrl: "http://api.test", projectId: "project-1" };

function threadFixture(id: string, projectId = scope.projectId): ChatThread {
  return {
    created_at: now,
    id: canonicalThreadId(id),
    preview: id,
    project_id: projectId,
    title: id,
    updated_at: now,
    workspaceState: {
      activeDocumentId: null,
      openDocumentIds: [],
      pageByDocumentId: {},
      schemaVersion: 1,
    },
  };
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

test("removeProjectThread removes cached threads and preserves identity when unchanged", () => {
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
  assert.equal(queryClient.getQueryData(key), threads);
  assert.equal(queryClient.getQueryData(infiniteKey), infiniteData);

  removeProjectThread(queryClient, scope, threadId);

  assert.equal(queryClient.getQueryData(singleThreadKey), undefined);
  assert.deepEqual(queryClient.getQueryData(key), [threads[1]]);
  assert.deepEqual(queryClient.getQueryData(infiniteKey), {
    ...infiniteData,
    pages: [[threads[1]], []],
  });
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
  const read = () =>
    projectThreadDirectorySnapshot(
      pagination,
      queryClient.getQueryData<ProjectThreadInfiniteData>(key),
    );
  const directory = new ProjectThreadDirectory({
    ensure: async () => {
      const data = await queryClient.ensureInfiniteQueryData({
        getNextPageParam: () => undefined,
        initialPageParam: { limit: 3, offset: 0 },
        queryFn: async () => {
          initialFetches += 1;
          return [] as ChatThread[];
        },
        queryKey: key,
      });
      return projectThreadDirectorySnapshot(pagination, data);
    },
    loadMore: async () => {
      continuationFetches += 1;
      const current = queryClient.getQueryData<ProjectThreadInfiniteData>(key);
      assert.ok(current);
      queryClient.setQueryData<ProjectThreadInfiniteData>(key, {
        pageParams: [...current.pageParams, { limit: 3, offset: 4 }],
        pages: [...current.pages, [fifth, sixth]],
      });
      return read();
    },
    read,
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
  const read = () =>
    projectThreadDirectorySnapshot(
      pagination,
      queryClient.getQueryData<ProjectThreadInfiniteData>(key),
    );
  const directory = new ProjectThreadDirectory({
    ensure: async () => read(),
    loadMore: async () => {
      bridgeFetches += 1;
      return read();
    },
    read,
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

test("canonical refetch after deletion restores overfetched directory continuation", async () => {
  const pagination = {
    appendLimit: 11,
    appendVisibleCount: 10,
    initialLimit: 51,
    initialVisibleCount: 50,
  };
  const key = queryKeys.projectThreadsInfinite(
    scope.apiUrl,
    scope.projectId,
    "delete-repair-test",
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
  const read = () =>
    projectThreadDirectorySnapshot(
      pagination,
      queryClient.getQueryData<ProjectThreadInfiniteData>(key),
    );
  let nextOffset = 50;
  const directory = new ProjectThreadDirectory({
    ensure: async () => read(),
    loadMore: async () => {
      const current = queryClient.getQueryData<ProjectThreadInfiniteData>(key);
      assert.ok(current);
      const page = survivors.slice(nextOffset, nextOffset + 11);
      queryClient.setQueryData<ProjectThreadInfiniteData>(key, {
        pageParams: [...current.pageParams, { limit: 11, offset: nextOffset }],
        pages: [...current.pages, page],
      });
      nextOffset += 10;
      return read();
    },
    read,
  });

  const initial = await directory.list();
  assert.equal(initial.threads.length, 50);
  assert.ok(initial.nextCursor);

  removeProjectThread(queryClient, scope, deleted.id);
  assert.equal(read().hasMore, false);
  queryClient.setQueryData<ProjectThreadInfiniteData>(key, {
    pageParams: [{ limit: 51, offset: 0 }],
    pages: [survivors.slice(0, 51)],
  });
  assert.equal(read().hasMore, true);

  const delivered = initial.threads.filter(
    (thread) => thread.id !== deleted.id,
  );
  let cursor: string | undefined = initial.nextCursor;
  while (cursor) {
    const page = await directory.list(cursor);
    delivered.push(...page.threads);
    cursor = page.nextCursor;
  }

  assert.deepEqual(
    delivered.map((thread) => thread.id),
    survivors.map((thread) => thread.id),
  );
  assert.equal(new Set(delivered.map((thread) => thread.id)).size, 61);
});

test("upsertProjectThread publishes create, rename, and fork results to paginated owners", () => {
  const queryClient = new QueryClient();
  const key = queryKeys.projectThreadsInfinite(
    scope.apiUrl,
    scope.projectId,
    "selectedHistory",
  );
  const first = threadFixture("thread-1");
  queryClient.setQueryData<ProjectThreadInfiniteData>(key, {
    pageParams: [{ limit: 2, offset: 0 }],
    pages: [[first]],
  });
  const renamed = { ...first, title: "Renamed" };
  const forked = threadFixture("thread-fork");

  upsertProjectThread(queryClient, scope, renamed);
  upsertProjectThread(queryClient, scope, forked);

  assert.deepEqual(queryClient.getQueryData<ProjectThreadInfiniteData>(key), {
    pageParams: [{ limit: 2, offset: 0 }],
    pages: [[forked, renamed]],
  });
});
