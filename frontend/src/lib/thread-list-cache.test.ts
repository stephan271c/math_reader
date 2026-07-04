import test from "node:test";
import assert from "node:assert/strict";
import { QueryClient } from "@tanstack/react-query";

import type { ChatThread } from "@/lib/chat-types";
import {
  renderedProjectThreadsFromInfiniteData,
  type ProjectThreadInfiniteData,
} from "@/lib/project-thread-pagination";
import { queryKeys } from "@/lib/query-keys";
import {
  invalidateProjectThreads,
  patchCachedChatThreadWorkspaceState,
  removeProjectThread,
  upsertProjectThread,
} from "@/lib/thread-list-cache";

const now = "2026-06-22T12:00:00.000Z";
const scope = { apiUrl: "http://api.test", projectId: "project-1" };

function threadFixture(id: string, projectId = scope.projectId): ChatThread {
  return {
    created_at: now,
    id,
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

test("upsertProjectThread places new and existing threads at the top", () => {
  const queryClient = new QueryClient();
  const key = queryKeys.projectThreads(scope.apiUrl, scope.projectId);
  const infiniteKey = queryKeys.projectThreadsInfinite(
    scope.apiUrl,
    scope.projectId,
    "folderPreview",
  );
  const threadOne = threadFixture("thread-1");
  const threadTwo = threadFixture("thread-2");
  const threadThree = threadFixture("thread-3");
  const threadOneUpdated = { ...threadOne, title: "Updated" };
  const infiniteData: ProjectThreadInfiniteData = {
    pageParams: [
      { limit: 2, offset: 0, visibleCount: 1 },
      { limit: 2, offset: 1, visibleCount: 1 },
    ],
    pages: [
      [threadOne, threadTwo],
      [threadTwo, threadThree],
    ],
  };

  queryClient.setQueryData(key, [threadOne, threadTwo]);
  queryClient.setQueryData(infiniteKey, infiniteData);

  upsertProjectThread(queryClient, scope, threadOneUpdated);

  assert.deepEqual(queryClient.getQueryData(key), [
    threadOneUpdated,
    threadTwo,
  ]);
  assert.deepEqual(queryClient.getQueryData(infiniteKey), {
    ...infiniteData,
    pages: [
      [threadOneUpdated, threadTwo],
      [threadTwo, threadThree],
    ],
  });
});

test("upsertProjectThread re-pages infinite cache when inserting a new top thread", () => {
  const queryClient = new QueryClient();
  const infiniteKey = queryKeys.projectThreadsInfinite(
    scope.apiUrl,
    scope.projectId,
    "folderPreview",
  );
  const cachedThreads = Array.from({ length: 16 }, (_, index) =>
    threadFixture(`thread-${index}`),
  );
  const newThread = threadFixture("thread-new");
  const infiniteData: ProjectThreadInfiniteData = {
    pageParams: [
      { limit: 6, offset: 0, visibleCount: 5 },
      { limit: 11, offset: 5, visibleCount: 10 },
    ],
    pages: [cachedThreads.slice(0, 6), cachedThreads.slice(5, 16)],
  };

  queryClient.setQueryData(infiniteKey, infiniteData);

  upsertProjectThread(queryClient, scope, newThread);

  const updatedData =
    queryClient.getQueryData<ProjectThreadInfiniteData>(infiniteKey);
  assert.deepEqual(updatedData, {
    ...infiniteData,
    pages: [
      [newThread, ...cachedThreads.slice(0, 5)],
      cachedThreads.slice(4, 15),
    ],
  });
  assert.deepEqual(
    renderedProjectThreadsFromInfiniteData(updatedData).map(
      (thread) => thread.id,
    ),
    ["thread-new", ...cachedThreads.slice(0, 14).map((thread) => thread.id)],
  );
});

test("upsertProjectThread initializes missing cache entries", () => {
  const queryClient = new QueryClient();
  const thread = threadFixture("thread-1");

  upsertProjectThread(queryClient, scope, thread);

  assert.deepEqual(
    queryClient.getQueryData(
      queryKeys.projectThreads(scope.apiUrl, scope.projectId),
    ),
    [thread],
  );
});

test("patchCachedChatThreadWorkspaceState updates single, list, and infinite caches", () => {
  const queryClient = new QueryClient();
  const key = queryKeys.projectThreads(scope.apiUrl, scope.projectId);
  const infiniteKey = queryKeys.projectThreadsInfinite(
    scope.apiUrl,
    scope.projectId,
    "folderPreview",
  );
  const threadOne = threadFixture("thread-1");
  const threadTwo = threadFixture("thread-2");
  const workspaceState = {
    activeDocumentId: "doc-2",
    openDocumentIds: ["doc-1", "doc-2"],
    pageByDocumentId: { "doc-2": 5 },
    schemaVersion: 1 as const,
  };
  const infiniteData: ProjectThreadInfiniteData = {
    pageParams: [{ limit: 2, offset: 0, visibleCount: 1 }],
    pages: [[threadOne, threadTwo]],
  };

  queryClient.setQueryData(
    queryKeys.chatThread(scope.apiUrl, threadOne.id),
    threadOne,
  );
  queryClient.setQueryData(key, [threadOne, threadTwo]);
  queryClient.setQueryData(infiniteKey, infiniteData);

  patchCachedChatThreadWorkspaceState(
    queryClient,
    scope,
    threadOne.id,
    workspaceState,
  );

  assert.deepEqual(
    queryClient.getQueryData<ChatThread>(
      queryKeys.chatThread(scope.apiUrl, threadOne.id),
    )?.workspaceState,
    workspaceState,
  );
  assert.deepEqual(
    queryClient.getQueryData<ChatThread[]>(key)?.[0]?.workspaceState,
    workspaceState,
  );
  assert.deepEqual(
    queryClient.getQueryData<ProjectThreadInfiniteData>(infiniteKey)
      ?.pages[0]?.[0]?.workspaceState,
    workspaceState,
  );
});

test("upsertProjectThread rejects cross-project thread boundaries", () => {
  const queryClient = new QueryClient();

  assert.throws(
    () =>
      upsertProjectThread(
        queryClient,
        scope,
        threadFixture("thread-2", "project-2"),
      ),
    /Cannot add thread "thread-2" from project "project-2" to project "project-1"\./,
  );
});

test("removeProjectThread removes cached threads and preserves identity when unchanged", () => {
  const queryClient = new QueryClient();
  const key = queryKeys.projectThreads(scope.apiUrl, scope.projectId);
  const singleThreadKey = queryKeys.chatThread(scope.apiUrl, "thread-1");
  const infiniteKey = queryKeys.projectThreadsInfinite(
    scope.apiUrl,
    scope.projectId,
    "folderPreview",
  );
  const threads = [threadFixture("thread-1"), threadFixture("thread-2")];
  const infiniteData: ProjectThreadInfiniteData = {
    pageParams: [
      { limit: 2, offset: 0, visibleCount: 1 },
      { limit: 2, offset: 1, visibleCount: 1 },
    ],
    pages: [[threads[0], threads[1]], [threads[0]]],
  };

  queryClient.setQueryData(singleThreadKey, threads[0]);
  queryClient.setQueryData(key, threads);
  queryClient.setQueryData(infiniteKey, infiniteData);
  removeProjectThread(queryClient, scope, "missing");

  assert.deepEqual(queryClient.getQueryData(singleThreadKey), threads[0]);
  assert.equal(queryClient.getQueryData(key), threads);
  assert.equal(queryClient.getQueryData(infiniteKey), infiniteData);

  removeProjectThread(queryClient, scope, "thread-1");

  assert.equal(queryClient.getQueryData(singleThreadKey), undefined);
  assert.deepEqual(queryClient.getQueryData(key), [threads[1]]);
  assert.deepEqual(queryClient.getQueryData(infiniteKey), {
    ...infiniteData,
    pages: [[threads[1]], []],
  });
});

test("removeProjectThread leaves missing cache entries missing", () => {
  const queryClient = new QueryClient();

  removeProjectThread(queryClient, scope, "thread-1");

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
  t.mock.method(queryClient, "invalidateQueries", (filters: unknown) => {
    invalidations.push(filters);
    return Promise.resolve();
  });

  await invalidateProjectThreads(queryClient, scope);

  assert.deepEqual(invalidations, [
    {
      queryKey: queryKeys.projectThreadsRoot(scope.apiUrl, scope.projectId),
    },
  ]);
});
