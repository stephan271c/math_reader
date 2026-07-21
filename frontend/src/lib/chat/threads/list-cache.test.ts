import test from "node:test";
import assert from "node:assert/strict";
import { QueryClient } from "@tanstack/react-query";

import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import type { ChatThread } from "@/lib/chat/types";
import type { ProjectThreadInfiniteData } from "@/lib/chat/threads/pagination";
import { queryKeys } from "@/lib/query-keys";
import {
  invalidateProjectThreads,
  projectThreadsFromCachedQueryData,
  removeProjectThread,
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
