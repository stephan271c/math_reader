import test from "node:test";
import assert from "node:assert/strict";
import { QueryClient } from "@tanstack/react-query";

import type { ChatThread } from "@/lib/chat-types";
import { queryKeys } from "@/lib/query-keys";
import {
  invalidateProjectThreads,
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
  };
}

test("upsertProjectThread places new and existing threads at the top", () => {
  const queryClient = new QueryClient();
  const key = queryKeys.projectThreads(scope.apiUrl, scope.projectId);
  const threadOne = threadFixture("thread-1");
  const threadTwo = threadFixture("thread-2");
  const threadOneUpdated = { ...threadOne, title: "Updated" };

  queryClient.setQueryData(key, [threadOne, threadTwo]);

  upsertProjectThread(queryClient, scope, threadOneUpdated);

  assert.deepEqual(queryClient.getQueryData(key), [
    threadOneUpdated,
    threadTwo,
  ]);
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
  const threads = [threadFixture("thread-1"), threadFixture("thread-2")];

  queryClient.setQueryData(key, threads);
  removeProjectThread(queryClient, scope, "missing");

  assert.equal(queryClient.getQueryData(key), threads);

  removeProjectThread(queryClient, scope, "thread-1");

  assert.deepEqual(queryClient.getQueryData(key), [threads[1]]);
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

test("invalidateProjectThreads targets the exact scoped key", async (t) => {
  const queryClient = new QueryClient();
  const invalidations: unknown[] = [];
  t.mock.method(queryClient, "invalidateQueries", (filters: unknown) => {
    invalidations.push(filters);
    return Promise.resolve();
  });

  await invalidateProjectThreads(queryClient, scope);

  assert.deepEqual(invalidations, [
    {
      exact: true,
      queryKey: queryKeys.projectThreads(scope.apiUrl, scope.projectId),
    },
  ]);
});
