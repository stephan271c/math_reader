import test from "node:test";
import assert from "node:assert/strict";
import { QueryClient } from "@tanstack/react-query";

import { queryKeys } from "@/lib/query-keys";
import type { DocumentChatAnchorRead } from "@/lib/backend-api";
import type { ChatThread } from "@/lib/chat-types";
import { deleteThreadWithCache } from "./delete-thread";

const now = "2026-06-22T12:00:00.000Z";
const request = {
  apiUrl: "http://api.test",
  projectId: "project-1",
  threadId: "thread-1",
};

function threadFixture(id: string, projectId = request.projectId): ChatThread {
  return {
    created_at: now,
    id,
    preview: id,
    project_id: projectId,
    title: id,
    updated_at: now,
  };
}

function anchorFixture(id: string, threadId: string): DocumentChatAnchorRead {
  return {
    created_at: now,
    document_id: "doc-1",
    id,
    message_id: null,
    pages: [],
    selected_text: null,
    thread_id: threadId,
    updated_at: now,
  };
}

test("deleteThreadWithCache deletes with captured scope and removes from that cache key", async () => {
  const queryClient = new QueryClient();
  const key = queryKeys.projectThreads(request.apiUrl, request.projectId);
  const otherKey = queryKeys.projectThreads(request.apiUrl, "project-2");
  const anchorsKey = queryKeys.documentChatAnchors(request.apiUrl, "doc-1");
  const otherThread = threadFixture("thread-other", "project-2");
  const deleteCalls: Array<[string, string, string]> = [];
  let clearedThreadId = false;

  queryClient.setQueryData(key, [
    threadFixture("thread-1"),
    threadFixture("thread-2"),
  ]);
  queryClient.setQueryData(otherKey, [otherThread]);
  queryClient.setQueryData(anchorsKey, [
    anchorFixture("anchor-remove", request.threadId),
    anchorFixture("anchor-keep", "thread-2"),
  ]);

  await deleteThreadWithCache({
    clearThreadId: () => {
      clearedThreadId = true;
    },
    deleteThread: async (apiUrl, projectId, threadId) => {
      deleteCalls.push([apiUrl, projectId, threadId]);
    },
    getCurrentThreadId: () => request.threadId,
    queryClient,
    request,
  });

  assert.deepEqual(deleteCalls, [
    [request.apiUrl, request.projectId, request.threadId],
  ]);
  assert.deepEqual(queryClient.getQueryData(key), [threadFixture("thread-2")]);
  assert.deepEqual(queryClient.getQueryData(otherKey), [otherThread]);
  assert.deepEqual(queryClient.getQueryData(anchorsKey), [
    anchorFixture("anchor-keep", "thread-2"),
  ]);
  assert.equal(clearedThreadId, true);
});

test("deleteThreadWithCache invalidates only captured key on error", async (t) => {
  const queryClient = new QueryClient();
  const invalidations: unknown[] = [];
  t.mock.method(queryClient, "invalidateQueries", (filters: unknown) => {
    invalidations.push(filters);
    return Promise.resolve();
  });

  await assert.rejects(
    () =>
      deleteThreadWithCache({
        clearThreadId: () => undefined,
        deleteThread: async () => {
          throw new Error("delete failed");
        },
        getCurrentThreadId: () => request.threadId,
        queryClient,
        request,
      }),
    /delete failed/,
  );

  assert.deepEqual(invalidations, [
    {
      exact: true,
      queryKey: queryKeys.projectThreads(request.apiUrl, request.projectId),
    },
  ]);
});

test("deleteThreadWithCache does not clear a newer selected thread", async () => {
  const queryClient = new QueryClient();
  let currentThreadId = request.threadId;
  let resolveDelete: () => void = () => undefined;
  let clearedThreadId = false;
  const deletePromise = deleteThreadWithCache({
    clearThreadId: () => {
      clearedThreadId = true;
    },
    deleteThread: () =>
      new Promise<void>((resolve) => {
        resolveDelete = resolve;
    }),
    getCurrentThreadId: () => currentThreadId,
    queryClient,
    request,
  });

  currentThreadId = "thread-2";
  resolveDelete();
  await deletePromise;

  assert.equal(clearedThreadId, false);
});
