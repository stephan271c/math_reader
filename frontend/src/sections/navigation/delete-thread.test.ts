import test from "node:test";
import assert from "node:assert/strict";
import { QueryClient } from "@tanstack/react-query";

import { queryKeys } from "@/lib/query-keys";
import type { DocumentChatAnchorRead } from "@/lib/backend-api";
import type { ChatThread } from "@/lib/chat-types";
import {
  deleteThreadWithCache,
  type DeleteThreadRequest,
} from "./delete-thread";

const now = "2026-06-22T12:00:00.000Z";
const request = {
  apiUrl: "http://api.test",
  projectId: "project-1",
  threadId: "thread-1",
};

const noopRetireRunsForThread = () => undefined;

function threadFixture(id: string, projectId = request.projectId): ChatThread {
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

test("deleteThreadWithCache deletes with captured scope and removes from that cache key", async (t) => {
  const queryClient = new QueryClient();
  const key = queryKeys.projectThreads(request.apiUrl, request.projectId);
  const singleThreadKey = queryKeys.chatThread(
    request.apiUrl,
    request.threadId,
  );
  const otherKey = queryKeys.projectThreads(request.apiUrl, "project-2");
  const anchorsKey = queryKeys.documentChatAnchors(request.apiUrl, "doc-1");
  const messagesKey = queryKeys.threadMessages(
    request.apiUrl,
    request.threadId,
  );
  const otherThreadMessagesKey = queryKeys.threadMessages(
    request.apiUrl,
    "thread-2",
  );
  const otherApiMessagesKey = queryKeys.threadMessages(
    "http://other-api.test",
    request.threadId,
  );
  const otherThread = threadFixture("thread-other", "project-2");
  const deleteCalls: Array<[string, string, string]> = [];
  const operations: string[] = [];
  const retiredScopes: DeleteThreadRequest[] = [];
  let clearedThreadId = false;

  queryClient.setQueryData(key, [
    threadFixture("thread-1"),
    threadFixture("thread-2"),
  ]);
  queryClient.setQueryData(singleThreadKey, threadFixture("thread-1"));
  queryClient.setQueryData(otherKey, [otherThread]);
  queryClient.setQueryData(anchorsKey, [
    anchorFixture("anchor-remove", request.threadId),
    anchorFixture("anchor-keep", "thread-2"),
  ]);
  queryClient.setQueryData(messagesKey, [{ id: "message-remove" }]);
  queryClient.setQueryData(otherThreadMessagesKey, [{ id: "message-keep" }]);
  queryClient.setQueryData(otherApiMessagesKey, [{ id: "message-other-api" }]);
  const removeQueries = queryClient.removeQueries.bind(queryClient);
  t.mock.method(
    queryClient,
    "removeQueries",
    (filters: Parameters<typeof removeQueries>[0]) => {
      operations.push("remove");
      return removeQueries(filters);
    },
  );

  await deleteThreadWithCache({
    clearThreadId: () => {
      operations.push("clear");
      clearedThreadId = true;
    },
    deleteThread: async (apiUrl, projectId, threadId) => {
      operations.push("delete");
      deleteCalls.push([apiUrl, projectId, threadId]);
    },
    getCurrentThreadId: () => request.threadId,
    queryClient,
    request,
    retireRunsForThread: (scope) => {
      operations.push("retire");
      retiredScopes.push(scope);
    },
  });

  assert.deepEqual(deleteCalls, [
    [request.apiUrl, request.projectId, request.threadId],
  ]);
  assert.deepEqual(retiredScopes, [request]);
  assert.equal(operations[0], "retire");
  assert.ok(operations.indexOf("retire") < operations.indexOf("delete"));
  assert.ok(operations.indexOf("delete") < operations.indexOf("remove"));
  assert.ok(operations.indexOf("remove") < operations.indexOf("clear"));
  assert.deepEqual(queryClient.getQueryData(key), [threadFixture("thread-2")]);
  assert.equal(queryClient.getQueryData(singleThreadKey), undefined);
  assert.deepEqual(queryClient.getQueryData(otherKey), [otherThread]);
  assert.deepEqual(queryClient.getQueryData(anchorsKey), [
    anchorFixture("anchor-keep", "thread-2"),
  ]);
  assert.equal(queryClient.getQueryData(messagesKey), undefined);
  assert.deepEqual(queryClient.getQueryData(otherThreadMessagesKey), [
    { id: "message-keep" },
  ]);
  assert.deepEqual(queryClient.getQueryData(otherApiMessagesKey), [
    { id: "message-other-api" },
  ]);
  assert.equal(clearedThreadId, true);
});

test("deleteThreadWithCache fails before backend and cache cleanup when run retirement fails", async (t) => {
  const queryClient = new QueryClient();
  const key = queryKeys.projectThreads(request.apiUrl, request.projectId);
  const messagesKey = queryKeys.threadMessages(
    request.apiUrl,
    request.threadId,
  );
  const retirementError = new Error("retirement failed");
  const deleteCalls: Array<[string, string, string]> = [];
  const invalidations: unknown[] = [];
  const removals: unknown[] = [];
  let clearedThreadId = false;

  queryClient.setQueryData(key, [
    threadFixture("thread-1"),
    threadFixture("thread-2"),
  ]);
  queryClient.setQueryData(messagesKey, [{ id: "message-remove" }]);
  t.mock.method(queryClient, "invalidateQueries", (filters: unknown) => {
    invalidations.push(filters);
    return Promise.resolve();
  });
  t.mock.method(queryClient, "removeQueries", (filters: unknown) => {
    removals.push(filters);
  });

  await assert.rejects(
    () =>
      deleteThreadWithCache({
        clearThreadId: () => {
          clearedThreadId = true;
        },
        deleteThread: async (apiUrl, projectId, threadId) => {
          deleteCalls.push([apiUrl, projectId, threadId]);
        },
        getCurrentThreadId: () => request.threadId,
        queryClient,
        request,
        retireRunsForThread: () => {
          throw retirementError;
        },
      }),
    (error) => error === retirementError,
  );

  assert.deepEqual(deleteCalls, []);
  assert.deepEqual(invalidations, []);
  assert.deepEqual(removals, []);
  assert.equal(clearedThreadId, false);
  assert.deepEqual(queryClient.getQueryData(key), [
    threadFixture("thread-1"),
    threadFixture("thread-2"),
  ]);
  assert.deepEqual(queryClient.getQueryData(messagesKey), [
    { id: "message-remove" },
  ]);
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
        retireRunsForThread: noopRetireRunsForThread,
      }),
    /delete failed/,
  );

  assert.deepEqual(invalidations, [
    {
      queryKey: queryKeys.projectThreadsRoot(request.apiUrl, request.projectId),
    },
  ]);
});

test("deleteThreadWithCache rethrows backend delete error when error invalidation fails", async (t) => {
  const queryClient = new QueryClient();
  const deleteError = new Error("delete failed");
  const invalidationError = new Error("invalidation failed");
  t.mock.method(queryClient, "invalidateQueries", () =>
    Promise.reject(invalidationError),
  );

  await assert.rejects(
    () =>
      deleteThreadWithCache({
        clearThreadId: () => undefined,
        deleteThread: async () => {
          throw deleteError;
        },
        getCurrentThreadId: () => request.threadId,
        queryClient,
        request,
        retireRunsForThread: noopRetireRunsForThread,
      }),
    (error) => error === deleteError,
  );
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
    retireRunsForThread: noopRetireRunsForThread,
  });

  currentThreadId = "thread-2";
  resolveDelete();
  await deletePromise;

  assert.equal(clearedThreadId, false);
});

test("deleteThreadWithCache rejects missing project scope before backend call", async () => {
  const queryClient = new QueryClient();
  const deleteCalls: Array<[string, string, string]> = [];

  await assert.rejects(
    () =>
      deleteThreadWithCache({
        clearThreadId: () => undefined,
        deleteThread: async (apiUrl, projectId, threadId) => {
          deleteCalls.push([apiUrl, projectId, threadId]);
        },
        getCurrentThreadId: () => request.threadId,
        queryClient,
        request: { ...request, projectId: "" },
        retireRunsForThread: noopRetireRunsForThread,
      }),
    /No active project is selected/,
  );

  assert.deepEqual(deleteCalls, []);
});

test("deleteThreadWithCache clears current route after successful delete even when query cleanup fails", async (t) => {
  const queryClient = new QueryClient();
  const deleteCalls: Array<[string, string, string]> = [];
  const invalidations: unknown[] = [];
  let clearedThreadId = false;

  t.mock.method(queryClient, "removeQueries", () => {
    throw new Error("query cleanup failed");
  });
  t.mock.method(queryClient, "invalidateQueries", (filters: unknown) => {
    invalidations.push(filters);
    return Promise.resolve();
  });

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
    retireRunsForThread: noopRetireRunsForThread,
  });

  assert.deepEqual(deleteCalls, [
    [request.apiUrl, request.projectId, request.threadId],
  ]);
  assert.equal(clearedThreadId, true);
  assert.deepEqual(invalidations, [
    {
      queryKey: queryKeys.projectThreadsRoot(request.apiUrl, request.projectId),
    },
  ]);
});

test("deleteThreadWithCache swallows route clear failure after cache invalidation", async (t) => {
  const queryClient = new QueryClient();
  const key = queryKeys.projectThreads(request.apiUrl, request.projectId);
  const invalidations: unknown[] = [];
  queryClient.setQueryData(key, [threadFixture("thread-1")]);
  t.mock.method(queryClient, "invalidateQueries", (filters: unknown) => {
    invalidations.push(filters);
    return Promise.resolve();
  });

  await deleteThreadWithCache({
    clearThreadId: () => {
      throw new Error("route cleanup failed");
    },
    deleteThread: async () => undefined,
    getCurrentThreadId: () => request.threadId,
    queryClient,
    request,
    retireRunsForThread: noopRetireRunsForThread,
  });

  assert.deepEqual(queryClient.getQueryData(key), []);
  assert.deepEqual(invalidations, [
    {
      queryKey: queryKeys.projectThreadsRoot(request.apiUrl, request.projectId),
    },
  ]);
});

test("deleteThreadWithCache patches captured cache without clearing route after scope changes", async () => {
  const queryClient = new QueryClient();
  const key = queryKeys.projectThreads(request.apiUrl, request.projectId);
  queryClient.setQueryData(key, [
    threadFixture("thread-1"),
    threadFixture("thread-2"),
  ]);
  let latestRouteScope = {
    apiUrl: request.apiUrl,
    projectId: request.projectId,
    threadId: request.threadId,
  };
  let resolveDelete: () => void = () => undefined;
  let clearedVisibleRoute = false;

  const deletePromise = deleteThreadWithCache({
    clearThreadId: () => {
      if (
        latestRouteScope.apiUrl !== request.apiUrl ||
        latestRouteScope.projectId !== request.projectId ||
        latestRouteScope.threadId !== request.threadId
      ) {
        return;
      }
      clearedVisibleRoute = true;
    },
    deleteThread: () =>
      new Promise<void>((resolve) => {
        resolveDelete = resolve;
      }),
    getCurrentThreadId: () => latestRouteScope.threadId,
    queryClient,
    request,
    retireRunsForThread: noopRetireRunsForThread,
  });

  latestRouteScope = {
    apiUrl: "http://api-b.test",
    projectId: "project-b",
    threadId: request.threadId,
  };
  resolveDelete();
  await deletePromise;

  assert.deepEqual(queryClient.getQueryData(key), [threadFixture("thread-2")]);
  assert.equal(clearedVisibleRoute, false);
});
