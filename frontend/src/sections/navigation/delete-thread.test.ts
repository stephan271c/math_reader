import test from "node:test";
import assert from "node:assert/strict";
import { QueryClient, QueryObserver } from "@tanstack/react-query";

import { queryKeys } from "@/lib/query-keys";
import type {
  ChatAnchorOverlayPageRead,
  ChatAnchorOverlayRead,
} from "@/lib/api/backend";
import type { ChatThread } from "@/lib/chat/types";
import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import { deleteThreadWithCache } from "./delete-thread";

const now = "2026-06-22T12:00:00.000Z";
const request = {
  apiUrl: "http://api.test",
  projectId: "project-1",
  threadId: canonicalThreadId("thread-1"),
};

function threadFixture(id: string, projectId = request.projectId): ChatThread {
  return {
    id: canonicalThreadId(id),
    project_id: projectId,
    title: id,
    updated_at: now,
    workspaceState: {
      activeDocumentId: null,
      openDocumentIds: [],
      pageByDocumentId: {},
    },
  };
}

function anchorFixture(id: string, threadId: string): ChatAnchorOverlayRead {
  return {
    id,
    pages: [],
    preview: "Open conversation",
    thread_id: threadId,
  };
}

function anchorPage(items: ChatAnchorOverlayRead[]): ChatAnchorOverlayPageRead {
  return { items, next_cursor: null };
}

test("deleteThreadWithCache deletes with captured scope and removes from that cache key", async (t) => {
  const queryClient = new QueryClient();
  const key = queryKeys.projectThreads(request.apiUrl, request.projectId);
  const singleThreadKey = queryKeys.chatThread(
    request.apiUrl,
    request.threadId,
  );
  const otherKey = queryKeys.projectThreads(request.apiUrl, "project-2");
  const anchorsKey = queryKeys.documentChatAnchors(
    request.apiUrl,
    "doc-1",
    0,
    0,
  );
  const messagesKey = queryKeys.threadMessages(
    request.apiUrl,
    request.threadId,
  );
  const otherThreadMessagesKey = queryKeys.threadMessages(
    request.apiUrl,
    canonicalThreadId("thread-2"),
  );
  const otherApiMessagesKey = queryKeys.threadMessages(
    "http://other-api.test",
    request.threadId,
  );
  const otherThread = threadFixture("thread-other", "project-2");
  const deleteCalls: Array<[string, string, string]> = [];
  const operations: string[] = [];
  let clearedThreadId = false;

  queryClient.setQueryData(key, [
    threadFixture("thread-1"),
    threadFixture("thread-2"),
  ]);
  queryClient.setQueryData(singleThreadKey, threadFixture("thread-1"));
  queryClient.setQueryData(otherKey, [otherThread]);
  queryClient.setQueryData(
    anchorsKey,
    anchorPage([
      anchorFixture("anchor-remove", request.threadId),
      anchorFixture("anchor-keep", "thread-2"),
    ]),
  );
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
  });

  assert.deepEqual(deleteCalls, [
    [request.apiUrl, request.projectId, request.threadId],
  ]);
  assert.ok(operations.indexOf("delete") < operations.indexOf("remove"));
  assert.ok(operations.indexOf("remove") < operations.indexOf("clear"));
  assert.deepEqual(queryClient.getQueryData(key), [threadFixture("thread-2")]);
  assert.equal(queryClient.getQueryData(singleThreadKey), undefined);
  assert.deepEqual(queryClient.getQueryData(otherKey), [otherThread]);
  assert.deepEqual(
    queryClient.getQueryData(anchorsKey),
    anchorPage([anchorFixture("anchor-keep", "thread-2")]),
  );
  assert.equal(queryClient.getQueryData(messagesKey), undefined);
  assert.deepEqual(queryClient.getQueryData(otherThreadMessagesKey), [
    { id: "message-keep" },
  ]);
  assert.deepEqual(queryClient.getQueryData(otherApiMessagesKey), [
    { id: "message-other-api" },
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
      queryKey: queryKeys.projectThreadsRoot(request.apiUrl, request.projectId),
    },
  ]);
});

test("deleteThreadWithCache rethrows backend delete error when error invalidation fails", async () => {
  const queryClient = new QueryClient();
  const deleteError = new Error("delete failed");
  const invalidationError = new Error("invalidation failed");
  const queryKey = queryKeys.projectThreads(request.apiUrl, request.projectId);
  queryClient.setQueryData(queryKey, [threadFixture("thread-1")]);
  const observer = new QueryObserver(queryClient, {
    queryFn: async () => {
      throw invalidationError;
    },
    queryKey,
    retry: false,
    staleTime: Infinity,
  });
  const unsubscribe = observer.subscribe(() => undefined);

  try {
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
        }),
      (error) => error === deleteError,
    );
  } finally {
    unsubscribe();
  }
});

test("deleteThreadWithCache attempts a failed post-delete refetch only once", async () => {
  const queryClient = new QueryClient();
  const queryKey = queryKeys.projectThreads(request.apiUrl, request.projectId);
  const refetchError = new Error("refetch failed");
  let deleteCalls = 0;
  let refetchCalls = 0;
  let clearedThreadId = false;
  queryClient.setQueryData(queryKey, [threadFixture("thread-1")]);
  const observer = new QueryObserver(queryClient, {
    queryFn: async () => {
      refetchCalls += 1;
      throw refetchError;
    },
    queryKey,
    retry: false,
    staleTime: Infinity,
  });
  const unsubscribe = observer.subscribe(() => undefined);

  try {
    await deleteThreadWithCache({
      clearThreadId: () => {
        clearedThreadId = true;
      },
      deleteThread: async () => {
        deleteCalls += 1;
      },
      getCurrentThreadId: () => request.threadId,
      queryClient,
      request,
    });

    assert.equal(deleteCalls, 1);
    assert.equal(refetchCalls, 1);
    assert.equal(clearedThreadId, true);
    assert.deepEqual(queryClient.getQueryData(queryKey), []);
  } finally {
    unsubscribe();
  }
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

  currentThreadId = canonicalThreadId("thread-2");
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
