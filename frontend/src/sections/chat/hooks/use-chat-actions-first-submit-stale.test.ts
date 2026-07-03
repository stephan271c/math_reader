import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { flushSync } from "react-dom";
import { act, waitFor } from "@testing-library/react";
import { toast } from "sonner";

import type { ChatRunContext } from "@/lib/chat-scope";
import { queryKeys } from "@/lib/query-keys";
import {
  apiUrl,
  assertProjectThreadAbsent,
  assertProjectThreadAbsentIfCacheExists,
  assertThreadCacheMissing,
  assertThreadMessageIds,
  createDeferred,
  createPublicRuntimeCapture,
  createQueryClient,
  defaultFetchResponse,
  emptyUiStream,
  finishedUiStream,
  humanMessage,
  initialWorkspaceData,
  installFetchMock,
  renderCapturedRuntime,
  requireRuntimeControls,
  runContext,
  streamRequestRecord,
  submitFirstMessageAndWaitForPending,
  switchToThreadAndWaitForMessages,
  threadFixture,
  waitForRuntimeControls,
  type ProjectControls,
  type PublicRuntimeCapture,
  type RouteControls,
  type StreamRequestRecord,
  type ThreadNavigationHandler,
} from "./use-chat-actions-test-utils";

function anchoredRunContext(): ChatRunContext {
  return {
    ...runContext("project-1"),
    selection: {
      document_id: "doc-1",
      pages: [{ page_index: 0, rects: [] }],
      sentence_indices: [2],
      source_offsets: { start: 5, end: 18 },
      text: "selected first prompt",
    },
  };
}

async function submitAnchoredFirstMessage(
  capture: PublicRuntimeCapture,
): Promise<void> {
  await submitFirstMessageAndWaitForPending(
    capture,
    humanMessage("human-first", "first prompt"),
    anchoredRunContext(),
  );
}

function createNoThreadNavigationGate(): {
  handler: ThreadNavigationHandler;
  isRequested: () => boolean;
  release: () => Promise<void>;
} {
  const releaseNavigation = createDeferred<void>();
  let navigationRequested = false;
  let navigationPromise: Promise<unknown> | null = null;

  return {
    handler: (nextThreadId, commit) => {
      if (nextThreadId !== null) {
        return commit(nextThreadId);
      }

      navigationRequested = true;
      navigationPromise = releaseNavigation.promise.then(() =>
        commit(nextThreadId),
      );
      return navigationPromise;
    },
    isRequested: () => navigationRequested,
    release: async () => {
      releaseNavigation.resolve();
      await navigationPromise;
    },
  };
}

async function resolveStaleThreadCreate(createThread: {
  promise: Promise<Response>;
  resolve: (value: Response) => void;
}): Promise<void> {
  await act(async () => {
    createThread.resolve(
      Response.json(threadFixture("thread-stale", "project-1")),
    );
    await createThread.promise;
  });
}

function assertNoStaleThreadSideEffects({
  anchorRequests,
  allowMissingProjectThreadCacheApiUrls = [],
  queryClient,
  streamRequests,
}: {
  anchorRequests: number;
  allowMissingProjectThreadCacheApiUrls?: string[];
  queryClient: ReturnType<typeof createQueryClient>;
  streamRequests: string[];
}): void {
  assertThreadCacheMissing(queryClient, "thread-stale", apiUrl);
  assertProjectThreadAbsent(queryClient, "project-1", "thread-stale", apiUrl);
  assert.equal(
    queryClient.getQueryData(queryKeys.documentChatAnchors(apiUrl, "doc-1")),
    undefined,
  );

  for (const cacheApiUrl of allowMissingProjectThreadCacheApiUrls) {
    assertThreadCacheMissing(queryClient, "thread-stale", cacheApiUrl);
    assertProjectThreadAbsentIfCacheExists(
      queryClient,
      "project-1",
      "thread-stale",
      cacheApiUrl,
    );
    assert.equal(
      queryClient.getQueryData(
        queryKeys.documentChatAnchors(cacheApiUrl, "doc-1"),
      ),
      undefined,
    );
  }
  assert.deepEqual(streamRequests, []);
  assert.equal(anchorRequests, 0);
}

test("first submit does not expose a thread resolved after project switch", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const createThread = createDeferred<Response>();
  const capture = createPublicRuntimeCapture();
  let anchorRequests = 0;
  const streamRequests: string[] = [];

  installFetchMock(t, (request) => {
    const url = new URL(request.url);

    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      return createThread.promise;
    }

    if (request.method === "POST" && url.pathname.includes("/runs/stream")) {
      streamRequests.push(url.pathname);
      return emptyUiStream();
    }

    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/documents/doc-1/chat-anchors"
    ) {
      anchorRequests += 1;
      return Response.json({});
    }

    const defaultResponse = defaultFetchResponse(request);
    if (defaultResponse) {
      return defaultResponse;
    }
    return new Response("Unexpected request", { status: 500 });
  });

  renderCapturedRuntime({ capture, initialData, queryClient });

  await waitForRuntimeControls(capture, { project: true });
  await submitAnchoredFirstMessage(capture);

  await act(async () => {
    flushSync(() => {
      capture.projectControls?.setProjectId("project-2");
    });
  });

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("projectId"), "project-2");
    assert.equal(capture.currentSearchParams.get("threadId"), null);
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
    assert.equal(capture.snapshots.at(-1)?.error, null);
    assert.deepEqual(capture.snapshots.at(-1)?.messages, []);
  });

  await resolveStaleThreadCreate(createThread);

  assertNoStaleThreadSideEffects({
    anchorRequests,
    queryClient,
    streamRequests,
  });
  assert.equal(capture.currentSearchParams.get("projectId"), "project-2");
  assert.equal(capture.currentSearchParams.get("threadId"), null);
  assert.equal(capture.snapshots.at(-1)?.isLoading, false);
  assert.equal(capture.snapshots.at(-1)?.error, null);
  assert.deepEqual(capture.snapshots.at(-1)?.messages, []);
});

test("first submit does not expose a thread resolved after thread switch", async (t) => {
  const initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-2", "project-1"),
  ]);
  const queryClient = createQueryClient(initialData);
  queryClient.setQueryData(queryKeys.threadMessages(apiUrl, "thread-2"), [
    humanMessage("human-visible", "visible prompt"),
  ]);
  const createThread = createDeferred<Response>();
  const capture = createPublicRuntimeCapture();
  let anchorRequests = 0;
  const streamRequests: string[] = [];

  installFetchMock(t, (request) => {
    const url = new URL(request.url);

    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      return createThread.promise;
    }

    if (request.method === "POST" && url.pathname.includes("/runs/stream")) {
      streamRequests.push(url.pathname);
      return emptyUiStream();
    }

    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/documents/doc-1/chat-anchors"
    ) {
      anchorRequests += 1;
      return Response.json({});
    }

    const defaultResponse = defaultFetchResponse(request);
    if (defaultResponse) {
      return defaultResponse;
    }
    return new Response("Unexpected request", { status: 500 });
  });

  renderCapturedRuntime({ capture, initialData, queryClient });

  await waitForRuntimeControls(capture, { route: true });
  await submitAnchoredFirstMessage(capture);
  await switchToThreadAndWaitForMessages(capture, "thread-2", [
    "human-visible",
  ]);

  await resolveStaleThreadCreate(createThread);

  assertNoStaleThreadSideEffects({
    anchorRequests,
    queryClient,
    streamRequests,
  });
  assert.equal(capture.currentSearchParams.get("threadId"), "thread-2");
  assert.equal(capture.snapshots.at(-1)?.isLoading, false);
  assert.equal(capture.snapshots.at(-1)?.error, null);
  assert.deepEqual(
    capture.snapshots.at(-1)?.messages.map((message) => message.id),
    ["human-visible"],
  );
});

test("first submit does not expose a thread resolved after API URL switch", async (t) => {
  const changedApiUrl = "http://api.changed.test";
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const createThread = createDeferred<Response>();
  const consoleErrors: unknown[][] = [];
  const toastCount = toast.getToasts().length;
  const capture = createPublicRuntimeCapture();
  let anchorRequests = 0;
  const streamRequests: string[] = [];
  const originalConsoleError = console.error;

  t.after(() => {
    console.error = originalConsoleError;
  });
  console.error = (...args: unknown[]) => {
    consoleErrors.push(args);
  };

  installFetchMock(t, (request) => {
    const url = new URL(request.url);

    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      return createThread.promise;
    }

    if (request.method === "POST" && url.pathname.includes("/runs/stream")) {
      streamRequests.push(url.pathname);
      return emptyUiStream();
    }

    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/documents/doc-1/chat-anchors"
    ) {
      anchorRequests += 1;
      return Response.json({});
    }

    const defaultResponse = defaultFetchResponse(request);
    if (defaultResponse) {
      return defaultResponse;
    }
    return new Response("Unexpected request", { status: 500 });
  });

  renderCapturedRuntime({ capture, initialData, queryClient });

  await waitForRuntimeControls(capture, { route: true });
  await submitAnchoredFirstMessage(capture);

  await act(async () => {
    capture.routeControls?.setApiUrl(changedApiUrl);
  });

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("apiUrl"), changedApiUrl);
    assert.equal(capture.currentSearchParams.get("projectId"), "project-1");
    assert.equal(capture.currentSearchParams.get("threadId"), null);
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
    assert.equal(capture.snapshots.at(-1)?.error, null);
    assert.deepEqual(capture.snapshots.at(-1)?.messages, []);
  });

  await resolveStaleThreadCreate(createThread);

  assertNoStaleThreadSideEffects({
    anchorRequests,
    allowMissingProjectThreadCacheApiUrls: [changedApiUrl],
    queryClient,
    streamRequests,
  });
  assert.equal(capture.currentSearchParams.get("apiUrl"), changedApiUrl);
  assert.equal(capture.currentSearchParams.get("projectId"), "project-1");
  assert.equal(capture.currentSearchParams.get("threadId"), null);
  assert.equal(capture.snapshots.at(-1)?.isLoading, false);
  assert.equal(capture.snapshots.at(-1)?.error, null);
  assert.deepEqual(capture.snapshots.at(-1)?.messages, []);
  assert.equal(toast.getToasts().length, toastCount);
  assert.equal(
    consoleErrors.some((args) => args[0] === "Chat request failed"),
    false,
  );
});

test("stale first stream completion does not clear newer first-submit restored text", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const oldStream = createDeferred<Response>();
  const secondCreateThread = createDeferred<Response>();
  const capture = createPublicRuntimeCapture();
  const streamRequests: StreamRequestRecord[] = [];
  let createRequestCount = 0;

  installFetchMock(t, (request) => {
    const url = new URL(request.url);

    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      createRequestCount += 1;
      return createRequestCount === 1
        ? Response.json(threadFixture("thread-old", "project-1"))
        : secondCreateThread.promise;
    }

    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-old/runs/stream"
    ) {
      streamRequests.push(streamRequestRecord(request));
      return oldStream.promise;
    }

    if (request.method === "POST" && url.pathname.includes("/runs/stream")) {
      streamRequests.push(streamRequestRecord(request));
      return emptyUiStream();
    }

    const defaultResponse = defaultFetchResponse(request);
    if (defaultResponse) {
      return defaultResponse;
    }
    return new Response("Unexpected request", { status: 500 });
  });

  renderCapturedRuntime({ capture, initialData, queryClient });

  await waitForRuntimeControls(capture, { route: true });
  await submitFirstMessageAndWaitForPending(
    capture,
    humanMessage("human-old", "old first prompt"),
    runContext("project-1"),
  );

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), "thread-old");
    assert.equal(streamRequests.length, 1);
    assert.equal(capture.snapshots.at(-1)?.isLoading, true);
  });

  await act(async () => {
    capture.routeControls?.setThreadId(null);
  });

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), null);
    assert.equal(streamRequests[0]?.signal.aborted, true);
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
    assert.equal(capture.snapshots.at(-1)?.error, null);
    assert.deepEqual(capture.snapshots.at(-1)?.messages, []);
  });

  await submitFirstMessageAndWaitForPending(
    capture,
    humanMessage("human-new", "new first prompt"),
    runContext("project-1"),
  );

  await act(async () => {
    requireRuntimeControls(capture.runtimeControls).stop();
  });

  await waitFor(() => {
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
    assert.equal(capture.snapshots.at(-1)?.error, null);
    assert.deepEqual(capture.snapshots.at(-1)?.messages, []);
  });
  assert.deepEqual(capture.restoredTexts, ["new first prompt"]);

  await act(async () => {
    oldStream.resolve(finishedUiStream("assistant-old-late"));
    secondCreateThread.resolve(
      Response.json(threadFixture("thread-new-late", "project-1")),
    );
    await Promise.all([oldStream.promise, secondCreateThread.promise]);
  });

  await waitFor(() => {
    assert.deepEqual(capture.restoredTexts, ["new first prompt"]);
    assert.equal(capture.currentSearchParams.get("threadId"), null);
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
    assert.equal(capture.snapshots.at(-1)?.error, null);
    assertThreadMessageIds(queryClient, "thread-old", ["human-old"]);
    assertThreadCacheMissing(queryClient, "thread-new-late");
  });
});

test("route-aborted first-submit anchor success does not patch anchor cache", async (t) => {
  const initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-2", "project-1"),
  ]);
  const queryClient = createQueryClient(initialData);
  queryClient.setQueryData(queryKeys.threadMessages(apiUrl, "thread-2"), [
    humanMessage("human-visible", "visible prompt"),
  ]);
  const anchorResponse = createDeferred<Response>();
  const streamResponse = createDeferred<Response>();
  const capture = createPublicRuntimeCapture();
  const streamRequests: StreamRequestRecord[] = [];
  let anchorRequests = 0;

  installFetchMock(t, (request) => {
    const url = new URL(request.url);

    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      return Response.json(threadFixture("thread-first", "project-1"));
    }

    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-first/runs/stream"
    ) {
      streamRequests.push(streamRequestRecord(request));
      return streamResponse.promise;
    }

    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/documents/doc-1/chat-anchors"
    ) {
      anchorRequests += 1;
      return anchorResponse.promise;
    }

    const defaultResponse = defaultFetchResponse(request);
    if (defaultResponse) {
      return defaultResponse;
    }
    return new Response("Unexpected request", { status: 500 });
  });

  renderCapturedRuntime({ capture, initialData, queryClient });

  await waitForRuntimeControls(capture, { route: true });
  await submitAnchoredFirstMessage(capture);

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), "thread-first");
    assert.equal(anchorRequests, 1);
    assert.equal(streamRequests.length, 1);
    assert.equal(capture.snapshots.at(-1)?.isLoading, true);
  });

  await act(async () => {
    capture.routeControls?.setThreadId("thread-2");
  });

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), "thread-2");
    assert.equal(streamRequests[0]?.signal.aborted, true);
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
    assert.deepEqual(
      capture.snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-visible"],
    );
  });

  await act(async () => {
    anchorResponse.resolve(
      Response.json({
        created_at: "2026-01-01T00:00:00.000Z",
        document_id: "doc-1",
        id: "anchor-route-aborted",
        message_id: "human-first",
        pages: [],
        selected_text: "selected first prompt",
        sentence_indices: [2],
        source_offsets: { start: 5, end: 18 },
        thread_id: "thread-first",
        updated_at: "2026-01-01T00:00:00.000Z",
      }),
    );
    await anchorResponse.promise;
  });

  assert.equal(
    queryClient.getQueryData(queryKeys.documentChatAnchors(apiUrl, "doc-1")),
    undefined,
  );

  await act(async () => {
    streamResponse.resolve(finishedUiStream("assistant-route-aborted-late"));
    await streamResponse.promise;
  });

  assert.equal(
    queryClient.getQueryData(queryKeys.documentChatAnchors(apiUrl, "doc-1")),
    undefined,
  );
});

test("stopped first-submit anchor success does not patch anchor cache before no-thread navigation settles", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const anchorResponse = createDeferred<Response>();
  const streamResponse = createDeferred<Response>();
  const capture = createPublicRuntimeCapture();
  const noThreadNavigation = createNoThreadNavigationGate();
  const streamRequests: StreamRequestRecord[] = [];
  let anchorRequests = 0;

  installFetchMock(t, (request) => {
    const url = new URL(request.url);

    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      return Response.json(threadFixture("thread-first", "project-1"));
    }

    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-first/runs/stream"
    ) {
      streamRequests.push(streamRequestRecord(request));
      return streamResponse.promise;
    }

    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/documents/doc-1/chat-anchors"
    ) {
      anchorRequests += 1;
      return anchorResponse.promise;
    }

    const defaultResponse = defaultFetchResponse(request);
    if (defaultResponse) {
      return defaultResponse;
    }
    return new Response("Unexpected request", { status: 500 });
  });

  renderCapturedRuntime({
    capture,
    initialData,
    onChatThreadNavigation: noThreadNavigation.handler,
    queryClient,
  });

  await waitForRuntimeControls(capture, { route: true });
  await submitAnchoredFirstMessage(capture);

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), "thread-first");
    assert.equal(anchorRequests, 1);
    assert.equal(streamRequests.length, 1);
    assert.equal(capture.snapshots.at(-1)?.isLoading, true);
  });

  await act(async () => {
    requireRuntimeControls(capture.runtimeControls).stop();
  });

  await waitFor(() => {
    assert.equal(noThreadNavigation.isRequested(), true);
    assert.equal(capture.currentSearchParams.get("threadId"), "thread-first");
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
    assert.equal(streamRequests[0]?.signal.aborted, true);
  });

  await act(async () => {
    anchorResponse.resolve(
      Response.json({
        created_at: "2026-01-01T00:00:00.000Z",
        document_id: "doc-1",
        id: "anchor-stopped",
        message_id: "human-first",
        pages: [],
        selected_text: "selected first prompt",
        sentence_indices: [2],
        source_offsets: { start: 5, end: 18 },
        thread_id: "thread-first",
        updated_at: "2026-01-01T00:00:00.000Z",
      }),
    );
    await anchorResponse.promise;
  });

  assert.equal(capture.currentSearchParams.get("threadId"), "thread-first");
  assert.equal(
    queryClient.getQueryData(queryKeys.documentChatAnchors(apiUrl, "doc-1")),
    undefined,
  );

  await act(async () => {
    await noThreadNavigation.release();
  });

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), null);
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
  });
  assert.equal(
    queryClient.getQueryData(queryKeys.documentChatAnchors(apiUrl, "doc-1")),
    undefined,
  );

  await act(async () => {
    streamResponse.resolve(finishedUiStream("assistant-stopped-late"));
    await streamResponse.promise;
  });

  assert.equal(
    queryClient.getQueryData(queryKeys.documentChatAnchors(apiUrl, "doc-1")),
    undefined,
  );
});

test("stopped first-submit anchor failure does not log or toast before no-thread navigation settles", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const anchorResponse = createDeferred<Response>();
  const streamResponse = createDeferred<Response>();
  const capture = createPublicRuntimeCapture();
  const consoleErrors: unknown[][] = [];
  const noThreadNavigation = createNoThreadNavigationGate();
  const streamRequests: StreamRequestRecord[] = [];
  const toastCount = toast.getToasts().length;
  const originalConsoleError = console.error;
  let anchorRequests = 0;

  t.after(() => {
    console.error = originalConsoleError;
  });
  console.error = (...args: unknown[]) => {
    consoleErrors.push(args);
  };

  installFetchMock(t, (request) => {
    const url = new URL(request.url);

    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      return Response.json(threadFixture("thread-first", "project-1"));
    }

    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-first/runs/stream"
    ) {
      streamRequests.push(streamRequestRecord(request));
      return streamResponse.promise;
    }

    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/documents/doc-1/chat-anchors"
    ) {
      anchorRequests += 1;
      return anchorResponse.promise;
    }

    const defaultResponse = defaultFetchResponse(request);
    if (defaultResponse) {
      return defaultResponse;
    }
    return new Response("Unexpected request", { status: 500 });
  });

  renderCapturedRuntime({
    capture,
    initialData,
    onChatThreadNavigation: noThreadNavigation.handler,
    queryClient,
  });

  await waitForRuntimeControls(capture, { route: true });
  await submitAnchoredFirstMessage(capture);

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), "thread-first");
    assert.equal(anchorRequests, 1);
    assert.equal(streamRequests.length, 1);
    assert.equal(capture.snapshots.at(-1)?.isLoading, true);
  });

  await act(async () => {
    requireRuntimeControls(capture.runtimeControls).stop();
  });

  await waitFor(() => {
    assert.equal(noThreadNavigation.isRequested(), true);
    assert.equal(capture.currentSearchParams.get("threadId"), "thread-first");
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
    assert.equal(streamRequests[0]?.signal.aborted, true);
  });

  await act(async () => {
    anchorResponse.reject(new Error("stopped anchor failed"));
    await anchorResponse.promise.catch(() => {});
  });

  assert.equal(capture.currentSearchParams.get("threadId"), "thread-first");
  assert.equal(toast.getToasts().length, toastCount);
  assert.equal(
    consoleErrors.some((args) => args[0] === "Failed to create chat anchor"),
    false,
  );

  await act(async () => {
    await noThreadNavigation.release();
  });

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), null);
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
    assert.equal(toast.getToasts().length, toastCount);
    assert.equal(
      consoleErrors.some((args) => args[0] === "Failed to create chat anchor"),
      false,
    );
  });

  await act(async () => {
    streamResponse.resolve(finishedUiStream("assistant-stopped-late"));
    await streamResponse.promise;
  });

  assert.equal(toast.getToasts().length, toastCount);
  assert.equal(
    consoleErrors.some((args) => args[0] === "Failed to create chat anchor"),
    false,
  );
});

const staleCreateFailureScopes = [
  {
    expectedFinalSearchParams: {
      apiUrl,
      projectId: "project-2",
      threadId: null,
    },
    name: "project switch",
    switchScope: async ({
      projectControls,
    }: {
      getCurrentSearchParams: () => URLSearchParams;
      projectControls: ProjectControls | null;
      routeControls: RouteControls | null;
    }) => {
      flushSync(() => {
        projectControls?.setProjectId("project-2");
      });
    },
  },
  {
    expectedFinalSearchParams: {
      apiUrl: "http://api.changed.test",
      projectId: "project-1",
      threadId: null,
    },
    name: "API URL switch",
    switchScope: async ({
      getCurrentSearchParams,
      routeControls,
    }: {
      getCurrentSearchParams: () => URLSearchParams;
      projectControls: ProjectControls | null;
      routeControls: RouteControls | null;
    }) => {
      routeControls?.setApiUrl("http://api.changed.test");
      await waitFor(() =>
        assert.equal(
          getCurrentSearchParams().get("apiUrl"),
          "http://api.changed.test",
        ),
      );
    },
  },
] as const;

for (const {
  expectedFinalSearchParams,
  name,
  switchScope,
} of staleCreateFailureScopes) {
  test(`stale first submit create failure after ${name} does not log or toast`, async (t) => {
    const initialData = initialWorkspaceData("project-1");
    const queryClient = createQueryClient(initialData);
    const createThread = createDeferred<Response>();
    const consoleErrors: unknown[][] = [];
    const toastCount = toast.getToasts().length;
    const capture = createPublicRuntimeCapture();
    const streamRequests: string[] = [];
    const originalConsoleError = console.error;

    t.after(() => {
      console.error = originalConsoleError;
    });
    console.error = (...args: unknown[]) => {
      consoleErrors.push(args);
    };
    installFetchMock(t, (request) => {
      const url = new URL(request.url);
      if (
        request.method === "POST" &&
        url.pathname === "/api/v1/projects/project-1/chat/threads"
      ) {
        return createThread.promise;
      }
      if (request.method === "POST" && url.pathname.includes("/runs/stream")) {
        streamRequests.push(url.pathname);
        return emptyUiStream();
      }
      const defaultResponse = defaultFetchResponse(request);
      if (defaultResponse) {
        return defaultResponse;
      }
      return new Response("Unexpected request", { status: 500 });
    });

    renderCapturedRuntime({ capture, initialData, queryClient });

    await waitForRuntimeControls(capture, { project: true, route: true });

    await submitFirstMessageAndWaitForPending(
      capture,
      humanMessage("human-first", "first prompt"),
      runContext("project-1"),
    );

    await act(async () => {
      await switchScope({
        getCurrentSearchParams: () => capture.currentSearchParams,
        projectControls: capture.projectControls,
        routeControls: capture.routeControls,
      });
      createThread.reject(new Error("stale create failed"));
      await createThread.promise.catch(() => {});
    });

    await waitFor(() => {
      assert.equal(capture.snapshots.at(-1)?.error, null);
      assert.equal(capture.snapshots.at(-1)?.isLoading, false);
      assert.deepEqual(capture.snapshots.at(-1)?.messages, []);
    });
    assert.deepEqual(streamRequests, []);
    assert.equal(
      capture.currentSearchParams.get("apiUrl"),
      expectedFinalSearchParams.apiUrl,
    );
    assert.equal(
      capture.currentSearchParams.get("projectId"),
      expectedFinalSearchParams.projectId,
    );
    assert.equal(
      capture.currentSearchParams.get("threadId"),
      expectedFinalSearchParams.threadId,
    );
    assert.equal(toast.getToasts().length, toastCount);
    assert.equal(
      consoleErrors.some((args) => args[0] === "Chat request failed"),
      false,
    );
  });
}
