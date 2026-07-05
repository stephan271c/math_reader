import "@/test/dom-test-setup";

import test, { type TestContext } from "node:test";
import assert from "node:assert/strict";
import { flushSync } from "react-dom";
import { act, waitFor } from "@testing-library/react";
import { toast } from "sonner";

import type { ChatThread } from "@/lib/chat-types";
import { queryKeys } from "@/lib/query-keys";
import {
  apiUrl,
  assertProjectThreadAbsentIfCacheExists,
  assertProjectThreadPresent,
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
  renderRuntime,
  requireRuntimeControls,
  runContext,
  streamRequestRecord,
  submitFirstMessageAndWaitForPending,
  switchToThreadAndWaitForMessages,
  threadFixture,
  waitForRuntimeControls,
  type ProjectControls,
  type RouteControls,
  type RuntimeControls,
  type StreamRequestRecord,
} from "./use-chat-actions-test-utils";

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

function assertLateCreatedThreadSeeded({
  allowMissingProjectThreadCacheApiUrls = [],
  queryClient,
  streamRequests,
}: {
  allowMissingProjectThreadCacheApiUrls?: string[];
  queryClient: ReturnType<typeof createQueryClient>;
  streamRequests: string[];
}): void {
  assertThreadMessageIds(queryClient, "thread-stale", ["human-first"]);
  assertProjectThreadPresent(queryClient, "project-1", "thread-stale", apiUrl);

  for (const cacheApiUrl of allowMissingProjectThreadCacheApiUrls) {
    assertProjectThreadAbsentIfCacheExists(
      queryClient,
      "project-1",
      "thread-stale",
      cacheApiUrl,
    );
  }
  assert.deepEqual(streamRequests, [
    "/api/v1/chat/threads/thread-stale/runs/stream",
  ]);
}

function captureConsoleErrors(t: TestContext): unknown[][] {
  const originalConsoleError = console.error;
  const consoleErrors: unknown[][] = [];

  t.after(() => {
    console.error = originalConsoleError;
  });
  console.error = (...args: unknown[]) => {
    consoleErrors.push(args);
  };

  return consoleErrors;
}

async function assertWorkspacePatchFailureLoggedOnce(
  consoleErrors: unknown[][],
): Promise<void> {
  await waitFor(() => {
    assert.equal(
      consoleErrors.filter(
        (args) => args[0] === "Failed to persist initial thread workspace",
      ).length,
      1,
    );
  });
}

test("first submit does not expose a thread resolved after project switch", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const createThread = createDeferred<Response>();
  const capture = createPublicRuntimeCapture();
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

    const defaultResponse = defaultFetchResponse(request);
    if (defaultResponse) {
      return defaultResponse;
    }
    return new Response("Unexpected request", { status: 500 });
  });

  renderCapturedRuntime({ capture, initialData, queryClient });

  await waitForRuntimeControls(capture, { project: true });
  await submitFirstMessageAndWaitForPending(
    capture,
    humanMessage("human-first", "first prompt"),
    runContext("project-1"),
  );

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

  assertLateCreatedThreadSeeded({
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
    humanMessage("human-first", "first prompt"),
    runContext("project-1"),
  );
  await switchToThreadAndWaitForMessages(capture, "thread-2", [
    "human-visible",
  ]);

  await resolveStaleThreadCreate(createThread);

  assertLateCreatedThreadSeeded({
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

  await waitForRuntimeControls(capture, { route: true });
  await submitFirstMessageAndWaitForPending(
    capture,
    humanMessage("human-first", "first prompt"),
    runContext("project-1"),
  );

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

  assertLateCreatedThreadSeeded({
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
    assertThreadMessageIds(queryClient, "thread-old", [
      "human-old",
      "assistant-old-late",
    ]);
    assertThreadCacheMissing(queryClient, "thread-new-late");
  });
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

test("first submit restores a stale selected-thread refetch once without reverting later workspace patches", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const capturedWorkspaceState = {
    activeDocumentId: "captured-doc",
    openDocumentIds: ["captured-doc"],
    pageByDocumentId: { "captured-doc": 3 },
    schemaVersion: 1 as const,
  };
  const laterWorkspaceState = {
    activeDocumentId: "later-doc",
    openDocumentIds: ["later-doc"],
    pageByDocumentId: { "later-doc": 7 },
    schemaVersion: 1 as const,
  };
  let runtimeControls: RuntimeControls | null = null;
  let routeControls: RouteControls | null = null;
  let currentSearchParams = new URLSearchParams({
    apiUrl,
    assistantId: "assistant-1",
    projectId: "project-1",
  });
  let selectedThreadFetches = 0;

  installFetchMock(t, async (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      return Response.json(threadFixture("thread-first", "project-1"));
    }
    if (
      request.method === "PATCH" &&
      url.pathname === "/api/v1/chat/threads/thread-first/workspace-state"
    ) {
      return Response.json(capturedWorkspaceState);
    }
    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/chat/threads/thread-first"
    ) {
      selectedThreadFetches += 1;
      const workspaceState =
        selectedThreadFetches === 1
          ? threadFixture("thread-first", "project-1").workspaceState
          : laterWorkspaceState;
      return Response.json({
        ...threadFixture("thread-first", "project-1"),
        workspaceState,
      });
    }
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-first/runs/stream"
    ) {
      return finishedUiStream("assistant-first");
    }
    const defaultResponse = defaultFetchResponse(request);
    if (defaultResponse) {
      return defaultResponse;
    }
    return new Response("Unexpected request", { status: 500 });
  });

  renderRuntime({
    captureWorkspaceState: () => ({
      activeDocumentId: capturedWorkspaceState.activeDocumentId,
      openDocumentIds: capturedWorkspaceState.openDocumentIds,
      pageByDocumentId: capturedWorkspaceState.pageByDocumentId,
    }),
    initialData,
    initialSearchParams: new URLSearchParams({
      apiUrl,
      assistantId: "assistant-1",
      projectId: "project-1",
    }).toString(),
    onRuntimeControls: (controls) => {
      runtimeControls = controls;
    },
    onRouteControls: (controls) => {
      routeControls = controls;
    },
    onUrlUpdate: (event) => {
      currentSearchParams = new URLSearchParams(event.searchParams);
    },
    queryClient,
  });

  await waitFor(() => assert.ok(runtimeControls));
  await waitFor(() => assert.ok(routeControls));

  await act(async () => {
    runtimeControls?.submit(
      humanMessage("human-first", "first prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.equal(selectedThreadFetches, 1);
    assert.equal(currentSearchParams.get("threadId"), "thread-first");
    assert.deepEqual(
      queryClient.getQueryData<ChatThread>(
        queryKeys.chatThread(apiUrl, "thread-first"),
      )?.workspaceState,
      threadFixture("thread-first", "project-1").workspaceState,
    );
  });

  await act(async () => {
    queryClient.setQueryData<ChatThread | undefined>(
      queryKeys.chatThread(apiUrl, "thread-first"),
      (thread) =>
        thread ? { ...thread, workspaceState: laterWorkspaceState } : thread,
    );
  });

  assert.deepEqual(
    queryClient.getQueryData<ChatThread>(
      queryKeys.chatThread(apiUrl, "thread-first"),
    )?.workspaceState,
    laterWorkspaceState,
  );

  await act(async () => {
    routeControls?.setThreadId(null);
  });
  await waitFor(() => {
    assert.equal(currentSearchParams.get("threadId"), null);
    assert.equal(selectedThreadFetches, 1);
  });

  await act(async () => {
    routeControls?.setThreadId("thread-first");
  });

  await waitFor(() => {
    assert.equal(selectedThreadFetches, 2);
    assert.equal(currentSearchParams.get("threadId"), "thread-first");
    assert.deepEqual(
      queryClient.getQueryData<ChatThread>(
        queryKeys.chatThread(apiUrl, "thread-first"),
      )?.workspaceState,
      laterWorkspaceState,
    );
  });
});

test("first submit route cleanup releases captured workspace owner before selected-thread refetch completes", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const firstSelectedThreadRefetch = createDeferred<Response>();
  const capturedWorkspaceState = {
    activeDocumentId: "captured-doc",
    openDocumentIds: ["captured-doc"],
    pageByDocumentId: { "captured-doc": 3 },
    schemaVersion: 1 as const,
  };
  const staleWorkspaceState = {
    activeDocumentId: "stale-doc",
    openDocumentIds: ["stale-doc"],
    pageByDocumentId: { "stale-doc": 4 },
    schemaVersion: 1 as const,
  };
  const latestWorkspaceState = {
    activeDocumentId: "latest-doc",
    openDocumentIds: ["latest-doc"],
    pageByDocumentId: { "latest-doc": 9 },
    schemaVersion: 1 as const,
  };
  let runtimeControls: RuntimeControls | null = null;
  let routeControls: RouteControls | null = null;
  let currentSearchParams = new URLSearchParams({
    apiUrl,
    assistantId: "assistant-1",
    projectId: "project-1",
  });
  let selectedThreadFetches = 0;

  installFetchMock(t, (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      return Response.json(threadFixture("thread-first", "project-1"));
    }
    if (
      request.method === "PATCH" &&
      url.pathname === "/api/v1/chat/threads/thread-first/workspace-state"
    ) {
      return Response.json(capturedWorkspaceState);
    }
    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/chat/threads/thread-first"
    ) {
      selectedThreadFetches += 1;
      if (selectedThreadFetches === 1) {
        return firstSelectedThreadRefetch.promise;
      }
      return Response.json({
        ...threadFixture("thread-first", "project-1"),
        workspaceState: latestWorkspaceState,
      });
    }
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-first/runs/stream"
    ) {
      return finishedUiStream("assistant-first");
    }
    const defaultResponse = defaultFetchResponse(request);
    if (defaultResponse) {
      return defaultResponse;
    }
    return new Response("Unexpected request", { status: 500 });
  });

  renderRuntime({
    captureWorkspaceState: () => ({
      activeDocumentId: capturedWorkspaceState.activeDocumentId,
      openDocumentIds: capturedWorkspaceState.openDocumentIds,
      pageByDocumentId: capturedWorkspaceState.pageByDocumentId,
    }),
    initialData,
    initialSearchParams: currentSearchParams.toString(),
    onRuntimeControls: (controls) => {
      runtimeControls = controls;
    },
    onRouteControls: (controls) => {
      routeControls = controls;
    },
    onUrlUpdate: (event) => {
      currentSearchParams = new URLSearchParams(event.searchParams);
    },
    queryClient,
  });

  await waitFor(() => assert.ok(runtimeControls));
  await waitFor(() => assert.ok(routeControls));

  await act(async () => {
    runtimeControls?.submit(
      humanMessage("human-first", "first prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.equal(currentSearchParams.get("threadId"), "thread-first");
    assert.equal(selectedThreadFetches, 1);
    assert.deepEqual(
      queryClient.getQueryData<ChatThread>(
        queryKeys.chatThread(apiUrl, "thread-first"),
      )?.workspaceState,
      capturedWorkspaceState,
    );
  });

  await act(async () => {
    routeControls?.setThreadId(null);
  });
  await waitFor(() => {
    assert.equal(currentSearchParams.get("threadId"), null);
  });

  await act(async () => {
    firstSelectedThreadRefetch.resolve(
      Response.json({
        ...threadFixture("thread-first", "project-1"),
        workspaceState: staleWorkspaceState,
      }),
    );
    await firstSelectedThreadRefetch.promise;
  });

  await act(async () => {
    routeControls?.setThreadId("thread-first");
  });

  await waitFor(() => {
    assert.equal(currentSearchParams.get("threadId"), "thread-first");
    assert.equal(selectedThreadFetches, 2);
    assert.deepEqual(
      queryClient.getQueryData<ChatThread>(
        queryKeys.chatThread(apiUrl, "thread-first"),
      )?.workspaceState,
      latestWorkspaceState,
    );
  });
});

test("route-lagged first submits keep server-refetched workspace state per thread", async (t) => {
  const consoleErrors = captureConsoleErrors(t);
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const oldStream = createDeferred<Response>();
  const oldCapturedWorkspaceState = {
    activeDocumentId: "old-captured-doc",
    openDocumentIds: ["old-captured-doc"],
    pageByDocumentId: { "old-captured-doc": 4 },
    schemaVersion: 1 as const,
  };
  const newCapturedWorkspaceState = {
    activeDocumentId: "new-captured-doc",
    openDocumentIds: ["new-captured-doc"],
    pageByDocumentId: { "new-captured-doc": 8 },
    schemaVersion: 1 as const,
  };
  const latestOldWorkspaceState = {
    activeDocumentId: "old-latest-doc",
    openDocumentIds: ["old-latest-doc"],
    pageByDocumentId: { "old-latest-doc": 9 },
    schemaVersion: 1 as const,
  };
  let captureWorkspaceStateCalls = 0;
  let createRequestCount = 0;
  let currentSearchParams = new URLSearchParams({
    apiUrl,
    assistantId: "assistant-1",
    projectId: "project-1",
  });
  let runtimeControls: RuntimeControls | null = null;
  let routeControls: RouteControls | null = null;
  let selectedOldThreadFetches = 0;
  const streamSignals: AbortSignal[] = [];
  const threadWithWorkspaceState = (
    threadId: string,
    workspaceState: ChatThread["workspaceState"],
  ): ChatThread => ({
    ...threadFixture(threadId, "project-1"),
    workspaceState,
  });

  installFetchMock(t, (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      createRequestCount += 1;
      return Response.json(
        threadFixture(
          createRequestCount === 1 ? "thread-old" : "thread-new",
          "project-1",
        ),
      );
    }
    if (
      request.method === "PATCH" &&
      url.pathname === "/api/v1/chat/threads/thread-old/workspace-state"
    ) {
      return new Response(
        JSON.stringify({
          error: {
            code: "chat_workspace_state_invalid",
            details: { invalidDocumentIds: ["old-captured-doc"] },
            message: "Workspace patch rejected.",
            request_id: "req-old-workspace-rejected",
          },
        }),
        { headers: { "content-type": "application/json" }, status: 422 },
      );
    }
    if (
      request.method === "PATCH" &&
      url.pathname === "/api/v1/chat/threads/thread-new/workspace-state"
    ) {
      return Response.json(newCapturedWorkspaceState);
    }
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-old/runs/stream"
    ) {
      streamSignals.push(request.signal);
      return oldStream.promise;
    }
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-new/runs/stream"
    ) {
      streamSignals.push(request.signal);
      return finishedUiStream("assistant-new");
    }
    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/chat/threads/thread-old"
    ) {
      selectedOldThreadFetches += 1;
      return Response.json(
        threadWithWorkspaceState("thread-old", latestOldWorkspaceState),
      );
    }
    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/chat/threads/thread-new"
    ) {
      return Response.json(
        threadWithWorkspaceState("thread-new", newCapturedWorkspaceState),
      );
    }
    const defaultResponse = defaultFetchResponse(request);
    if (defaultResponse) {
      return defaultResponse;
    }
    return new Response("Unexpected request", { status: 500 });
  });

  renderRuntime({
    captureWorkspaceState: () => {
      captureWorkspaceStateCalls += 1;
      const workspaceState =
        captureWorkspaceStateCalls === 1
          ? oldCapturedWorkspaceState
          : newCapturedWorkspaceState;
      return {
        activeDocumentId: workspaceState.activeDocumentId,
        openDocumentIds: workspaceState.openDocumentIds,
        pageByDocumentId: workspaceState.pageByDocumentId,
      };
    },
    initialData,
    initialSearchParams: currentSearchParams.toString(),
    onChatThreadNavigation: (nextThreadId, commit) => {
      if (nextThreadId === "thread-old") {
        return new Promise(() => {});
      }
      return commit(nextThreadId);
    },
    onRuntimeControls: (controls) => {
      runtimeControls = controls;
    },
    onRouteControls: (controls) => {
      routeControls = controls;
    },
    onUrlUpdate: (event) => {
      currentSearchParams = new URLSearchParams(event.searchParams);
    },
    queryClient,
  });

  await waitFor(() => assert.ok(runtimeControls));
  await waitFor(() => assert.ok(routeControls));

  await act(async () => {
    runtimeControls?.submit(
      humanMessage("human-old", "old first prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.equal(createRequestCount, 1);
    assert.equal(currentSearchParams.get("threadId"), null);
    assert.equal(streamSignals.length, 1);
    assert.equal(streamSignals[0]?.aborted, false);
    assert.deepEqual(
      queryClient.getQueryData<ChatThread>(
        queryKeys.chatThread(apiUrl, "thread-old"),
      )?.workspaceState,
      oldCapturedWorkspaceState,
    );
  });
  await assertWorkspacePatchFailureLoggedOnce(consoleErrors);

  await act(async () => {
    runtimeControls?.startNewChat();
  });

  await act(async () => {
    runtimeControls?.submit(
      humanMessage("human-new", "new first prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.equal(createRequestCount, 2);
    assert.equal(streamSignals[0]?.aborted, false);
    assert.equal(streamSignals.length, 2);
    assert.equal(currentSearchParams.get("threadId"), "thread-new");
    assert.deepEqual(
      queryClient.getQueryData<ChatThread>(
        queryKeys.chatThread(apiUrl, "thread-new"),
      )?.workspaceState,
      newCapturedWorkspaceState,
    );
  });

  await act(async () => {
    routeControls?.setThreadId("thread-old");
  });

  await waitFor(() => {
    assert.equal(currentSearchParams.get("threadId"), "thread-old");
    assert.equal(selectedOldThreadFetches, 1);
    assert.deepEqual(
      queryClient.getQueryData<ChatThread>(
        queryKeys.chatThread(apiUrl, "thread-old"),
      )?.workspaceState,
      latestOldWorkspaceState,
    );
  });

  await act(async () => {
    oldStream.resolve(finishedUiStream("assistant-old-late"));
    await oldStream.promise;
  });
});
