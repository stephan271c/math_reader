import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { flushSync } from "react-dom";
import { act, waitFor } from "@testing-library/react";
import { toast } from "sonner";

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
  requireRuntimeControls,
  runContext,
  streamRequestRecord,
  submitFirstMessageAndWaitForPending,
  switchToThreadAndWaitForMessages,
  threadFixture,
  waitForRuntimeControls,
  type ProjectControls,
  type RouteControls,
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
