import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { createElement } from "react";
import { act, render, waitFor } from "@testing-library/react";

import { queryKeys } from "@/lib/query-keys";
import {
  apiUrl,
  ChatActionsProbe,
  ChatRuntimeTestHarness,
  createDeferred,
  createPublicRuntimeCapture,
  createQueryClient,
  defaultFetchResponse,
  finishedUiStream,
  humanMessage,
  initialWorkspaceData,
  installFetchMock,
  renderCapturedRuntime,
  RuntimeTestFragment,
  runContext,
  submitNewThreadMessageAndWaitForPending,
  switchToThreadAndWaitForMessages,
  threadFixture,
  waitForRuntimeControls,
} from "./use-chat-actions-test-utils";

test("pending create completion uses the latest thread navigation interceptor", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const createThread = createDeferred<Response>();
  const capture = createPublicRuntimeCapture();
  const navigationInterceptors: string[] = [];

  installFetchMock(t, (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      return createThread.promise;
    }
    if (request.method === "POST" && url.pathname.endsWith("/runs/stream")) {
      return finishedUiStream("assistant-created");
    }
    return (
      defaultFetchResponse(request) ??
      new Response("Unexpected request", { status: 500 })
    );
  });

  const runtimeElement = (
    onChatThreadNavigation: (
      nextThreadId: string,
      commit: (nextThreadId: string) => Promise<unknown>,
    ) => Promise<unknown>,
  ) =>
    createElement(
      ChatRuntimeTestHarness,
      {
        initialSearchParams: new URLSearchParams({
          apiUrl,
          assistantId: "assistant-1",
          projectId: "project-1",
        }).toString(),
        onChatThreadNavigation,
        queryClient,
      },
      createElement(
        RuntimeTestFragment,
        null,
        createElement(ChatActionsProbe, {
          onControls: (controls) => {
            capture.runtimeControls = controls;
          },
          onSnapshot: (snapshot) => {
            capture.snapshots.push(snapshot);
          },
        }),
      ),
    );
  const view = render(
    runtimeElement(async () => {
      navigationInterceptors.push("initial");
    }),
  );
  await waitForRuntimeControls(capture);
  await submitNewThreadMessageAndWaitForPending(
    capture,
    humanMessage("human-first", "first prompt"),
    runContext("project-1"),
  );

  view.rerender(
    runtimeElement(async () => {
      navigationInterceptors.push("latest");
    }),
  );

  await act(async () => {
    createThread.resolve(
      Response.json(threadFixture("thread-created", "project-1")),
    );
    await createThread.promise;
  });

  await waitFor(() => {
    assert.deepEqual(navigationInterceptors, ["latest"]);
  });
});

test("project switch retains a late created thread without navigating or streaming", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const invalidatedQueryKeys: Array<readonly unknown[] | undefined> = [];
  const invalidateQueries = queryClient.invalidateQueries.bind(queryClient);
  t.mock.method(
    queryClient,
    "invalidateQueries",
    (filters: Parameters<typeof invalidateQueries>[0]) => {
      invalidatedQueryKeys.push(filters?.queryKey);
      return invalidateQueries(filters);
    },
  );
  const createThread = createDeferred<Response>();
  const capture = createPublicRuntimeCapture();
  const deletedPaths: string[] = [];
  const streamPaths: string[] = [];

  installFetchMock(t, (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      return createThread.promise;
    }
    if (request.method === "DELETE") {
      deletedPaths.push(url.pathname);
      return new Response(null, { status: 204 });
    }
    if (request.method === "POST" && url.pathname.endsWith("/runs/stream")) {
      streamPaths.push(url.pathname);
      return new Response("A retired create must not stream", { status: 500 });
    }
    return (
      defaultFetchResponse(request) ??
      new Response("Unexpected request", { status: 500 })
    );
  });

  renderCapturedRuntime({ capture, initialData, queryClient });
  await waitForRuntimeControls(capture, { project: true });
  await submitNewThreadMessageAndWaitForPending(
    capture,
    humanMessage("human-first", "first prompt"),
    runContext("project-1"),
  );

  await act(async () => {
    capture.projectControls?.setProjectId("project-2");
  });
  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("projectId"), "project-2");
    assert.deepEqual(capture.snapshots.at(-1)?.messages, []);
  });

  await act(async () => {
    createThread.resolve(
      Response.json(threadFixture("thread-late", "project-1")),
    );
    await createThread.promise;
  });

  await waitFor(() => assert.deepEqual(deletedPaths, []));
  assert.deepEqual(streamPaths, []);
  assert.deepEqual(
    invalidatedQueryKeys.at(-1),
    queryKeys.projectThreadsRoot(apiUrl, "project-1"),
  );
  assert.equal(
    queryClient.getQueryData(queryKeys.chatThread(apiUrl, "thread-late")),
    undefined,
  );
  assert.equal(capture.currentSearchParams.get("projectId"), "project-2");
});

test("thread switch retires a pending new-thread create before its response is visible", async (t) => {
  const initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-visible", "project-1"),
  ]);
  const queryClient = createQueryClient(initialData);
  const invalidatedQueryKeys: Array<readonly unknown[] | undefined> = [];
  const invalidateQueries = queryClient.invalidateQueries.bind(queryClient);
  t.mock.method(
    queryClient,
    "invalidateQueries",
    (filters: Parameters<typeof invalidateQueries>[0]) => {
      invalidatedQueryKeys.push(filters?.queryKey);
      return invalidateQueries(filters);
    },
  );
  queryClient.setQueryData(queryKeys.threadMessages(apiUrl, "thread-visible"), [
    humanMessage("human-visible", "visible prompt"),
  ]);
  const createThread = createDeferred<Response>();
  const capture = createPublicRuntimeCapture();
  let deleteCount = 0;
  let streamCount = 0;

  installFetchMock(t, (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      return createThread.promise;
    }
    if (request.method === "DELETE") {
      deleteCount += 1;
      return new Response(null, { status: 204 });
    }
    if (request.method === "POST" && url.pathname.endsWith("/runs/stream")) {
      streamCount += 1;
      return new Response("A retired create must not stream", { status: 500 });
    }
    return (
      defaultFetchResponse(request) ??
      new Response("Unexpected request", { status: 500 })
    );
  });

  renderCapturedRuntime({ capture, initialData, queryClient });
  await waitForRuntimeControls(capture, { route: true });
  await submitNewThreadMessageAndWaitForPending(
    capture,
    humanMessage("human-first", "first prompt"),
    runContext("project-1"),
  );
  await switchToThreadAndWaitForMessages(capture, "thread-visible", [
    "human-visible",
  ]);

  await act(async () => {
    createThread.resolve(
      Response.json(threadFixture("thread-late", "project-1")),
    );
    await createThread.promise;
  });

  await waitFor(() => assert.equal(deleteCount, 0));
  assert.equal(streamCount, 0);
  assert.deepEqual(
    invalidatedQueryKeys.at(-1),
    queryKeys.projectThreadsRoot(apiUrl, "project-1"),
  );
  assert.equal(capture.currentSearchParams.get("threadId"), "thread-visible");
  assert.deepEqual(
    capture.snapshots.at(-1)?.messages.map((message) => message.id),
    ["human-visible"],
  );
});

test("explicit reset retires same-scope ownership and retains the late created thread", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const firstCreateThread = createDeferred<Response>();
  const secondCreateThread = createDeferred<Response>();
  const capture = createPublicRuntimeCapture();
  const deletedPaths: string[] = [];
  const streamPaths: string[] = [];
  let createCount = 0;

  installFetchMock(t, (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      createCount += 1;
      return createCount === 1
        ? firstCreateThread.promise
        : secondCreateThread.promise;
    }
    if (request.method === "DELETE") {
      deletedPaths.push(url.pathname);
      return new Response(null, { status: 204 });
    }
    if (request.method === "POST" && url.pathname.endsWith("/runs/stream")) {
      streamPaths.push(url.pathname);
      return finishedUiStream("assistant-newer");
    }
    return (
      defaultFetchResponse(request) ??
      new Response("Unexpected request", { status: 500 })
    );
  });

  renderCapturedRuntime({ capture, initialData, queryClient });
  await waitForRuntimeControls(capture);
  await submitNewThreadMessageAndWaitForPending(
    capture,
    humanMessage("human-first", "first prompt"),
    runContext("project-1"),
  );

  await act(async () => {
    capture.runtimeControls?.resetForNewChat();
  });
  await waitFor(() => {
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
    assert.deepEqual(capture.snapshots.at(-1)?.messages, []);
  });
  assert.deepEqual(capture.restoredTexts, []);

  await submitNewThreadMessageAndWaitForPending(
    capture,
    humanMessage("human-newer", "newer prompt"),
    runContext("project-1"),
  );
  assert.equal(createCount, 2);

  await act(async () => {
    firstCreateThread.resolve(
      Response.json(threadFixture("thread-late", "project-1")),
    );
    await firstCreateThread.promise;
  });

  await waitFor(() => assert.deepEqual(deletedPaths, []));
  assert.equal(capture.currentSearchParams.get("threadId"), null);
  assert.equal(capture.snapshots.at(-1)?.isBusy, true);
  assert.deepEqual(capture.snapshots.at(-1)?.messages, []);
  assert.deepEqual(capture.restoredTexts, []);
  assert.deepEqual(streamPaths, []);
  assert.equal(
    queryClient.getQueryData(queryKeys.chatThread(apiUrl, "thread-late")),
    undefined,
  );
  assert.equal(
    queryClient.getQueryData(queryKeys.threadMessages(apiUrl, "thread-late")),
    undefined,
  );

  await act(async () => {
    secondCreateThread.resolve(
      Response.json(threadFixture("thread-newer", "project-1")),
    );
    await secondCreateThread.promise;
  });
  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), "thread-newer");
    assert.deepEqual(streamPaths, [
      "/api/v1/chat/threads/thread-newer/runs/stream",
    ]);
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
  });
});

test("stale new-thread create failure cannot restore text or surface on the new project", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const createThread = createDeferred<Response>();
  const capture = createPublicRuntimeCapture();

  installFetchMock(t, (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      return createThread.promise;
    }
    return (
      defaultFetchResponse(request) ??
      new Response("Unexpected request", { status: 500 })
    );
  });

  renderCapturedRuntime({ capture, initialData, queryClient });
  await waitForRuntimeControls(capture, { project: true });
  await submitNewThreadMessageAndWaitForPending(
    capture,
    humanMessage("human-first", "first prompt"),
    runContext("project-1"),
  );

  await act(async () => {
    capture.projectControls?.setProjectId("project-2");
  });
  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("projectId"), "project-2");
    assert.deepEqual(capture.snapshots.at(-1)?.messages, []);
  });

  await act(async () => {
    createThread.reject(new TypeError("obsolete network failure"));
    await createThread.promise.catch(() => {});
  });

  assert.deepEqual(capture.restoredTexts, []);
  assert.equal(capture.snapshots.at(-1)?.error, null);
  assert.equal(capture.currentSearchParams.get("projectId"), "project-2");
});

test("route lag stays non-cancellably busy and a background run failure only stales canonical messages", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const navigationRelease = createDeferred<void>();
  const capture = createPublicRuntimeCapture();
  const navigationRequests: Array<string | null> = [];
  let createCount = 0;
  let runCount = 0;
  const originalConsoleError = console.error;

  t.after(() => {
    console.error = originalConsoleError;
  });
  console.error = () => {};

  installFetchMock(t, (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      createCount += 1;
      return Response.json(threadFixture("thread-created", "project-1"));
    }
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-created/runs/stream"
    ) {
      runCount += 1;
      return new Response("generation failed", { status: 500 });
    }
    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/chat/threads/thread-created/messages"
    ) {
      return Response.json([]);
    }
    return (
      defaultFetchResponse(request) ??
      new Response("Unexpected request", { status: 500 })
    );
  });

  renderCapturedRuntime({
    capture,
    initialData,
    onChatThreadNavigation: async (nextThreadId, commit) => {
      navigationRequests.push(nextThreadId);
      await navigationRelease.promise;
      return commit(nextThreadId);
    },
    queryClient,
  });
  await waitForRuntimeControls(capture);

  let duplicateAccepted: boolean | undefined;
  await act(async () => {
    capture.runtimeControls?.submit(
      humanMessage("human-first", "first prompt"),
      runContext("project-1"),
    );
  });
  await waitFor(() => {
    assert.equal(runCount, 1);
    assert.deepEqual(navigationRequests, ["thread-created"]);
    assert.equal(capture.currentSearchParams.get("threadId"), null);
    assert.equal(capture.snapshots.at(-1)?.isBusy, true);
    assert.equal(capture.snapshots.at(-1)?.canStop, false);
    assert.equal(capture.snapshots.at(-1)?.error, null);
    assert.deepEqual(capture.snapshots.at(-1)?.messages, []);
    assert.equal(
      queryClient.getQueryState(
        queryKeys.threadMessages(apiUrl, "thread-created"),
      )?.isInvalidated,
      true,
    );
  });

  await act(async () => {
    duplicateAccepted = capture.runtimeControls?.submit(
      humanMessage("human-duplicate", "duplicate prompt"),
      runContext("project-1"),
    );
  });
  assert.equal(duplicateAccepted, false);
  assert.equal(createCount, 1);

  await act(async () => {
    navigationRelease.resolve();
    await navigationRelease.promise;
  });
  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), "thread-created");
    assert.equal(capture.snapshots.at(-1)?.isBusy, false);
    assert.equal(capture.snapshots.at(-1)?.error, null);
  });
});
