import "@/test/dom-test-setup";

import test, { type TestContext } from "node:test";
import assert from "node:assert/strict";
import { act, waitFor } from "@testing-library/react";
import { toast } from "sonner";

import { queryKeys } from "@/lib/query-keys";
import {
  retireChatRunsForProject,
  retireChatRunsForThread,
} from "@/sections/chat/run/chat-run-retirement";
import {
  apiUrl,
  assertDocumentChatAnchorCache,
  assertDocumentChatAnchorCacheMissing,
  assertProjectThreadAbsentIfCacheExists,
  assertProjectThreadPresent,
  assertThreadCacheMissing,
  assertThreadMessageIds,
  createDeferred,
  createPublicRuntimeCapture,
  createQueryClient,
  defaultFetchResponse,
  emptyUiStream,
  firstSubmitAnchorContext,
  firstSubmitAnchorResponse,
  finishedUiStream,
  humanMessage,
  initialWorkspaceData,
  installFetchMock,
  renderCapturedRuntime,
  requireRuntimeControls,
  streamRequestRecord,
  submitFirstMessageAndWaitForPending,
  threadFixture,
  waitForRuntimeControls,
  type Deferred,
  type PublicRuntimeCapture,
  type StreamRequestRecord,
} from "./use-chat-actions-test-utils";

// Own retired first-submit anchor authorization here: stale creates,
// user stop or abort, supersession, and failed-run cleanup.
async function submitAnchoredFirstMessage(
  capture: PublicRuntimeCapture,
  message = humanMessage("human-first", "first prompt"),
): Promise<void> {
  await submitFirstMessageAndWaitForPending(
    capture,
    message,
    firstSubmitAnchorContext(),
  );
}

async function resolveStaleThreadCreate(
  createThread: Deferred<Response>,
): Promise<void> {
  await act(async () => {
    createThread.resolve(
      Response.json(threadFixture("thread-stale", "project-1")),
    );
    await createThread.promise;
  });
}

function assertNoStaleThreadOrAnchorSideEffects({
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
  assertThreadMessageIds(queryClient, "thread-stale", ["human-first"], apiUrl);
  assertProjectThreadPresent(queryClient, "project-1", "thread-stale", apiUrl);
  assertDocumentChatAnchorCacheMissing(queryClient, apiUrl);

  for (const cacheApiUrl of allowMissingProjectThreadCacheApiUrls) {
    assertThreadCacheMissing(queryClient, "thread-stale", cacheApiUrl);
    assertProjectThreadAbsentIfCacheExists(
      queryClient,
      "project-1",
      "thread-stale",
      cacheApiUrl,
    );
    assertDocumentChatAnchorCacheMissing(queryClient, cacheApiUrl);
  }

  assert.deepEqual(streamRequests, [
    "/api/v1/chat/threads/thread-stale/runs/stream",
  ]);
  assert.equal(anchorRequests, 1);
}

function installStaleCreateAnchorMock(
  t: TestContext,
  createThread: Deferred<Response>,
  streamRequests: string[],
): { anchorRequests: number } {
  const counters = { anchorRequests: 0 };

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
      counters.anchorRequests += 1;
      return Response.json({});
    }

    const defaultResponse = defaultFetchResponse(request);
    if (defaultResponse) {
      return defaultResponse;
    }
    return new Response("Unexpected request", { status: 500 });
  });

  return counters;
}

function installFirstThreadAnchorMock(
  t: TestContext,
  {
    anchorResponse,
    streamResponse,
    streamRequests,
    streamResult = () => emptyUiStream(),
  }: {
    anchorResponse: Deferred<Response>;
    streamResponse?: Deferred<Response>;
    streamRequests?: StreamRequestRecord[];
    streamResult?: () => Response;
  },
): { anchorRequests: number } {
  const counters = { anchorRequests: 0 };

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
      streamRequests?.push(streamRequestRecord(request));
      return streamResponse?.promise ?? streamResult();
    }
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/documents/doc-1/chat-anchors"
    ) {
      counters.anchorRequests += 1;
      return anchorResponse.promise;
    }
    const defaultResponse = defaultFetchResponse(request);
    if (defaultResponse) {
      return defaultResponse;
    }
    return new Response("Unexpected request", { status: 500 });
  });

  return counters;
}

function captureAnchorConsoleErrors(t: TestContext): unknown[][] {
  const consoleErrors: unknown[][] = [];
  const originalConsoleError = console.error;

  t.after(() => {
    console.error = originalConsoleError;
  });
  console.error = (...args: unknown[]) => {
    consoleErrors.push(args);
  };

  return consoleErrors;
}

function assertNoAnchorFailureNotification(
  consoleErrors: unknown[][],
  toastCount: number,
): void {
  assert.equal(toast.getToasts().length, toastCount);
  assert.equal(
    consoleErrors.some((args) => args[0] === "Failed to create chat anchor"),
    false,
  );
}

test("anchored first submit continues after API URL switch before thread creation resolves", async (t) => {
  const changedApiUrl = "http://api.changed.test";
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const createThread = createDeferred<Response>();
  const consoleErrors = captureAnchorConsoleErrors(t);
  const toastCount = toast.getToasts().length;
  const capture = createPublicRuntimeCapture();
  const streamRequests: string[] = [];
  const counters = installStaleCreateAnchorMock(
    t,
    createThread,
    streamRequests,
  );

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

  assertNoStaleThreadOrAnchorSideEffects({
    anchorRequests: counters.anchorRequests,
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

test("first-submit anchor success after stream completion and route away patches original document", async (t) => {
  const initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-2", "project-1"),
  ]);
  const queryClient = createQueryClient(initialData);
  queryClient.setQueryData(queryKeys.threadMessages(apiUrl, "thread-2"), [
    humanMessage("human-visible", "visible prompt"),
  ]);
  const anchorResponse = createDeferred<Response>();
  const capture = createPublicRuntimeCapture();
  const streamRequests: StreamRequestRecord[] = [];
  const counters = installFirstThreadAnchorMock(t, {
    anchorResponse,
    streamRequests,
  });
  const selectedText = "late first selected text";

  renderCapturedRuntime({ capture, initialData, queryClient });

  await waitForRuntimeControls(capture, { route: true });
  await act(async () => {
    capture.runtimeControls?.submit(
      humanMessage("human-first-late", "anchored first prompt"),
      firstSubmitAnchorContext({
        pageIndex: 3,
        selectedText,
        sentenceIndices: [6],
        sourceOffsets: { start: 20, end: 40 },
      }),
    );
  });

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), "thread-first");
    assert.equal(counters.anchorRequests, 1);
    assert.deepEqual(
      streamRequests.map((request) => request.path),
      ["/api/v1/chat/threads/thread-first/runs/stream"],
    );
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
  });
  assertDocumentChatAnchorCacheMissing(queryClient);

  await act(async () => {
    capture.routeControls?.setThreadId("thread-2");
  });

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), "thread-2");
    assert.deepEqual(
      capture.snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-visible"],
    );
  });

  await act(async () => {
    anchorResponse.resolve(
      Response.json(
        firstSubmitAnchorResponse({
          id: "anchor-first-late",
          messageId: "human-first-late",
          selectedText,
          sentenceIndices: [6],
          sourceOffsets: { start: 20, end: 40 },
        }),
      ),
    );
    await anchorResponse.promise;
  });

  assertDocumentChatAnchorCache(queryClient, [
    firstSubmitAnchorResponse({
      id: "anchor-first-late",
      messageId: "human-first-late",
      selectedText,
      sentenceIndices: [6],
      sourceOffsets: { start: 20, end: 40 },
    }),
  ]);
});

test("first-submit anchor success after stream completion and project switch patches original document", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const anchorResponse = createDeferred<Response>();
  const capture = createPublicRuntimeCapture();
  const counters = installFirstThreadAnchorMock(t, { anchorResponse });
  const selectedText = "project-switched selected text";

  renderCapturedRuntime({ capture, initialData, queryClient });

  await waitForRuntimeControls(capture, { project: true });
  await act(async () => {
    capture.runtimeControls?.submit(
      humanMessage("human-first-project-stale", "anchored first prompt"),
      firstSubmitAnchorContext({
        pageIndex: 10,
        selectedText,
        sentenceIndices: [13],
        sourceOffsets: { start: 80, end: 100 },
      }),
    );
  });

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), "thread-first");
    assert.equal(counters.anchorRequests, 1);
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
  });

  await act(async () => {
    capture.projectControls?.setProjectId("project-2");
  });

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("projectId"), "project-2");
    assert.equal(capture.currentSearchParams.get("threadId"), null);
  });

  await act(async () => {
    anchorResponse.resolve(
      Response.json(
        firstSubmitAnchorResponse({
          id: "anchor-first-project-stale",
          messageId: "human-first-project-stale",
          selectedText,
          sentenceIndices: [13],
          sourceOffsets: { start: 80, end: 100 },
        }),
      ),
    );
    await anchorResponse.promise;
  });

  assertDocumentChatAnchorCache(queryClient, [
    firstSubmitAnchorResponse({
      id: "anchor-first-project-stale",
      messageId: "human-first-project-stale",
      selectedText,
      sentenceIndices: [13],
      sourceOffsets: { start: 80, end: 100 },
    }),
  ]);
});

for (const retirement of ["thread", "project"] as const) {
  test(`late first-submit anchor success is ignored after ${retirement} retirement`, async (t) => {
    const initialData = initialWorkspaceData("project-1");
    const queryClient = createQueryClient(initialData);
    const anchorResponse = createDeferred<Response>();
    const capture = createPublicRuntimeCapture();
    const consoleErrors = captureAnchorConsoleErrors(t);
    const toastCount = toast.getToasts().length;
    const counters = installFirstThreadAnchorMock(t, { anchorResponse });

    renderCapturedRuntime({ capture, initialData, queryClient });

    await waitForRuntimeControls(capture);
    await act(async () => {
      capture.runtimeControls?.submit(
        humanMessage("human-first-retired", "anchored first prompt"),
        firstSubmitAnchorContext({
          pageIndex: 14,
          selectedText: "retired selected text",
          sentenceIndices: [17],
          sourceOffsets: { start: 130, end: 150 },
        }),
      );
    });

    await waitFor(() => {
      assert.equal(capture.currentSearchParams.get("threadId"), "thread-first");
      assert.equal(counters.anchorRequests, 1);
      assert.equal(capture.snapshots.at(-1)?.isLoading, false);
    });
    assertDocumentChatAnchorCacheMissing(queryClient);

    await act(async () => {
      if (retirement === "thread") {
        retireChatRunsForThread({
          apiUrl,
          projectId: "project-1",
          threadId: "thread-first",
        });
      } else {
        retireChatRunsForProject({
          apiUrl,
          projectId: "project-1",
        });
      }
    });

    await act(async () => {
      anchorResponse.resolve(
        Response.json(
          firstSubmitAnchorResponse({
            id: `anchor-${retirement}-retired-late`,
            messageId: "human-first-retired",
            selectedText: "retired selected text",
            sentenceIndices: [17],
            sourceOffsets: { start: 130, end: 150 },
          }),
        ),
      );
      await anchorResponse.promise;
    });

    assertDocumentChatAnchorCacheMissing(queryClient);
    assertNoAnchorFailureNotification(consoleErrors, toastCount);
  });
}

test("first-submit anchor failure after stream completion and API URL switch still warns for original run", async (t) => {
  const changedApiUrl = "http://api-next.test";
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const anchorResponse = createDeferred<Response>();
  const capture = createPublicRuntimeCapture();
  const consoleErrors = captureAnchorConsoleErrors(t);
  const toastCount = toast.getToasts().length;
  const counters = installFirstThreadAnchorMock(t, { anchorResponse });

  renderCapturedRuntime({ capture, initialData, queryClient });

  await waitForRuntimeControls(capture, { route: true });
  await act(async () => {
    capture.runtimeControls?.submit(
      humanMessage("human-first-api-stale", "anchored first prompt"),
      firstSubmitAnchorContext({
        pageIndex: 11,
        selectedText: "api-switched selected text",
        sentenceIndices: [14],
        sourceOffsets: { start: 90, end: 110 },
      }),
    );
  });

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), "thread-first");
    assert.equal(counters.anchorRequests, 1);
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
  });

  await act(async () => {
    capture.routeControls?.setApiUrl(changedApiUrl);
  });

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("apiUrl"), changedApiUrl);
  });

  await act(async () => {
    anchorResponse.reject(new Error("stale first anchor failed"));
    await anchorResponse.promise.catch(() => {});
  });

  assertDocumentChatAnchorCacheMissing(queryClient);
  assertDocumentChatAnchorCacheMissing(queryClient, changedApiUrl);
  assert.equal(toast.getToasts().length, toastCount + 1);
  assert.equal(
    consoleErrors.some((args) => args[0] === "Failed to create chat anchor"),
    true,
  );
});

for (const result of ["success", "failure"] as const) {
  test(`route-changed first-submit anchor ${result} remains owned by the original run`, async (t) => {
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
    const consoleErrors = captureAnchorConsoleErrors(t);
    const streamRequests: StreamRequestRecord[] = [];
    const toastCount = toast.getToasts().length;
    const counters = installFirstThreadAnchorMock(t, {
      anchorResponse,
      streamResponse,
      streamRequests,
    });

    renderCapturedRuntime({ capture, initialData, queryClient });

    await waitForRuntimeControls(capture, { route: true });
    await submitFirstMessageAndWaitForPending(
      capture,
      humanMessage("human-first-route-aborted", "anchored first prompt"),
      firstSubmitAnchorContext({
        pageIndex: 12,
        selectedText: "route-aborted selected text",
        sentenceIndices: [15],
        sourceOffsets: { start: 100, end: 120 },
      }),
    );

    await waitFor(() => {
      assert.equal(capture.currentSearchParams.get("threadId"), "thread-first");
      assert.equal(counters.anchorRequests, 1);
      assert.equal(streamRequests.length, 1);
      assert.equal(streamRequests[0]?.signal.aborted, false);
      assert.equal(capture.snapshots.at(-1)?.isLoading, true);
    });

    await act(async () => {
      capture.routeControls?.setThreadId("thread-2");
    });

    await waitFor(() => {
      assert.equal(capture.currentSearchParams.get("threadId"), "thread-2");
      assert.equal(streamRequests[0]?.signal.aborted, false);
      assert.equal(capture.snapshots.at(-1)?.isLoading, false);
      assert.deepEqual(
        capture.snapshots.at(-1)?.messages.map((message) => message.id),
        ["human-visible"],
      );
    });

    await act(async () => {
      if (result === "success") {
        anchorResponse.resolve(
          Response.json(
            firstSubmitAnchorResponse({ id: "anchor-route-aborted" }),
          ),
        );
        await anchorResponse.promise;
      } else {
        anchorResponse.reject(new Error("route-aborted anchor failed"));
        await anchorResponse.promise.catch(() => {});
      }
    });

    if (result === "success") {
      assertDocumentChatAnchorCache(queryClient, [
        firstSubmitAnchorResponse({ id: "anchor-route-aborted" }),
      ]);
      assertNoAnchorFailureNotification(consoleErrors, toastCount);
    } else {
      assertDocumentChatAnchorCacheMissing(queryClient);
      assert.equal(toast.getToasts().length, toastCount + 1);
      assert.equal(
        consoleErrors.some(
          (args) => args[0] === "Failed to create chat anchor",
        ),
        true,
      );
    }

    await act(async () => {
      streamResponse.resolve(emptyUiStream());
      await streamResponse.promise;
    });

    if (result === "success") {
      assertDocumentChatAnchorCache(queryClient, [
        firstSubmitAnchorResponse({ id: "anchor-route-aborted" }),
      ]);
      assertNoAnchorFailureNotification(consoleErrors, toastCount);
    } else {
      assertDocumentChatAnchorCacheMissing(queryClient);
      assert.equal(toast.getToasts().length, toastCount + 1);
    }
  });
}

for (const result of ["success", "failure"] as const) {
  test(`stopped first-submit anchor ${result} does not patch or notify`, async (t) => {
    const initialData = initialWorkspaceData("project-1");
    const queryClient = createQueryClient(initialData);
    const anchorResponse = createDeferred<Response>();
    const streamResponse = createDeferred<Response>();
    const capture = createPublicRuntimeCapture();
    const consoleErrors = captureAnchorConsoleErrors(t);
    const streamRequests: StreamRequestRecord[] = [];
    const toastCount = toast.getToasts().length;
    const counters = installFirstThreadAnchorMock(t, {
      anchorResponse,
      streamResponse,
      streamRequests,
    });

    renderCapturedRuntime({ capture, initialData, queryClient });

    await waitForRuntimeControls(capture, { route: true });
    await submitAnchoredFirstMessage(capture);

    await waitFor(() => {
      assert.equal(capture.currentSearchParams.get("threadId"), "thread-first");
      assert.equal(counters.anchorRequests, 1);
      assert.equal(streamRequests.length, 1);
      assert.equal(capture.snapshots.at(-1)?.isLoading, true);
    });

    await act(async () => {
      requireRuntimeControls(capture.runtimeControls).stop();
    });

    await waitFor(() => {
      assert.equal(capture.currentSearchParams.get("threadId"), "thread-first");
      assert.equal(capture.snapshots.at(-1)?.isLoading, false);
      assert.deepEqual(
        capture.snapshots.at(-1)?.messages.map((message) => message.id),
        ["human-first"],
      );
    });
    assert.deepEqual(capture.restoredTexts, ["first prompt"]);
    assertThreadMessageIds(queryClient, "thread-first", ["human-first"]);

    await act(async () => {
      if (result === "success") {
        anchorResponse.resolve(
          Response.json(firstSubmitAnchorResponse({ id: "anchor-stopped" })),
        );
        await anchorResponse.promise;
      } else {
        anchorResponse.reject(new Error("stopped anchor failed"));
        await anchorResponse.promise.catch(() => {});
      }
    });

    assert.equal(capture.currentSearchParams.get("threadId"), "thread-first");
    assertDocumentChatAnchorCacheMissing(queryClient);
    assertNoAnchorFailureNotification(consoleErrors, toastCount);

    await act(async () => {
      streamResponse.resolve(finishedUiStream("assistant-stopped-late"));
      await streamResponse.promise;
    });

    assertDocumentChatAnchorCacheMissing(queryClient);
    assertNoAnchorFailureNotification(consoleErrors, toastCount);
    assertThreadMessageIds(queryClient, "thread-first", ["human-first"]);
  });
}

test("stopping failed first-submit stream clears pending anchor without restoring text", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const anchorResponse = createDeferred<Response>();
  const capture = createPublicRuntimeCapture();
  const streamRequests: StreamRequestRecord[] = [];
  const originalConsoleError = console.error;
  const counters = installFirstThreadAnchorMock(t, {
    anchorResponse,
    streamRequests,
    streamResult: () => new Response("stream failed", { status: 500 }),
  });
  const selectedText = "stopped failed selected text";

  t.after(() => {
    console.error = originalConsoleError;
  });
  console.error = () => {};

  renderCapturedRuntime({
    capture,
    initialData,
    onChatThreadNavigation: (nextThreadId) =>
      nextThreadId === "thread-first"
        ? new Promise(() => {})
        : Promise.resolve(),
    queryClient,
  });

  await waitForRuntimeControls(capture);

  await act(async () => {
    capture.runtimeControls?.submit(
      humanMessage("human-first-failed-stop", "anchored first prompt"),
      firstSubmitAnchorContext({
        pageIndex: 7,
        selectedText,
        sentenceIndices: [10],
        sourceOffsets: { start: 50, end: 70 },
      }),
    );
  });

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), null);
    assert.equal(counters.anchorRequests, 1);
    assert.equal(streamRequests.length, 1);
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
    assert.match(
      capture.snapshots.at(-1)?.error?.message ?? "",
      /Chat stream request failed|stream failed/,
    );
  });

  await act(async () => {
    requireRuntimeControls(capture.runtimeControls).stop();
  });

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), null);
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
    assert.equal(capture.snapshots.at(-1)?.error, null);
    assert.deepEqual(capture.snapshots.at(-1)?.messages, []);
    assert.equal(streamRequests[0]?.signal.aborted, false);
  });
  assert.deepEqual(capture.restoredTexts, []);

  await act(async () => {
    anchorResponse.resolve(
      Response.json(
        firstSubmitAnchorResponse({
          id: "anchor-first-failed-stopped",
          messageId: "human-first-failed-stop",
          selectedText,
          sentenceIndices: [10],
          sourceOffsets: { start: 50, end: 70 },
        }),
      ),
    );
    await anchorResponse.promise;
  });

  assertDocumentChatAnchorCacheMissing(queryClient);
});

test("route change after failed first-submit stream keeps pending first anchor owned", async (t) => {
  const initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-2", "project-1"),
  ]);
  const queryClient = createQueryClient(initialData);
  queryClient.setQueryData(queryKeys.threadMessages(apiUrl, "thread-2"), [
    humanMessage("human-visible", "visible prompt"),
  ]);
  const anchorResponse = createDeferred<Response>();
  const capture = createPublicRuntimeCapture();
  const originalConsoleError = console.error;
  const counters = installFirstThreadAnchorMock(t, {
    anchorResponse,
    streamResult: () => new Response("stream failed", { status: 500 }),
  });
  const selectedText = "route-cleared failed selected text";

  t.after(() => {
    console.error = originalConsoleError;
  });
  console.error = () => {};

  renderCapturedRuntime({ capture, initialData, queryClient });

  await waitForRuntimeControls(capture, { route: true });

  await act(async () => {
    capture.runtimeControls?.submit(
      humanMessage("human-first-failed-route", "anchored first prompt"),
      firstSubmitAnchorContext({
        pageIndex: 9,
        selectedText,
        sentenceIndices: [12],
        sourceOffsets: { start: 70, end: 90 },
      }),
    );
  });

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), "thread-first");
    assert.equal(counters.anchorRequests, 1);
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
    assert.match(
      capture.snapshots.at(-1)?.error?.message ?? "",
      /Chat stream request failed|stream failed/,
    );
  });

  await act(async () => {
    capture.routeControls?.setThreadId("thread-2");
  });

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), "thread-2");
    assert.deepEqual(
      capture.snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-visible"],
    );
  });

  await act(async () => {
    anchorResponse.resolve(
      Response.json(
        firstSubmitAnchorResponse({
          id: "anchor-first-failed-route",
          messageId: "human-first-failed-route",
          selectedText,
          sentenceIndices: [12],
          sourceOffsets: { start: 70, end: 90 },
        }),
      ),
    );
    await anchorResponse.promise;
  });

  assertDocumentChatAnchorCache(queryClient, [
    firstSubmitAnchorResponse({
      id: "anchor-first-failed-route",
      messageId: "human-first-failed-route",
      selectedText,
      sentenceIndices: [12],
      sourceOffsets: { start: 70, end: 90 },
    }),
  ]);
});
