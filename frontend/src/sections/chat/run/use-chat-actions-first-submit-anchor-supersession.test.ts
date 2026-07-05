import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { act, waitFor } from "@testing-library/react";
import { toast } from "sonner";

import type { ChatThread } from "@/lib/chat-types";
import { queryKeys } from "@/lib/query-keys";
import {
  apiUrl,
  assertDocumentChatAnchorCache,
  assertDocumentChatAnchorCacheMissing,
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
  runContext,
  streamRequestRecord,
  submitFirstMessageAndWaitForPending,
  threadFixture,
  waitForRuntimeControls,
  type StreamRequestRecord,
} from "./use-chat-actions-test-utils";

test("new first submit after start-new-chat does not supersede a route-lagged first-submit anchor before stop", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const oldStream = createDeferred<Response>();
  const secondCreateThread = createDeferred<Response>();
  const anchorResponse = createDeferred<Response>();
  const capture = createPublicRuntimeCapture();
  const createSignals: AbortSignal[] = [];
  const streamRequests: StreamRequestRecord[] = [];
  let anchorRequests = 0;
  let createRequestCount = 0;
  let oldThreadNavigationRequested = false;

  installFetchMock(t, (request) => {
    const url = new URL(request.url);

    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      createRequestCount += 1;
      createSignals.push(request.signal);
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
    onChatThreadNavigation: (nextThreadId, commit) => {
      if (nextThreadId === "thread-old") {
        oldThreadNavigationRequested = true;
        return new Promise(() => {});
      }
      return commit(nextThreadId);
    },
    queryClient,
  });

  await waitForRuntimeControls(capture, { route: true });
  await submitFirstMessageAndWaitForPending(
    capture,
    humanMessage("human-old", "old first prompt"),
    firstSubmitAnchorContext(),
  );

  await waitFor(() => {
    assert.equal(oldThreadNavigationRequested, true);
    assert.equal(capture.currentSearchParams.get("threadId"), null);
    assert.equal(anchorRequests, 1);
    assert.equal(streamRequests.length, 1);
    assert.equal(
      streamRequests[0]?.path,
      "/api/v1/chat/threads/thread-old/runs/stream",
    );
    assert.equal(streamRequests[0]?.signal.aborted, false);
    assert.equal(capture.snapshots.at(-1)?.isLoading, true);
    assert.equal(
      queryClient.getQueryData<ChatThread>(
        queryKeys.chatThread(apiUrl, "thread-old"),
      )?.id,
      "thread-old",
    );
    assertThreadMessageIds(queryClient, "thread-old", ["human-old"]);
  });

  await act(async () => {
    requireRuntimeControls(capture.runtimeControls).startNewChat();
  });

  await submitFirstMessageAndWaitForPending(
    capture,
    humanMessage("human-new", "new first prompt"),
    runContext("project-1"),
  );

  await waitFor(() => {
    assert.equal(createRequestCount, 2);
    assert.equal(capture.currentSearchParams.get("threadId"), null);
    assert.equal(streamRequests[0]?.signal.aborted, false);
    assert.equal(createSignals[1]?.aborted, false);
    assert.equal(capture.snapshots.at(-1)?.isLoading, true);
    assert.deepEqual(
      capture.snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-new"],
    );
  });

  await act(async () => {
    requireRuntimeControls(capture.runtimeControls).stop();
  });

  await waitFor(() => {
    assert.equal(createSignals[1]?.aborted, true);
    assert.equal(capture.currentSearchParams.get("threadId"), null);
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
    assert.equal(capture.snapshots.at(-1)?.error, null);
    assert.deepEqual(capture.snapshots.at(-1)?.messages, []);
  });
  assert.deepEqual(capture.restoredTexts, ["new first prompt"]);

  await act(async () => {
    anchorResponse.resolve(
      Response.json(
        firstSubmitAnchorResponse({
          id: "anchor-old-late",
          messageId: "human-old",
          threadId: "thread-old",
        }),
      ),
    );
    oldStream.resolve(finishedUiStream("assistant-old-late"));
    secondCreateThread.resolve(
      Response.json(threadFixture("thread-new-late", "project-1")),
    );
    await Promise.all([
      anchorResponse.promise,
      oldStream.promise,
      secondCreateThread.promise,
    ]);
  });

  await waitFor(() => {
    assert.deepEqual(capture.restoredTexts, ["new first prompt"]);
    assert.equal(capture.currentSearchParams.get("threadId"), null);
    assert.equal(streamRequests.length, 1);
    assertThreadMessageIds(queryClient, "thread-old", [
      "human-old",
      "assistant-old-late",
    ]);
    assertThreadCacheMissing(queryClient, "thread-new-late");
    assertDocumentChatAnchorCache(queryClient, [
      firstSubmitAnchorResponse({
        id: "anchor-old-late",
        messageId: "human-old",
        threadId: "thread-old",
      }),
    ]);
  });
});

test("concrete submit after failed first-submit stream clears pending first anchor", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const anchorResponse = createDeferred<Response>();
  const capture = createPublicRuntimeCapture();
  const streamRequests: StreamRequestRecord[] = [];
  const originalConsoleError = console.error;
  let anchorRequests = 0;
  const selectedText = "superseded failed selected text";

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
      return Response.json(threadFixture("thread-first", "project-1"));
    }
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-first/runs/stream"
    ) {
      streamRequests.push(streamRequestRecord(request));
      return streamRequests.length === 1
        ? new Response("stream failed", { status: 500 })
        : emptyUiStream();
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

  await waitForRuntimeControls(capture);

  await act(async () => {
    capture.runtimeControls?.submit(
      humanMessage("human-first-failed-concrete", "anchored first prompt"),
      firstSubmitAnchorContext({
        pageIndex: 8,
        selectedText,
        sentenceIndices: [11],
        sourceOffsets: { start: 60, end: 80 },
      }),
    );
  });

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), "thread-first");
    assert.equal(anchorRequests, 1);
    assert.equal(streamRequests.length, 1);
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
    assert.match(
      capture.snapshots.at(-1)?.error?.message ?? "",
      /Chat stream request failed|stream failed/,
    );
  });

  await act(async () => {
    requireRuntimeControls(capture.runtimeControls).submit(
      humanMessage("human-concrete", "concrete prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.equal(streamRequests.length, 2);
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
    assert.equal(capture.snapshots.at(-1)?.error, null);
  });

  await act(async () => {
    anchorResponse.resolve(
      Response.json(
        firstSubmitAnchorResponse({
          id: "anchor-first-failed-concrete",
          messageId: "human-first-failed-concrete",
          selectedText,
          sentenceIndices: [11],
          sourceOffsets: { start: 60, end: 80 },
        }),
      ),
    );
    await anchorResponse.promise;
  });

  assertDocumentChatAnchorCacheMissing(queryClient);
});

for (const result of ["success", "failure"] as const) {
  test(`superseded first-submit anchor ${result} does not patch or notify after concrete submit`, async (t) => {
    const initialData = initialWorkspaceData("project-1");
    const queryClient = createQueryClient(initialData);
    const firstStream = createDeferred<Response>();
    const concreteStream = createDeferred<Response>();
    const anchorResponse = createDeferred<Response>();
    const capture = createPublicRuntimeCapture();
    const consoleErrors: unknown[][] = [];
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
        return streamRequests.length === 1
          ? firstStream.promise
          : concreteStream.promise;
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
    await submitFirstMessageAndWaitForPending(
      capture,
      humanMessage("human-first", "first prompt"),
      firstSubmitAnchorContext(),
    );

    await waitFor(() => {
      assert.equal(capture.currentSearchParams.get("threadId"), "thread-first");
      assert.equal(anchorRequests, 1);
      assert.equal(streamRequests.length, 1);
      assert.equal(capture.snapshots.at(-1)?.isLoading, true);
    });

    await act(async () => {
      requireRuntimeControls(capture.runtimeControls).submit(
        humanMessage("human-concrete", "concrete prompt"),
        runContext("project-1"),
      );
    });

    await waitFor(() => {
      assert.equal(streamRequests.length, 1);
      if (result === "success") {
        assertThreadMessageIds(queryClient, "thread-first", ["human-first"]);
      }
    });

    await act(async () => {
      if (result === "success") {
        anchorResponse.resolve(
          Response.json(firstSubmitAnchorResponse({ id: "anchor-superseded" })),
        );
        await anchorResponse.promise;
      } else {
        anchorResponse.reject(new Error("superseded anchor failed"));
        await anchorResponse.promise.catch(() => {});
      }
    });

    if (result === "success") {
      assertDocumentChatAnchorCache(queryClient, [
        firstSubmitAnchorResponse({ id: "anchor-superseded" }),
      ]);
      assert.equal(toast.getToasts().length, toastCount);
      assert.equal(
        consoleErrors.some(
          (args) => args[0] === "Failed to create chat anchor",
        ),
        false,
      );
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
      firstStream.resolve(finishedUiStream("assistant-first-late"));
      await firstStream.promise;
    });

    if (result === "success") {
      assertDocumentChatAnchorCache(queryClient, [
        firstSubmitAnchorResponse({ id: "anchor-superseded" }),
      ]);
    } else {
      assertDocumentChatAnchorCacheMissing(queryClient);
    }
  });
}
