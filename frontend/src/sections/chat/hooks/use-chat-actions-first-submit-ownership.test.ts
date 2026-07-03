import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { act, waitFor } from "@testing-library/react";

import type { ChatRunContext } from "@/lib/chat-scope";
import type { ChatThread } from "@/lib/chat-types";
import { queryKeys } from "@/lib/query-keys";
import {
  apiUrl,
  assertThreadCacheMissing,
  assertThreadMessageIds,
  createDeferred,
  createPublicRuntimeCapture,
  createQueryClient,
  defaultFetchResponse,
  finishedUiStream,
  humanMessage,
  initialWorkspaceData,
  installFetchMock,
  messageText,
  now,
  renderCapturedRuntime,
  requireRuntimeControls,
  runContext,
  streamRequestRecord,
  submitFirstMessageAndWaitForPending,
  threadFixture,
  waitForRuntimeControls,
  type StreamRequestRecord,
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

test("first submit streams against created thread while URL still shows no thread", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const streamResponse = createDeferred<Response>();
  const capture = createPublicRuntimeCapture();
  const requestedThreadIds: (string | null)[] = [];
  const streamRequests: StreamRequestRecord[] = [];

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

    const defaultResponse = defaultFetchResponse(request);
    if (defaultResponse) {
      return defaultResponse;
    }
    return new Response("Unexpected request", { status: 500 });
  });

  renderCapturedRuntime({
    capture,
    initialData,
    onChatThreadNavigation: (nextThreadId) => {
      requestedThreadIds.push(nextThreadId);
      return new Promise(() => {});
    },
    queryClient,
  });

  await waitForRuntimeControls(capture);
  await submitFirstMessageAndWaitForPending(
    capture,
    humanMessage("human-first", "first prompt"),
    runContext("project-1"),
  );

  await waitFor(() => {
    assert.deepEqual(requestedThreadIds, ["thread-first"]);
    assert.equal(capture.currentSearchParams.get("threadId"), null);
    assert.equal(streamRequests.length, 1);
    assert.equal(
      streamRequests[0]?.path,
      "/api/v1/chat/threads/thread-first/runs/stream",
    );
    assert.equal(streamRequests[0]?.signal.aborted, false);
    assert.equal(capture.snapshots.at(-1)?.isLoading, true);
    assert.deepEqual(
      capture.snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-first"],
    );
    assert.equal(
      queryClient
        .getQueryData<ChatThread[]>(
          queryKeys.projectThreads(apiUrl, "project-1"),
        )
        ?.some((thread) => thread.id === "thread-first"),
      true,
    );
    assertThreadMessageIds(queryClient, "thread-first", ["human-first"]);
  });

  await act(async () => {
    streamResponse.resolve(finishedUiStream("assistant-first"));
    await streamResponse.promise;
  });

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), null);
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
    assert.equal(capture.snapshots.at(-1)?.error, null);
    assert.deepEqual(
      capture.snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-first", "assistant-first"],
    );
    assert.equal(
      messageText(capture.snapshots.at(-1)?.messages[1]),
      "Hello stream",
    );
    assertThreadMessageIds(queryClient, "thread-first", [
      "human-first",
      "assistant-first",
    ]);
  });
});

test("new first submit supersedes a route-lagged first-submit stream before stop", async (t) => {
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
    anchoredRunContext(),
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
      queryClient
        .getQueryData<ChatThread[]>(
          queryKeys.projectThreads(apiUrl, "project-1"),
        )
        ?.some((thread) => thread.id === "thread-old"),
      true,
    );
    assertThreadMessageIds(queryClient, "thread-old", ["human-old"]);
  });

  await submitFirstMessageAndWaitForPending(
    capture,
    humanMessage("human-new", "new first prompt"),
    runContext("project-1"),
  );

  await waitFor(() => {
    assert.equal(createRequestCount, 2);
    assert.equal(capture.currentSearchParams.get("threadId"), null);
    assert.equal(streamRequests[0]?.signal.aborted, true);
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
      Response.json({
        created_at: now,
        document_id: "doc-1",
        id: "anchor-old-late",
        message_id: "human-old",
        pages: [],
        selected_text: "selected first prompt",
        sentence_indices: [2],
        source_offsets: { start: 5, end: 18 },
        thread_id: "thread-old",
        updated_at: now,
      }),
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
    assertThreadMessageIds(queryClient, "thread-old", ["human-old"]);
    assertThreadCacheMissing(queryClient, "thread-new-late");
    assert.equal(
      queryClient.getQueryData(queryKeys.documentChatAnchors(apiUrl, "doc-1")),
      undefined,
    );
  });
});
