import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { act, waitFor } from "@testing-library/react";
import type { QueryClient } from "@tanstack/react-query";
import { toast } from "sonner";

import type { Message } from "@/lib/chat-types";
import { queryKeys } from "@/lib/query-keys";
import {
  apiUrl,
  assertProjectThreadAbsent,
  assertThreadCacheMissing,
  assertThreadMessageIds,
  assistantMessage,
  createDeferred,
  createPublicRuntimeCapture,
  createQueryClient,
  defaultFetchResponse,
  emptyUiStream,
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
  switchToThreadAndWaitForMessages,
  threadFixture,
  waitForRuntimeControls,
  type PublicRuntimeCapture,
  type StreamRequestRecord,
} from "./use-chat-actions-test-utils";

async function startStaleFirstSubmitThenShowConcreteThread(
  capture: PublicRuntimeCapture,
  expectedVisibleMessageIds: string[],
): Promise<void> {
  await waitForRuntimeControls(capture, { route: true });
  await submitFirstMessageAndWaitForPending(
    capture,
    humanMessage("human-first", "first prompt"),
    runContext("project-1"),
  );
  await switchToThreadAndWaitForMessages(
    capture,
    "thread-2",
    expectedVisibleMessageIds,
  );
}

async function resolveStaleCreate(createThread: {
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

function assertStaleCreateDidNotExposeThread(queryClient: QueryClient): void {
  assertThreadCacheMissing(queryClient, "thread-stale");
  assertProjectThreadAbsent(queryClient, "project-1", "thread-stale");
}

function anchoredRunContext() {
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

test("stale first submit create does not disturb later concrete-thread submit", async (t) => {
  const initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-2", "project-1"),
  ]);
  const queryClient = createQueryClient(initialData);
  queryClient.setQueryData(queryKeys.threadMessages(apiUrl, "thread-2"), [
    humanMessage("human-visible", "visible prompt"),
  ]);
  const createThread = createDeferred<Response>();
  const concreteStream = createDeferred<Response>();
  const capture = createPublicRuntimeCapture();
  const streamRequests: StreamRequestRecord[] = [];

  installFetchMock(t, (request) => {
    const url = new URL(request.url);

    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      return createThread.promise;
    }

    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-2/runs/stream"
    ) {
      streamRequests.push(streamRequestRecord(request));
      return concreteStream.promise;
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

  await startStaleFirstSubmitThenShowConcreteThread(capture, ["human-visible"]);

  await act(async () => {
    requireRuntimeControls(capture.runtimeControls).submit(
      humanMessage("human-concrete", "concrete prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.equal(streamRequests.length, 1);
    assert.equal(
      streamRequests[0]?.path,
      "/api/v1/chat/threads/thread-2/runs/stream",
    );
    assert.equal(capture.snapshots.at(-1)?.isLoading, true);
    assertThreadMessageIds(queryClient, "thread-2", [
      "human-visible",
      "human-concrete",
    ]);
  });

  await resolveStaleCreate(createThread);

  assert.equal(capture.currentSearchParams.get("threadId"), "thread-2");
  assert.equal(streamRequests.length, 1);
  assertStaleCreateDidNotExposeThread(queryClient);

  await act(async () => {
    concreteStream.resolve(finishedUiStream("assistant-concrete"));
    await concreteStream.promise;
  });

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), "thread-2");
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
    assert.equal(capture.snapshots.at(-1)?.error, null);
    assertThreadMessageIds(queryClient, "thread-2", [
      "human-visible",
      "human-concrete",
      "assistant-concrete",
    ]);
    assert.deepEqual(
      capture.snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-visible", "human-concrete", "assistant-concrete"],
    );
  });
});

test("stale first stream completion does not replace later concrete stop restore text", async (t) => {
  const initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-2", "project-1"),
  ]);
  const queryClient = createQueryClient(initialData);
  queryClient.setQueryData(queryKeys.threadMessages(apiUrl, "thread-2"), [
    humanMessage("human-visible", "visible prompt"),
  ]);
  const oldStream = createDeferred<Response>();
  const concreteStream = createDeferred<Response>();
  const capture = createPublicRuntimeCapture();
  const streamRequests: StreamRequestRecord[] = [];

  installFetchMock(t, (request) => {
    const url = new URL(request.url);

    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      return Response.json(threadFixture("thread-old", "project-1"));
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
      url.pathname === "/api/v1/chat/threads/thread-2/runs/stream"
    ) {
      streamRequests.push(streamRequestRecord(request));
      return concreteStream.promise;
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

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), "thread-old");
    assert.equal(streamRequests.length, 1);
  });

  await switchToThreadAndWaitForMessages(capture, "thread-2", [
    "human-visible",
  ]);

  await act(async () => {
    requireRuntimeControls(capture.runtimeControls).submit(
      humanMessage("human-concrete", "concrete prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.equal(streamRequests.length, 2);
    assert.equal(
      streamRequests[1]?.path,
      "/api/v1/chat/threads/thread-2/runs/stream",
    );
    assert.equal(capture.snapshots.at(-1)?.isLoading, true);
    assertThreadMessageIds(queryClient, "thread-2", [
      "human-visible",
      "human-concrete",
    ]);
  });

  await act(async () => {
    requireRuntimeControls(capture.runtimeControls).stop();
  });

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), "thread-2");
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
    assert.equal(capture.snapshots.at(-1)?.error, null);
  });
  assert.deepEqual(capture.restoredTexts, ["concrete prompt"]);

  await act(async () => {
    oldStream.resolve(finishedUiStream("assistant-old-late"));
    concreteStream.resolve(finishedUiStream("assistant-concrete-late"));
    await Promise.all([oldStream.promise, concreteStream.promise]);
  });

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), "thread-2");
    assert.deepEqual(capture.restoredTexts, ["concrete prompt"]);
    assertThreadMessageIds(queryClient, "thread-old", ["human-first"]);
    assertThreadMessageIds(queryClient, "thread-2", [
      "human-visible",
      "human-concrete",
    ]);
  });
});

test("superseded first-submit anchor success does not patch anchor cache after concrete submit", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const firstStream = createDeferred<Response>();
  const concreteStream = createDeferred<Response>();
  const anchorResponse = createDeferred<Response>();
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
    anchoredRunContext(),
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
    assert.equal(streamRequests.length, 2);
    assertThreadMessageIds(queryClient, "thread-first", [
      "human-first",
      "human-concrete",
    ]);
  });

  await act(async () => {
    anchorResponse.resolve(
      Response.json({
        created_at: "2026-01-01T00:00:00.000Z",
        document_id: "doc-1",
        id: "anchor-superseded",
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
    firstStream.resolve(finishedUiStream("assistant-first-late"));
    concreteStream.resolve(finishedUiStream("assistant-concrete"));
    await Promise.all([firstStream.promise, concreteStream.promise]);
  });

  assert.equal(
    queryClient.getQueryData(queryKeys.documentChatAnchors(apiUrl, "doc-1")),
    undefined,
  );
});

test("superseded first-submit anchor failure does not log or toast after concrete submit", async (t) => {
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
    anchoredRunContext(),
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
    assert.equal(streamRequests.length, 2);
  });

  await act(async () => {
    anchorResponse.reject(new Error("superseded anchor failed"));
    await anchorResponse.promise.catch(() => {});
  });

  assert.equal(toast.getToasts().length, toastCount);
  assert.equal(
    consoleErrors.some((args) => args[0] === "Failed to create chat anchor"),
    false,
  );

  await act(async () => {
    firstStream.resolve(finishedUiStream("assistant-first-late"));
    concreteStream.resolve(finishedUiStream("assistant-concrete"));
    await Promise.all([firstStream.promise, concreteStream.promise]);
  });

  assert.equal(toast.getToasts().length, toastCount);
  assert.equal(
    consoleErrors.some((args) => args[0] === "Failed to create chat anchor"),
    false,
  );
});

test("stale first submit create does not disturb or rollback later concrete-thread edit", async (t) => {
  const initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-2", "project-1"),
  ]);
  const queryClient = createQueryClient(initialData);
  queryClient.setQueryData(queryKeys.threadMessages(apiUrl, "thread-2"), [
    humanMessage("human-visible", "visible prompt"),
    assistantMessage("assistant-visible", "visible answer"),
  ]);
  const createThread = createDeferred<Response>();
  const editStream = createDeferred<Response>();
  const capture = createPublicRuntimeCapture();
  const streamRequests: StreamRequestRecord[] = [];

  installFetchMock(t, (request) => {
    const url = new URL(request.url);

    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      return createThread.promise;
    }

    if (
      request.method === "POST" &&
      url.pathname ===
        "/api/v1/chat/threads/thread-2/messages/human-visible/edit/stream"
    ) {
      streamRequests.push(streamRequestRecord(request));
      return editStream.promise;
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

  await startStaleFirstSubmitThenShowConcreteThread(capture, [
    "human-visible",
    "assistant-visible",
  ]);

  await act(async () => {
    requireRuntimeControls(capture.runtimeControls).edit(
      "human-visible",
      "edited concrete prompt",
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.equal(streamRequests.length, 1);
    assert.equal(
      streamRequests[0]?.path,
      "/api/v1/chat/threads/thread-2/messages/human-visible/edit/stream",
    );
    assert.equal(capture.snapshots.at(-1)?.isLoading, true);
    const messages =
      queryClient.getQueryData<Message[]>(
        queryKeys.threadMessages(apiUrl, "thread-2"),
      ) ?? [];
    assert.deepEqual(
      messages.map((message) => message.id),
      ["human-visible"],
    );
    assert.equal(messageText(messages[0]), "edited concrete prompt");
  });

  await resolveStaleCreate(createThread);

  assert.equal(capture.currentSearchParams.get("threadId"), "thread-2");
  assertStaleCreateDidNotExposeThread(queryClient);

  await act(async () => {
    editStream.resolve(finishedUiStream("assistant-edited"));
    await editStream.promise;
  });

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), "thread-2");
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
    assert.equal(capture.snapshots.at(-1)?.error, null);
    const messages =
      queryClient.getQueryData<Message[]>(
        queryKeys.threadMessages(apiUrl, "thread-2"),
      ) ?? [];
    assert.deepEqual(
      messages.map((message) => message.id),
      ["human-visible", "assistant-edited"],
    );
    assert.equal(messageText(messages[0]), "edited concrete prompt");
  });
});

test("stale first submit create does not disturb or rollback later concrete-thread rerun", async (t) => {
  const initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-2", "project-1"),
  ]);
  const queryClient = createQueryClient(initialData);
  queryClient.setQueryData(queryKeys.threadMessages(apiUrl, "thread-2"), [
    humanMessage("human-visible", "visible prompt"),
    assistantMessage("assistant-visible", "visible answer"),
  ]);
  const createThread = createDeferred<Response>();
  const rerunStream = createDeferred<Response>();
  const capture = createPublicRuntimeCapture();
  const streamRequests: StreamRequestRecord[] = [];

  installFetchMock(t, (request) => {
    const url = new URL(request.url);

    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      return createThread.promise;
    }

    if (
      request.method === "POST" &&
      url.pathname ===
        "/api/v1/chat/threads/thread-2/messages/assistant-visible/rerun/stream"
    ) {
      streamRequests.push(streamRequestRecord(request));
      return rerunStream.promise;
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

  await startStaleFirstSubmitThenShowConcreteThread(capture, [
    "human-visible",
    "assistant-visible",
  ]);

  await act(async () => {
    requireRuntimeControls(capture.runtimeControls).rerun(
      "assistant-visible",
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.equal(streamRequests.length, 1);
    assert.equal(
      streamRequests[0]?.path,
      "/api/v1/chat/threads/thread-2/messages/assistant-visible/rerun/stream",
    );
    assert.equal(capture.snapshots.at(-1)?.isLoading, true);
    assertThreadMessageIds(queryClient, "thread-2", ["human-visible"]);
  });

  await resolveStaleCreate(createThread);

  assert.equal(capture.currentSearchParams.get("threadId"), "thread-2");
  assertStaleCreateDidNotExposeThread(queryClient);

  await act(async () => {
    rerunStream.resolve(finishedUiStream("assistant-rerun"));
    await rerunStream.promise;
  });

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), "thread-2");
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
    assert.equal(capture.snapshots.at(-1)?.error, null);
    assertThreadMessageIds(queryClient, "thread-2", [
      "human-visible",
      "assistant-rerun",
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
  const context: ChatRunContext = {
    ...runContext("project-1"),
    selection: {
      document_id: "doc-1",
      pages: [{ page_index: 8, rects: [] }],
      sentence_indices: [11],
      source_offsets: { start: 60, end: 80 },
      text: "superseded failed selected text",
    },
  };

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
      context,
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
      Response.json({
        created_at: now,
        document_id: "doc-1",
        id: "anchor-first-failed-concrete",
        message_id: "human-first-failed-concrete",
        pages: [],
        selected_text: "superseded failed selected text",
        sentence_indices: [11],
        source_offsets: { start: 60, end: 80 },
        thread_id: "thread-first",
        updated_at: now,
      }),
    );
    await anchorResponse.promise;
  });

  assert.equal(
    queryClient.getQueryData(queryKeys.documentChatAnchors(apiUrl, "doc-1")),
    undefined,
  );
});

test("first-submit anchor resolves after later concrete submit when first stream completed", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const anchorResponse = createDeferred<Response>();
  const capture = createPublicRuntimeCapture();
  const streamRequests: string[] = [];
  let anchorRequests = 0;
  const context: ChatRunContext = {
    ...runContext("project-1"),
    selection: {
      document_id: "doc-1",
      pages: [{ page_index: 4, rects: [] }],
      sentence_indices: [7],
      source_offsets: { start: 25, end: 45 },
      text: "pending first selected text",
    },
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
      streamRequests.push(url.pathname);
      return emptyUiStream();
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
      humanMessage("human-first-pending", "anchored first prompt"),
      context,
    );
  });

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), "thread-first");
    assert.equal(anchorRequests, 1);
    assert.equal(streamRequests.length, 1);
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
  });

  await act(async () => {
    capture.runtimeControls?.submit(
      humanMessage("human-concrete", "concrete prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), "thread-first");
    assert.equal(streamRequests.length, 2);
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
    assert.deepEqual(
      capture.snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-first-pending", "human-concrete"],
    );
  });
  assert.equal(
    queryClient.getQueryData(queryKeys.documentChatAnchors(apiUrl, "doc-1")),
    undefined,
  );

  await act(async () => {
    anchorResponse.resolve(
      Response.json({
        created_at: now,
        document_id: "doc-1",
        id: "anchor-first-pending",
        message_id: "human-first-pending",
        pages: [],
        selected_text: "pending first selected text",
        sentence_indices: [7],
        source_offsets: { start: 25, end: 45 },
        thread_id: "thread-first",
        updated_at: now,
      }),
    );
    await anchorResponse.promise;
  });

  await waitFor(() =>
    assert.deepEqual(
      queryClient.getQueryData(queryKeys.documentChatAnchors(apiUrl, "doc-1")),
      [
        {
          created_at: now,
          document_id: "doc-1",
          id: "anchor-first-pending",
          message_id: "human-first-pending",
          pages: [],
          selected_text: "pending first selected text",
          sentence_indices: [7],
          source_offsets: { start: 25, end: 45 },
          thread_id: "thread-first",
          updated_at: now,
        },
      ],
    ),
  );
});
