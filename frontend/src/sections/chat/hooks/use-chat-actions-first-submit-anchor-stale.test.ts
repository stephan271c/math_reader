import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { act, waitFor } from "@testing-library/react";
import { toast } from "sonner";

import type { ChatRunContext } from "@/lib/chat-scope";
import { queryKeys } from "@/lib/query-keys";
import {
  apiUrl,
  createDeferred,
  createPublicRuntimeCapture,
  createQueryClient,
  defaultFetchResponse,
  emptyUiStream,
  humanMessage,
  initialWorkspaceData,
  installFetchMock,
  now,
  renderCapturedRuntime,
  runContext,
  streamRequestRecord,
  threadFixture,
  waitForRuntimeControls,
  type StreamRequestRecord,
} from "./use-chat-actions-test-utils";

test("first-submit anchor success is stale after normal stream completion and route away", async (t) => {
  const initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-2", "project-1"),
  ]);
  const queryClient = createQueryClient(initialData);
  queryClient.setQueryData(queryKeys.threadMessages(apiUrl, "thread-2"), [
    humanMessage("human-visible", "visible prompt"),
  ]);
  const anchorResponse = createDeferred<Response>();
  const capture = createPublicRuntimeCapture();
  const streamRequests: string[] = [];
  let anchorRequests = 0;
  const context: ChatRunContext = {
    ...runContext("project-1"),
    selection: {
      document_id: "doc-1",
      pages: [{ page_index: 3, rects: [] }],
      sentence_indices: [6],
      source_offsets: { start: 20, end: 40 },
      text: "late first selected text",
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

  await waitForRuntimeControls(capture, { route: true });

  await act(async () => {
    capture.runtimeControls?.submit(
      humanMessage("human-first-late", "anchored first prompt"),
      context,
    );
  });

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), "thread-first");
    assert.equal(anchorRequests, 1);
    assert.deepEqual(streamRequests, [
      "/api/v1/chat/threads/thread-first/runs/stream",
    ]);
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
  });
  assert.equal(
    queryClient.getQueryData(queryKeys.documentChatAnchors(apiUrl, "doc-1")),
    undefined,
  );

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
      Response.json({
        created_at: now,
        document_id: "doc-1",
        id: "anchor-first-late",
        message_id: "human-first-late",
        pages: [],
        selected_text: "late first selected text",
        sentence_indices: [6],
        source_offsets: { start: 20, end: 40 },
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

test("route-aborted first-submit anchor failure does not log or toast", async (t) => {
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
  const consoleErrors: unknown[][] = [];
  const streamRequests: StreamRequestRecord[] = [];
  const toastCount = toast.getToasts().length;
  const originalConsoleError = console.error;
  let anchorRequests = 0;
  const context: ChatRunContext = {
    ...runContext("project-1"),
    selection: {
      document_id: "doc-1",
      pages: [{ page_index: 12, rects: [] }],
      sentence_indices: [15],
      source_offsets: { start: 100, end: 120 },
      text: "route-aborted selected text",
    },
  };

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

  renderCapturedRuntime({ capture, initialData, queryClient });

  await waitForRuntimeControls(capture, { route: true });

  await act(async () => {
    capture.runtimeControls?.submit(
      humanMessage("human-first-route-aborted", "anchored first prompt"),
      context,
    );
  });

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), "thread-first");
    assert.equal(anchorRequests, 1);
    assert.equal(streamRequests.length, 1);
    assert.equal(streamRequests[0]?.signal.aborted, false);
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
    anchorResponse.reject(new Error("route-aborted anchor failed"));
    await anchorResponse.promise.catch(() => {});
  });

  assert.equal(toast.getToasts().length, toastCount);
  assert.equal(
    consoleErrors.some((args) => args[0] === "Failed to create chat anchor"),
    false,
  );
  assert.equal(
    queryClient.getQueryData(queryKeys.documentChatAnchors(apiUrl, "doc-1")),
    undefined,
  );

  await act(async () => {
    streamResponse.resolve(emptyUiStream());
    await streamResponse.promise;
  });

  assert.equal(
    queryClient.getQueryData(queryKeys.documentChatAnchors(apiUrl, "doc-1")),
    undefined,
  );
});

test("first-submit anchor success is stale after normal stream completion and project switch", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const anchorResponse = createDeferred<Response>();
  const capture = createPublicRuntimeCapture();
  let anchorRequests = 0;
  const context: ChatRunContext = {
    ...runContext("project-1"),
    selection: {
      document_id: "doc-1",
      pages: [{ page_index: 10, rects: [] }],
      sentence_indices: [13],
      source_offsets: { start: 80, end: 100 },
      text: "project-switched selected text",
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

  await waitForRuntimeControls(capture, { project: true });

  await act(async () => {
    capture.runtimeControls?.submit(
      humanMessage("human-first-project-stale", "anchored first prompt"),
      context,
    );
  });

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), "thread-first");
    assert.equal(anchorRequests, 1);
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
      Response.json({
        created_at: now,
        document_id: "doc-1",
        id: "anchor-first-project-stale",
        message_id: "human-first-project-stale",
        pages: [],
        selected_text: "project-switched selected text",
        sentence_indices: [13],
        source_offsets: { start: 80, end: 100 },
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

test("first-submit anchor failure is stale after normal stream completion and API URL switch", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const anchorResponse = createDeferred<Response>();
  const capture = createPublicRuntimeCapture();
  const consoleErrors: unknown[][] = [];
  const toastCount = toast.getToasts().length;
  const originalConsoleError = console.error;
  let anchorRequests = 0;
  const context: ChatRunContext = {
    ...runContext("project-1"),
    selection: {
      document_id: "doc-1",
      pages: [{ page_index: 11, rects: [] }],
      sentence_indices: [14],
      source_offsets: { start: 90, end: 110 },
      text: "api-switched selected text",
    },
  };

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

  await waitForRuntimeControls(capture, { route: true });

  await act(async () => {
    capture.runtimeControls?.submit(
      humanMessage("human-first-api-stale", "anchored first prompt"),
      context,
    );
  });

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), "thread-first");
    assert.equal(anchorRequests, 1);
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
  });

  await act(async () => {
    capture.routeControls?.setApiUrl("http://api-next.test");
  });

  await waitFor(() => {
    assert.equal(
      capture.currentSearchParams.get("apiUrl"),
      "http://api-next.test",
    );
  });

  await act(async () => {
    anchorResponse.reject(new Error("stale first anchor failed"));
    await anchorResponse.promise.catch(() => {});
  });

  assert.equal(
    queryClient.getQueryData(queryKeys.documentChatAnchors(apiUrl, "doc-1")),
    undefined,
  );
  assert.equal(toast.getToasts().length, toastCount);
  assert.equal(
    consoleErrors.some((args) => args[0] === "Failed to create chat anchor"),
    false,
  );
});
