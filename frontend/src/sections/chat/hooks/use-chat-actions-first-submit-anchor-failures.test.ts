import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { act, waitFor } from "@testing-library/react";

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
  requireRuntimeControls,
  runContext,
  streamRequestRecord,
  threadFixture,
  waitForRuntimeControls,
  type StreamRequestRecord,
} from "./use-chat-actions-test-utils";

test("first-submit anchor resolves after stream failure before cleanup", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const anchorResponse = createDeferred<Response>();
  const capture = createPublicRuntimeCapture();
  const streamRequests: StreamRequestRecord[] = [];
  const originalConsoleError = console.error;
  let anchorRequests = 0;
  let threadNavigationRequested = false;
  const context: ChatRunContext = {
    ...runContext("project-1"),
    selection: {
      document_id: "doc-1",
      pages: [{ page_index: 6, rects: [] }],
      sentence_indices: [9],
      source_offsets: { start: 40, end: 60 },
      text: "failed first selected text",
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
      return new Response("stream failed", { status: 500 });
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
    onChatThreadNavigation: (nextThreadId) => {
      if (nextThreadId === "thread-first") {
        threadNavigationRequested = true;
        return new Promise(() => {});
      }
      return Promise.resolve();
    },
    queryClient,
  });

  await waitForRuntimeControls(capture);

  await act(async () => {
    capture.runtimeControls?.submit(
      humanMessage("human-first-failed-anchor", "anchored first prompt"),
      context,
    );
  });

  await waitFor(() => {
    assert.equal(threadNavigationRequested, true);
    assert.equal(capture.currentSearchParams.get("threadId"), null);
    assert.equal(anchorRequests, 1);
    assert.equal(streamRequests.length, 1);
    assert.equal(streamRequests[0]?.signal.aborted, false);
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
    assert.match(
      capture.snapshots.at(-1)?.error?.message ?? "",
      /Chat stream request failed|stream failed/,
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
        id: "anchor-first-failed",
        message_id: "human-first-failed-anchor",
        pages: [],
        selected_text: "failed first selected text",
        sentence_indices: [9],
        source_offsets: { start: 40, end: 60 },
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
          id: "anchor-first-failed",
          message_id: "human-first-failed-anchor",
          pages: [],
          selected_text: "failed first selected text",
          sentence_indices: [9],
          source_offsets: { start: 40, end: 60 },
          thread_id: "thread-first",
          updated_at: now,
        },
      ],
    ),
  );
});

test("stopping failed first-submit stream clears pending anchor without restoring text", async (t) => {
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
      pages: [{ page_index: 7, rects: [] }],
      sentence_indices: [10],
      source_offsets: { start: 50, end: 70 },
      text: "stopped failed selected text",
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
      return new Response("stream failed", { status: 500 });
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
      context,
    );
  });

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), null);
    assert.equal(anchorRequests, 1);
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
      Response.json({
        created_at: now,
        document_id: "doc-1",
        id: "anchor-first-failed-stopped",
        message_id: "human-first-failed-stop",
        pages: [],
        selected_text: "stopped failed selected text",
        sentence_indices: [10],
        source_offsets: { start: 50, end: 70 },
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

test("route change after failed first-submit stream clears pending first anchor", async (t) => {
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
  let anchorRequests = 0;
  const context: ChatRunContext = {
    ...runContext("project-1"),
    selection: {
      document_id: "doc-1",
      pages: [{ page_index: 9, rects: [] }],
      sentence_indices: [12],
      source_offsets: { start: 70, end: 90 },
      text: "route-cleared failed selected text",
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
      return new Response("stream failed", { status: 500 });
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
      humanMessage("human-first-failed-route", "anchored first prompt"),
      context,
    );
  });

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), "thread-first");
    assert.equal(anchorRequests, 1);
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
      Response.json({
        created_at: now,
        document_id: "doc-1",
        id: "anchor-first-failed-route",
        message_id: "human-first-failed-route",
        pages: [],
        selected_text: "route-cleared failed selected text",
        sentence_indices: [12],
        source_offsets: { start: 70, end: 90 },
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
