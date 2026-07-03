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
  renderRuntime,
  requireRuntimeControls,
  runContext,
  streamRequestRecord,
  threadFixture,
  type RuntimeControls,
  type StreamRequestRecord,
  waitForRuntimeControls,
} from "./use-chat-actions-test-utils";

test("first submit with a PDF selection creates the chat anchor for the new thread", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const createThread = createDeferred<Response>();
  const anchorBodies: unknown[] = [];
  let runtimeControls: RuntimeControls | null = null;
  const context: ChatRunContext = {
    ...runContext("project-1"),
    selection: {
      document_id: "doc-1",
      pages: [{ page_index: 1, rects: [] }],
      sentence_indices: [4],
      source_offsets: { start: 10, end: 30 },
      text: "first selected text",
    },
  };

  installFetchMock(t, async (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      return createThread.promise;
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
      anchorBodies.push(await request.clone().json());
      return Response.json({
        created_at: now,
        document_id: "doc-1",
        id: "anchor-first",
        message_id: "human-first-anchor",
        pages: [],
        selected_text: "first selected text",
        sentence_indices: [4],
        source_offsets: { start: 10, end: 30 },
        thread_id: "thread-first",
        updated_at: now,
      });
    }
    const defaultResponse = defaultFetchResponse(request);
    if (defaultResponse) {
      return defaultResponse;
    }
    return new Response("Unexpected request", { status: 500 });
  });

  renderRuntime({
    initialData,
    initialSearchParams: new URLSearchParams({
      apiUrl,
      assistantId: "assistant-1",
      projectId: "project-1",
    }).toString(),
    onRuntimeControls: (controls) => {
      runtimeControls = controls;
    },
    queryClient,
  });

  await waitFor(() => assert.ok(runtimeControls));

  await act(async () => {
    runtimeControls?.submit(
      humanMessage("human-first-anchor", "anchored first prompt"),
      context,
    );
  });

  await act(async () => {
    createThread.resolve(
      Response.json(threadFixture("thread-first", "project-1")),
    );
    await createThread.promise;
  });

  await waitFor(() =>
    assert.deepEqual(anchorBodies, [
      {
        message_id: "human-first-anchor",
        pages: [{ page_index: 1, rects: [] }],
        selected_text: "first selected text",
        sentence_indices: [4],
        source_offsets: { start: 10, end: 30 },
        thread_id: "thread-first",
      },
    ]),
  );
  assert.deepEqual(
    queryClient.getQueryData(queryKeys.documentChatAnchors(apiUrl, "doc-1")),
    [
      {
        created_at: now,
        document_id: "doc-1",
        id: "anchor-first",
        message_id: "human-first-anchor",
        pages: [],
        selected_text: "first selected text",
        sentence_indices: [4],
        source_offsets: { start: 10, end: 30 },
        thread_id: "thread-first",
        updated_at: now,
      },
    ],
  );
});

test("first submit caches a PDF anchor for the created thread", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const anchorBodies: unknown[] = [];
  const streamRequests: string[] = [];
  let currentSearchParams = new URLSearchParams({
    apiUrl,
    assistantId: "assistant-1",
    projectId: "project-1",
  });
  let runtimeControls: RuntimeControls | null = null;
  const context: ChatRunContext = {
    ...runContext("project-1"),
    selection: {
      document_id: "doc-1",
      pages: [{ page_index: 2, rects: [] }],
      sentence_indices: [5],
      source_offsets: { start: 15, end: 35 },
      text: "pre-route selected text",
    },
  };

  installFetchMock(t, async (request) => {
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
      anchorBodies.push(await request.clone().json());
      return Response.json({
        created_at: now,
        document_id: "doc-1",
        id: "anchor-first",
        message_id: "human-first-anchor",
        pages: [],
        selected_text: "pre-route selected text",
        sentence_indices: [5],
        source_offsets: { start: 15, end: 35 },
        thread_id: "thread-first",
        updated_at: now,
      });
    }
    const defaultResponse = defaultFetchResponse(request);
    if (defaultResponse) {
      return defaultResponse;
    }
    return new Response("Unexpected request", { status: 500 });
  });

  renderRuntime({
    initialData,
    initialSearchParams: new URLSearchParams({
      apiUrl,
      assistantId: "assistant-1",
      projectId: "project-1",
    }).toString(),
    onRuntimeControls: (controls) => {
      runtimeControls = controls;
    },
    onUrlUpdate: (event) => {
      currentSearchParams = new URLSearchParams(event.searchParams);
    },
    queryClient,
  });

  await waitFor(() => assert.ok(runtimeControls));

  await act(async () => {
    runtimeControls?.submit(
      humanMessage("human-first-anchor", "anchored first prompt"),
      context,
    );
  });

  await waitFor(() =>
    assert.deepEqual(
      queryClient.getQueryData(queryKeys.documentChatAnchors(apiUrl, "doc-1")),
      [
        {
          created_at: now,
          document_id: "doc-1",
          id: "anchor-first",
          message_id: "human-first-anchor",
          pages: [],
          selected_text: "pre-route selected text",
          sentence_indices: [5],
          source_offsets: { start: 15, end: 35 },
          thread_id: "thread-first",
          updated_at: now,
        },
      ],
    ),
  );
  assert.deepEqual(streamRequests, [
    "/api/v1/chat/threads/thread-first/runs/stream",
  ]);
  assert.equal(currentSearchParams.get("threadId"), "thread-first");
  assert.deepEqual(anchorBodies, [
    {
      message_id: "human-first-anchor",
      pages: [{ page_index: 2, rects: [] }],
      selected_text: "pre-route selected text",
      sentence_indices: [5],
      source_offsets: { start: 15, end: 35 },
      thread_id: "thread-first",
    },
  ]);
});

test("route-lagged follow-up submit caches a PDF anchor for the created thread", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const followUpStream = createDeferred<Response>();
  const anchorResponse = createDeferred<Response>();
  const capture = createPublicRuntimeCapture();
  const anchorBodies: unknown[] = [];
  const requestedThreadIds: (string | null)[] = [];
  const streamRequests: StreamRequestRecord[] = [];
  let createRequestCount = 0;
  const context: ChatRunContext = {
    ...runContext("project-1"),
    selection: {
      document_id: "doc-1",
      pages: [{ page_index: 2, rects: [] }],
      sentence_indices: [5],
      source_offsets: { start: 15, end: 35 },
      text: "route-lag selected text",
    },
  };

  installFetchMock(t, async (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      createRequestCount += 1;
      return Response.json(threadFixture("thread-first", "project-1"));
    }
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-first/runs/stream"
    ) {
      const requestCount = streamRequests.push(streamRequestRecord(request));
      return requestCount === 1 ? emptyUiStream() : followUpStream.promise;
    }
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/documents/doc-1/chat-anchors"
    ) {
      anchorBodies.push(await request.clone().json());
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
      requestedThreadIds.push(nextThreadId);
      return new Promise(() => {});
    },
    queryClient,
  });

  await waitForRuntimeControls(capture);

  await act(async () => {
    requireRuntimeControls(capture.runtimeControls).submit(
      humanMessage("human-first", "first prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.deepEqual(requestedThreadIds, ["thread-first"]);
    assert.equal(capture.currentSearchParams.get("threadId"), null);
    assert.equal(createRequestCount, 1);
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
    assert.deepEqual(
      capture.snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-first"],
    );
  });

  await act(async () => {
    requireRuntimeControls(capture.runtimeControls).submit(
      humanMessage("human-anchor-follow-up", "anchored follow-up"),
      context,
    );
  });

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), null);
    assert.equal(createRequestCount, 1);
    assert.equal(streamRequests.length, 2);
    assert.equal(
      streamRequests[1]?.path,
      "/api/v1/chat/threads/thread-first/runs/stream",
    );
    assert.deepEqual(anchorBodies, [
      {
        message_id: "human-anchor-follow-up",
        pages: [{ page_index: 2, rects: [] }],
        selected_text: "route-lag selected text",
        sentence_indices: [5],
        source_offsets: { start: 15, end: 35 },
        thread_id: "thread-first",
      },
    ]);
  });

  await act(async () => {
    anchorResponse.resolve(
      Response.json({
        created_at: now,
        document_id: "doc-1",
        id: "anchor-route-lag-follow-up",
        message_id: "human-anchor-follow-up",
        pages: [],
        selected_text: "route-lag selected text",
        sentence_indices: [5],
        source_offsets: { start: 15, end: 35 },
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
          id: "anchor-route-lag-follow-up",
          message_id: "human-anchor-follow-up",
          pages: [],
          selected_text: "route-lag selected text",
          sentence_indices: [5],
          source_offsets: { start: 15, end: 35 },
          thread_id: "thread-first",
          updated_at: now,
        },
      ],
    ),
  );

  await act(async () => {
    followUpStream.resolve(emptyUiStream());
    await followUpStream.promise;
  });
});
