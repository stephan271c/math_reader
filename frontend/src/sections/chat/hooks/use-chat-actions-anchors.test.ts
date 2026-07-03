import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { act, waitFor } from "@testing-library/react";
import { toast } from "sonner";

import type { ChatRunContext } from "@/lib/chat-scope";
import { queryKeys } from "@/lib/query-keys";
import {
  apiUrl,
  assistantMessage,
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
  type RuntimeSnapshot,
  type StreamRequestRecord,
  waitForRuntimeControls,
} from "./use-chat-actions-test-utils";

test("submit without selection, edit, and rerun do not create chat anchors", async (t) => {
  const initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-1", "project-1"),
  ]);
  const queryClient = createQueryClient(initialData);
  const initialMessages = [
    humanMessage("human-old", "old prompt"),
    assistantMessage("assistant-old", "old answer"),
  ];
  queryClient.setQueryData(
    queryKeys.threadMessages(apiUrl, "thread-1"),
    initialMessages,
  );
  const contextWithSelection: ChatRunContext = {
    ...runContext("project-1"),
    selection: {
      document_id: "doc-1",
      pages: [{ page_index: 0, rects: [] }],
      sentence_indices: null,
      source_offsets: null,
      text: "selected text",
    },
  };
  const snapshots: RuntimeSnapshot[] = [];
  let anchorRequests = 0;
  let runtimeControls: RuntimeControls | null = null;

  installFetchMock(t, (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-1/runs/stream"
    ) {
      return emptyUiStream();
    }
    if (
      request.method === "POST" &&
      url.pathname ===
        "/api/v1/chat/threads/thread-1/messages/human-old/edit/stream"
    ) {
      return emptyUiStream();
    }
    if (
      request.method === "POST" &&
      url.pathname ===
        "/api/v1/chat/threads/thread-1/messages/assistant-old/rerun/stream"
    ) {
      return emptyUiStream();
    }
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/documents/doc-1/chat-anchors"
    ) {
      anchorRequests += 1;
      return Response.json({});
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
      threadId: "thread-1",
    }).toString(),
    onRuntimeControls: (controls) => {
      runtimeControls = controls;
    },
    onRuntimeSnapshot: (snapshot) => {
      snapshots.push(snapshot);
    },
    queryClient,
  });

  await waitFor(() => assert.ok(runtimeControls));
  const controls = requireRuntimeControls(runtimeControls);

  await act(async () => {
    controls.submit(
      humanMessage("human-submit", "submit prompt"),
      runContext("project-1"),
    );
  });
  await waitFor(() => assert.equal(snapshots.at(-1)?.isLoading, false));

  queryClient.setQueryData(
    queryKeys.threadMessages(apiUrl, "thread-1"),
    initialMessages,
  );
  await waitFor(() =>
    assert.deepEqual(
      snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-old", "assistant-old"],
    ),
  );

  await act(async () => {
    controls.edit("human-old", "edited prompt", contextWithSelection);
  });
  await waitFor(() => assert.equal(snapshots.at(-1)?.isLoading, false));

  queryClient.setQueryData(
    queryKeys.threadMessages(apiUrl, "thread-1"),
    initialMessages,
  );
  await waitFor(() =>
    assert.deepEqual(
      snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-old", "assistant-old"],
    ),
  );

  await act(async () => {
    controls.rerun("assistant-old", contextWithSelection);
  });
  await waitFor(() => assert.equal(snapshots.at(-1)?.isLoading, false));

  assert.equal(anchorRequests, 0);
});

test("submit with a PDF selection creates and caches a chat anchor for the current run", async (t) => {
  const initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-1", "project-1"),
  ]);
  const queryClient = createQueryClient(initialData);
  const anchorBodies: unknown[] = [];
  let runtimeControls: RuntimeControls | null = null;
  const context: ChatRunContext = {
    ...runContext("project-1"),
    selection: {
      document_id: "doc-1",
      pages: [{ page_index: 0, rects: [] }],
      sentence_indices: [2],
      source_offsets: { start: 5, end: 18 },
      text: "selected text",
    },
  };

  installFetchMock(t, async (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-1/runs/stream"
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
        id: "anchor-1",
        message_id: "human-anchor",
        pages: [],
        selected_text: "selected text",
        sentence_indices: [2],
        source_offsets: { start: 5, end: 18 },
        thread_id: "thread-1",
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
      threadId: "thread-1",
    }).toString(),
    onRuntimeControls: (controls) => {
      runtimeControls = controls;
    },
    queryClient,
  });

  await waitFor(() => assert.ok(runtimeControls));

  await act(async () => {
    runtimeControls?.submit(
      humanMessage("human-anchor", "anchored prompt"),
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
          id: "anchor-1",
          message_id: "human-anchor",
          pages: [],
          selected_text: "selected text",
          sentence_indices: [2],
          source_offsets: { start: 5, end: 18 },
          thread_id: "thread-1",
          updated_at: now,
        },
      ],
    ),
  );
  assert.deepEqual(anchorBodies, [
    {
      message_id: "human-anchor",
      pages: [{ page_index: 0, rects: [] }],
      selected_text: "selected text",
      sentence_indices: [2],
      source_offsets: { start: 5, end: 18 },
      thread_id: "thread-1",
    },
  ]);
});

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

test("first-submit anchor remains authorized when stop is called after stream completion before route commit", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const anchorResponse = createDeferred<Response>();
  const releaseThreadNavigation = createDeferred<void>();
  const capture = createPublicRuntimeCapture();
  const streamRequests: StreamRequestRecord[] = [];
  let anchorRequests = 0;
  let threadNavigationPromise: Promise<unknown> | null = null;
  let threadNavigationRequested = false;
  const context: ChatRunContext = {
    ...runContext("project-1"),
    selection: {
      document_id: "doc-1",
      pages: [{ page_index: 5, rects: [] }],
      sentence_indices: [8],
      source_offsets: { start: 30, end: 50 },
      text: "post-stream pending selected text",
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
      streamRequests.push(streamRequestRecord(request));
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

  renderCapturedRuntime({
    capture,
    initialData,
    onChatThreadNavigation: (nextThreadId, commit) => {
      if (nextThreadId !== "thread-first") {
        return commit(nextThreadId);
      }

      threadNavigationRequested = true;
      threadNavigationPromise = releaseThreadNavigation.promise.then(() =>
        commit(nextThreadId),
      );
      return threadNavigationPromise;
    },
    queryClient,
  });

  await waitForRuntimeControls(capture);

  await act(async () => {
    capture.runtimeControls?.submit(
      humanMessage("human-first-post-stream-stop", "anchored first prompt"),
      context,
    );
  });

  await waitFor(() => {
    assert.equal(threadNavigationRequested, true);
    assert.equal(capture.currentSearchParams.get("threadId"), null);
    assert.equal(anchorRequests, 1);
    assert.equal(streamRequests.length, 1);
    assert.equal(
      streamRequests[0]?.path,
      "/api/v1/chat/threads/thread-first/runs/stream",
    );
    assert.equal(streamRequests[0]?.signal.aborted, false);
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
  });
  assert.equal(
    queryClient.getQueryData(queryKeys.documentChatAnchors(apiUrl, "doc-1")),
    undefined,
  );

  await act(async () => {
    capture.runtimeControls?.stop();
  });

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), null);
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
    assert.equal(streamRequests[0]?.signal.aborted, false);
  });
  assert.deepEqual(capture.restoredTexts, []);

  await act(async () => {
    anchorResponse.resolve(
      Response.json({
        created_at: now,
        document_id: "doc-1",
        id: "anchor-first-post-stream-stop",
        message_id: "human-first-post-stream-stop",
        pages: [],
        selected_text: "post-stream pending selected text",
        sentence_indices: [8],
        source_offsets: { start: 30, end: 50 },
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
          id: "anchor-first-post-stream-stop",
          message_id: "human-first-post-stream-stop",
          pages: [],
          selected_text: "post-stream pending selected text",
          sentence_indices: [8],
          source_offsets: { start: 30, end: 50 },
          thread_id: "thread-first",
          updated_at: now,
        },
      ],
    ),
  );

  await act(async () => {
    releaseThreadNavigation.resolve();
    await threadNavigationPromise;
  });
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

test("submit with a PDF selection caches a chat anchor that resolves after the stream finishes", async (t) => {
  const initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-1", "project-1"),
  ]);
  const queryClient = createQueryClient(initialData);
  const anchorResponse = createDeferred<Response>();
  const anchorBodies: unknown[] = [];
  const snapshots: RuntimeSnapshot[] = [];
  let runtimeControls: RuntimeControls | null = null;
  const context: ChatRunContext = {
    ...runContext("project-1"),
    selection: {
      document_id: "doc-1",
      pages: [{ page_index: 0, rects: [] }],
      sentence_indices: null,
      source_offsets: null,
      text: "late selected text",
    },
  };

  installFetchMock(t, async (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-1/runs/stream"
    ) {
      return emptyUiStream();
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

  renderRuntime({
    initialData,
    initialSearchParams: new URLSearchParams({
      apiUrl,
      assistantId: "assistant-1",
      projectId: "project-1",
      threadId: "thread-1",
    }).toString(),
    onRuntimeControls: (controls) => {
      runtimeControls = controls;
    },
    onRuntimeSnapshot: (snapshot) => {
      snapshots.push(snapshot);
    },
    queryClient,
  });

  await waitFor(() => assert.ok(runtimeControls));

  await act(async () => {
    runtimeControls?.submit(
      humanMessage("human-late-anchor", "anchored prompt"),
      context,
    );
  });

  await waitFor(() => {
    assert.equal(anchorBodies.length, 1);
    assert.equal(snapshots.at(-1)?.isLoading, false);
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
        id: "anchor-late",
        message_id: "human-late-anchor",
        pages: [],
        selected_text: "late selected text",
        sentence_indices: null,
        source_offsets: null,
        thread_id: "thread-1",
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
          id: "anchor-late",
          message_id: "human-late-anchor",
          pages: [],
          selected_text: "late selected text",
          sentence_indices: null,
          source_offsets: null,
          thread_id: "thread-1",
          updated_at: now,
        },
      ],
    ),
  );
});
