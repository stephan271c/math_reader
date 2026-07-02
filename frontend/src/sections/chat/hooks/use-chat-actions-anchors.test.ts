import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { act, waitFor } from "@testing-library/react";

import type { ChatRunContext } from "@/lib/chat-scope";
import { queryKeys } from "@/lib/query-keys";
import {
  apiUrl,
  assistantMessage,
  createDeferred,
  createQueryClient,
  defaultFetchResponse,
  emptyUiStream,
  humanMessage,
  initialWorkspaceData,
  installFetchMock,
  now,
  renderRuntime,
  requireRuntimeControls,
  runContext,
  threadFixture,
  type RuntimeControls,
  type RuntimeSnapshot,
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
