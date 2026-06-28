import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { act, waitFor } from "@testing-library/react";

import type { ChatRunContext } from "@/lib/chat-scope";
import type { ChatThread, Message } from "@/lib/chat-types";
import { queryKeys } from "@/lib/query-keys";
import {
  apiUrl,
  assistantMessage,
  createDeferred,
  createQueryClient,
  defaultFetchResponse,
  emptyUiStream,
  finishedUiStream,
  humanMessage,
  initialWorkspaceData,
  installFetchMock,
  messageText,
  now,
  renderRuntime,
  requireRuntimeControls,
  runContext,
  threadFixture,
  type RuntimeControls,
  type RuntimeSnapshot,
} from "./chat-runtime-test-utils";

const streamSource = readFileSync("src/providers/Stream.tsx", "utf8");

test("stream runtime reads messages from query cache instead of reducer state", () => {
  assert.match(streamSource, /useThreadMessages/);
  assert.match(streamSource, /patchThreadMessages/);
  assert.match(streamSource, /setThreadMessages/);
  assert.equal(streamSource.includes("chat" + "SessionReducer"), false);
  assert.doesNotMatch(streamSource, /initialChatSessionState/);
  assert.doesNotMatch(streamSource, /messagesByThread/);
  assert.doesNotMatch(streamSource, /errorByThread/);
});

test("stream runtime keeps active run ownership local", () => {
  assert.match(streamSource, /activeRunRef/);
  assert.equal(
    streamSource.includes("registerProject" + "TransitionResetHandler"),
    false,
  );
  assert.equal(streamSource.includes("getProject" + "OwnershipToken"), false);
  assert.equal(
    streamSource.includes("isProject" + "OwnershipTokenCurrent"),
    false,
  );
  assert.doesNotMatch(streamSource, /abortControllersByRunId/);
  assert.doesNotMatch(streamSource, /pendingRunIds/);
  assert.doesNotMatch(streamSource, /runIdsByThread/);
  assert.equal(
    existsSync(["src/providers/chat-session", "-state.ts"].join("")),
    false,
  );
  assert.equal(
    existsSync(["src/providers/stream-provider", "-actions.ts"].join("")),
    false,
  );
});

test("existing thread submit appends the human message and streams chunks into the exact cache key", async (t) => {
  const initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-1", "project-1"),
    threadFixture("thread-2", "project-1"),
  ]);
  const queryClient = createQueryClient(initialData);
  queryClient.setQueryData(queryKeys.threadMessages(apiUrl, "thread-1"), [
    humanMessage("human-old", "old prompt"),
  ]);
  queryClient.setQueryData(queryKeys.threadMessages(apiUrl, "thread-2"), [
    assistantMessage("assistant-other", "other answer"),
  ]);
  let postedBody: unknown = null;
  let runtimeControls: RuntimeControls | null = null;

  installFetchMock(t, async (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-1/runs/stream"
    ) {
      postedBody = await request.clone().json();
      return finishedUiStream("assistant-stream");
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
      { messages: [humanMessage("human-new", "new prompt")] },
      {
        context: runContext("project-1"),
      },
    );
  });

  await waitFor(() => {
    const messages =
      queryClient.getQueryData<Message[]>(
        queryKeys.threadMessages(apiUrl, "thread-1"),
      ) ?? [];
    assert.equal(messageText(messages.at(-1)), "Hello stream");
  });

  assert.deepEqual(
    queryClient
      .getQueryData<Message[]>(queryKeys.threadMessages(apiUrl, "thread-1"))
      ?.map((message) => message.id),
    ["human-old", "human-new", "assistant-stream"],
  );
  assert.deepEqual(
    queryClient.getQueryData<Message[]>(
      queryKeys.threadMessages(apiUrl, "thread-2"),
    ),
    [assistantMessage("assistant-other", "other answer")],
  );
  assert.deepEqual(postedBody, {
    agentApiKey: null,
    agentBaseUrl: null,
    agentModel: null,
    agentProvider: null,
    agentReasoningEffort: null,
    currentPdfDocumentId: null,
    currentPdfName: null,
    currentPdfPage: null,
    message: "new prompt",
    message_id: "human-new",
    selection: null,
  });
});

test("first submit exposes pending message, creates a thread, and streams into the new cache key", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const createThread = createDeferred<Response>();
  const snapshots: RuntimeSnapshot[] = [];
  const urlUpdates: string[] = [];
  let runtimeControls: RuntimeControls | null = null;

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
      url.pathname === "/api/v1/chat/threads/thread-first/runs/stream"
    ) {
      return finishedUiStream("assistant-first");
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
    onRuntimeSnapshot: (snapshot) => {
      snapshots.push(snapshot);
    },
    onUrlUpdate: (event) => {
      urlUpdates.push(event.searchParams.toString());
    },
    queryClient,
  });

  await waitFor(() => assert.ok(runtimeControls));

  await act(async () => {
    runtimeControls?.submit(
      { messages: [humanMessage("human-first", "first prompt")] },
      {
        context: runContext("project-1"),
      },
    );
  });

  await waitFor(() => {
    const latest = snapshots.at(-1);
    assert.equal(latest?.isLoading, true);
    assert.deepEqual(
      latest?.messages.map((message) => message.id),
      ["human-first"],
    );
  });

  await act(async () => {
    createThread.resolve(
      Response.json(threadFixture("thread-first", "project-1")),
    );
    await createThread.promise;
  });

  await waitFor(() => {
    const messages =
      queryClient.getQueryData<Message[]>(
        queryKeys.threadMessages(apiUrl, "thread-first"),
      ) ?? [];
    assert.equal(messageText(messages.at(-1)), "Hello stream");
  });

  assert.deepEqual(
    queryClient
      .getQueryData<Message[]>(queryKeys.threadMessages(apiUrl, "thread-first"))
      ?.map((message) => message.id),
    ["human-first", "assistant-first"],
  );
  assert.equal(
    queryClient
      .getQueryData<ChatThread[]>(queryKeys.projectThreads(apiUrl, "project-1"))
      ?.some((thread) => thread.id === "thread-first"),
    true,
  );
  assert.equal(
    urlUpdates.some(
      (searchParams) =>
        new URLSearchParams(searchParams).get("threadId") === "thread-first",
    ),
    true,
  );
});

test("stop aborts the active stream and clears loading without patching assistant output", async (t) => {
  const initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-1", "project-1"),
  ]);
  const queryClient = createQueryClient(initialData);
  queryClient.setQueryData(queryKeys.threadMessages(apiUrl, "thread-1"), [
    humanMessage("human-old", "old prompt"),
  ]);
  const snapshots: RuntimeSnapshot[] = [];
  let runtimeControls: RuntimeControls | null = null;
  let streamSignal: AbortSignal | null = null;

  installFetchMock(t, (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-1/runs/stream"
    ) {
      streamSignal = request.signal;
      return new Promise<Response>((_resolve, reject) => {
        request.signal.addEventListener("abort", () => {
          reject(new DOMException("Aborted", "AbortError"));
        });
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
    onRuntimeSnapshot: (snapshot) => {
      snapshots.push(snapshot);
    },
    queryClient,
  });

  await waitFor(() => assert.ok(runtimeControls));

  await act(async () => {
    runtimeControls?.submit(
      { messages: [humanMessage("human-new", "new prompt")] },
      {
        context: runContext("project-1"),
      },
    );
  });

  await waitFor(() => {
    assert.equal(streamSignal?.aborted, false);
    assert.equal(snapshots.at(-1)?.isLoading, true);
  });

  await act(async () => {
    runtimeControls?.stop();
  });

  await waitFor(() => {
    assert.equal(streamSignal?.aborted, true);
    assert.equal(snapshots.at(-1)?.isLoading, false);
  });
  assert.deepEqual(
    queryClient
      .getQueryData<Message[]>(queryKeys.threadMessages(apiUrl, "thread-1"))
      ?.map((message) => message.id),
    ["human-old", "human-new"],
  );
});

test("rerun and edit validate targets before requests and edit failure rolls back the cache", async (t) => {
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
  const editFailure = createDeferred<Response>();
  let requestCount = 0;
  let runtimeControls: RuntimeControls | null = null;
  const originalConsoleError = console.error;

  t.after(() => {
    console.error = originalConsoleError;
  });
  console.error = () => {};
  installFetchMock(t, (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname ===
        "/api/v1/chat/threads/thread-1/messages/human-old/edit/stream"
    ) {
      requestCount += 1;
      return editFailure.promise;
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
  const controls = requireRuntimeControls(runtimeControls);

  assert.throws(
    () => controls.rerun("missing-assistant", runContext("project-1")),
    /Cannot rerun chat message: assistant message "missing-assistant" is not in current state\./,
  );
  assert.throws(
    () =>
      controls.edit("missing-human", "edited prompt", runContext("project-1")),
    /Cannot edit chat message: user message "missing-human" is not in current state\./,
  );
  assert.equal(requestCount, 0);
  assert.deepEqual(
    queryClient.getQueryData(queryKeys.threadMessages(apiUrl, "thread-1")),
    initialMessages,
  );

  await act(async () => {
    controls.edit("human-old", "edited prompt", runContext("project-1"));
  });

  assert.equal(requestCount, 1);
  assert.deepEqual(
    queryClient
      .getQueryData<Message[]>(queryKeys.threadMessages(apiUrl, "thread-1"))
      ?.map((message) => message.id),
    ["human-old"],
  );
  assert.equal(
    messageText(
      queryClient
        .getQueryData<Message[]>(queryKeys.threadMessages(apiUrl, "thread-1"))
        ?.at(0),
    ),
    "edited prompt",
  );

  await act(async () => {
    editFailure.reject(new Error("edit failed"));
    await editFailure.promise.catch(() => {});
  });

  await waitFor(() =>
    assert.deepEqual(
      queryClient.getQueryData(queryKeys.threadMessages(apiUrl, "thread-1")),
      initialMessages,
    ),
  );
});

test("thread metadata refresh failures are logged without failing a completed stream", async (t) => {
  const initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-1", "project-1"),
  ]);
  const queryClient = createQueryClient(initialData);
  const originalInvalidateQueries =
    queryClient.invalidateQueries.bind(queryClient);
  const consoleErrors: unknown[][] = [];
  const originalConsoleError = console.error;
  const snapshots: RuntimeSnapshot[] = [];
  let runtimeControls: RuntimeControls | null = null;

  t.after(() => {
    queryClient.invalidateQueries = originalInvalidateQueries;
    console.error = originalConsoleError;
  });
  queryClient.invalidateQueries = (() =>
    Promise.reject(
      new Error("refresh failed"),
    )) as typeof queryClient.invalidateQueries;
  console.error = (...args: unknown[]) => {
    consoleErrors.push(args);
  };

  installFetchMock(t, (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-1/runs/stream"
    ) {
      return emptyUiStream();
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
      { messages: [humanMessage("human-new", "new prompt")] },
      {
        context: runContext("project-1"),
      },
    );
  });

  await waitFor(() => {
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.equal(snapshots.at(-1)?.error, null);
    assert.equal(
      consoleErrors.some((args) => args[0] === "Failed to refresh threads"),
      true,
    );
  });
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
      { messages: [humanMessage("human-anchor", "anchored prompt")] },
      { context },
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
      { messages: [humanMessage("human-late-anchor", "anchored prompt")] },
      { context },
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
