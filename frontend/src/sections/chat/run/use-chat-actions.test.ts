import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { act, waitFor } from "@testing-library/react";

import type { ChatThread, Message } from "@/lib/chat-types";
import type { ChatRunHandle } from "@/sections/chat/run/chat-run-transport";
import {
  selectedProjectThreadHistoryInfiniteData,
  selectedProjectThreadHistoryInfiniteKey,
} from "@/lib/project-thread-history-cache";
import { queryKeys } from "@/lib/query-keys";
import {
  apiUrl,
  assistantMessage,
  assertThreadMessageIds,
  chatMessageReadFixture,
  createDeferred,
  createQueryClient,
  defaultFetchResponse,
  emptyUiStream,
  selectedRunContext,
  finishedUiStream,
  humanMessage,
  initialWorkspaceData,
  installFetchMock,
  messageText,
  renderRuntime,
  requireRuntimeControls,
  runContext,
  threadFixture,
  type RunRegistryTestControls,
  type RuntimeControls,
  type RuntimeSnapshot,
} from "./use-chat-actions-test-utils";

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
      humanMessage("human-new", "new prompt"),
      runContext("project-1"),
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

test("existing thread synchronously rejects duplicate local submissions", async (t) => {
  const initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-1", "project-1"),
  ]);
  const queryClient = createQueryClient(initialData);
  const streamResponse = createDeferred<Response>();
  let postCount = 0;
  let runtimeControls: RuntimeControls | null = null;
  const submitResults: boolean[] = [];

  installFetchMock(t, (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-1/runs/stream"
    ) {
      postCount += 1;
      return streamResponse.promise;
    }
    return (
      defaultFetchResponse(request) ??
      new Response("Unexpected request", { status: 500 })
    );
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
    const controls = requireRuntimeControls(runtimeControls);
    submitResults.push(
      controls.submit(
        humanMessage("human-first", "first prompt"),
        runContext("project-1"),
      ),
    );
    submitResults.push(
      controls.submit(
        humanMessage("human-duplicate", "duplicate prompt"),
        runContext("project-1"),
      ),
    );
  });

  await waitFor(() => assert.equal(postCount, 1));
  assert.deepEqual(submitResults, [true, false]);
  assertThreadMessageIds(queryClient, "thread-1", ["human-first"]);

  await act(async () => {
    streamResponse.resolve(finishedUiStream("assistant-first"));
    await streamResponse.promise;
  });
});

test("registry publications refresh the visible run for an unchanged thread scope", async (t) => {
  const initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-1", "project-1"),
  ]);
  const queryClient = createQueryClient(initialData);
  const streamResponse = createDeferred<Response>();
  const snapshots: RuntimeSnapshot[] = [];
  let runtimeControls: RuntimeControls | null = null;

  installFetchMock(t, (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-1/runs/stream"
    ) {
      return streamResponse.promise;
    }
    return (
      defaultFetchResponse(request) ??
      new Response("Unexpected request", { status: 500 })
    );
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
    requireRuntimeControls(runtimeControls).submit(
      humanMessage("human-new", "new prompt"),
      runContext("project-1"),
    );
  });
  await waitFor(() => assert.equal(snapshots.at(-1)?.isLoading, true));

  await act(async () => {
    streamResponse.resolve(finishedUiStream("assistant-new"));
    await streamResponse.promise;
  });
  await waitFor(() => assert.equal(snapshots.at(-1)?.isLoading, false));
});

test("new-thread submit stays locally busy, creates an empty thread, and uses the ordinary run path", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const firstPrompt = "P".repeat(200);
  const createThread = createDeferred<Response>();
  const streamResponse = createDeferred<Response>();
  const listKey = queryKeys.projectThreads(apiUrl, "project-1");
  const infiniteKey = selectedProjectThreadHistoryInfiniteKey(
    apiUrl,
    "project-1",
  );
  const cachedList = [threadFixture("thread-existing", "project-1")];
  const createdThread = {
    ...threadFixture("thread-first", "project-1"),
    preview: firstPrompt,
    title: firstPrompt,
  };
  const cachedInfinite = selectedProjectThreadHistoryInfiniteData(cachedList);
  const invalidations: unknown[] = [];
  const snapshots: RuntimeSnapshot[] = [];
  let currentSearchParams = new URLSearchParams({
    apiUrl,
    assistantId: "assistant-1",
    projectId: "project-1",
  });
  let runtimeControls: RuntimeControls | null = null;
  const createBodies: unknown[] = [];
  const streamRequests: string[] = [];
  const streamBodies: unknown[] = [];
  const submitResults: boolean[] = [];

  queryClient.setQueryData(listKey, cachedList);
  queryClient.setQueryData(infiniteKey, cachedInfinite);
  t.mock.method(queryClient, "invalidateQueries", (filters: unknown) => {
    invalidations.push(filters);
    return Promise.resolve();
  });

  installFetchMock(t, async (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      createBodies.push(await request.clone().json());
      return createThread.promise;
    }
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-first/runs/stream"
    ) {
      streamRequests.push(url.pathname);
      streamBodies.push(await request.clone().json());
      return streamResponse.promise;
    }
    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/chat/threads/thread-first"
    ) {
      return Response.json(createdThread);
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
      currentSearchParams = new URLSearchParams(event.searchParams);
    },
    queryClient,
  });

  await waitFor(() => assert.ok(runtimeControls));

  await act(async () => {
    const controls = requireRuntimeControls(runtimeControls);
    submitResults.push(
      controls.submit(
        humanMessage("human-first", firstPrompt),
        runContext("project-1"),
      ),
      controls.submit(
        humanMessage("human-duplicate", "duplicate prompt"),
        runContext("project-1"),
      ),
    );
  });

  await waitFor(() => {
    const latest = snapshots.at(-1);
    assert.equal(latest?.isBusy, true);
    assert.equal(latest?.isLoading, false);
    assert.equal(latest?.canStop, false);
    assert.deepEqual(latest?.messages, []);
  });
  assert.deepEqual(createBodies, [
    {
      title: firstPrompt,
    },
  ]);
  assert.deepEqual(submitResults, [true, false]);

  await act(async () => {
    createThread.resolve(Response.json(createdThread));
    await createThread.promise;
  });

  await waitFor(() => {
    const messages =
      queryClient.getQueryData<Message[]>(
        queryKeys.threadMessages(apiUrl, "thread-first"),
      ) ?? [];
    assert.deepEqual(
      messages.map((message) => message.id),
      ["human-first"],
    );
    assert.deepEqual(
      queryClient.getQueryData<ChatThread>(
        queryKeys.chatThread(apiUrl, "thread-first"),
      ),
      createdThread,
    );
    assert.equal(currentSearchParams.get("threadId"), "thread-first");
    assert.equal(snapshots.at(-1)?.isLoading, true);
    assert.deepEqual(invalidations, [
      {
        queryKey: queryKeys.projectThreadsRoot(apiUrl, "project-1"),
      },
    ]);
  });
  const expectedThreads = [createdThread, ...cachedList];
  assert.deepEqual(queryClient.getQueryData(listKey), expectedThreads);
  assert.deepEqual(
    queryClient.getQueryData(infiniteKey),
    selectedProjectThreadHistoryInfiniteData(expectedThreads),
  );
  assert.equal(
    queryClient.getQueryData<ChatThread>(
      queryKeys.chatThread(apiUrl, "thread-first"),
    )?.title,
    firstPrompt,
  );
  assert.equal(
    queryClient.getQueryData<ChatThread[]>(listKey)?.[0]?.title,
    firstPrompt,
  );
  assert.equal(
    queryClient.getQueryData<
      ReturnType<typeof selectedProjectThreadHistoryInfiniteData>
    >(infiniteKey)?.pages[0]?.[0]?.title,
    firstPrompt,
  );

  await act(async () => {
    streamResponse.resolve(finishedUiStream("assistant-first"));
    await streamResponse.promise;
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
    queryClient.getQueryData<ChatThread>(
      queryKeys.chatThread(apiUrl, "thread-first"),
    )?.id,
    "thread-first",
  );
  assert.equal(
    queryClient
      .getQueryData<ChatThread[]>(listKey)
      ?.some((thread) => thread.id === "thread-first") ?? false,
    true,
  );
  assert.equal(currentSearchParams.get("threadId"), "thread-first");
  assert.deepEqual(streamRequests, [
    "/api/v1/chat/threads/thread-first/runs/stream",
  ]);
  assert.equal(streamBodies.length, 1);
  assert.equal((streamBodies[0] as { message?: string }).message, firstPrompt);
  assert.equal(
    (streamBodies[0] as { message_id?: string }).message_id,
    "human-first",
  );
});

test("busy created-thread scope leaves the accepted empty thread without starting a duplicate stream", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const createThread = createDeferred<Response>();
  const restoredTexts: string[] = [];
  const snapshots: RuntimeSnapshot[] = [];
  let currentSearchParams = new URLSearchParams({
    apiUrl,
    assistantId: "assistant-1",
    projectId: "project-1",
  });
  let deleteCount = 0;
  let editStreamCount = 0;
  let runRegistry: RunRegistryTestControls | null = null;
  let runtimeControls: RuntimeControls | null = null;
  let busyHandle: ChatRunHandle | null = null;
  const originalConsoleError = console.error;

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
      return createThread.promise;
    }
    if (request.method === "POST" && url.pathname.endsWith("/edit/stream")) {
      editStreamCount += 1;
      return finishedUiStream("assistant-unexpected");
    }
    if (request.method === "DELETE") {
      deleteCount += 1;
      return new Response(null, { status: 204 });
    }
    return (
      defaultFetchResponse(request) ??
      new Response("Unexpected request", { status: 500 })
    );
  });

  renderRuntime({
    initialData,
    initialSearchParams: currentSearchParams.toString(),
    onRestoreSubmittedText: (text) => {
      restoredTexts.push(text);
    },
    onRunRegistry: (controls) => {
      runRegistry = controls;
    },
    onRuntimeControls: (controls) => {
      runtimeControls = controls;
    },
    onRuntimeSnapshot: (snapshot) => {
      snapshots.push(snapshot);
    },
    onUrlUpdate: (event) => {
      currentSearchParams = new URLSearchParams(event.searchParams);
    },
    queryClient,
  });

  await waitFor(() => {
    assert.ok(runRegistry);
    assert.ok(runtimeControls);
  });
  await act(async () => {
    runtimeControls?.submit(
      humanMessage("human-first", "first prompt"),
      runContext("project-1"),
    );
  });
  await waitFor(() => {
    assert.equal(snapshots.at(-1)?.isBusy, true);
    assert.equal(snapshots.at(-1)?.isLoading, false);
  });

  await act(async () => {
    busyHandle =
      runRegistry?.tryStartThreadRun({
        apiUrl,
        projectId: "project-1",
        threadId: "thread-first",
      }) ?? null;
  });
  assert.ok(busyHandle);

  await act(async () => {
    createThread.resolve(
      Response.json(threadFixture("thread-first", "project-1")),
    );
    await createThread.promise;
  });

  await waitFor(() => {
    assert.equal(currentSearchParams.get("threadId"), "thread-first");
    assert.equal(snapshots.at(-1)?.isBusy, true);
    assert.deepEqual(snapshots.at(-1)?.messages, []);
  });
  assert.deepEqual(restoredTexts, []);
  assert.equal(deleteCount, 0);
  assert.equal(editStreamCount, 0);
  assert.deepEqual(
    queryClient
      .getQueryData<Message[]>(queryKeys.threadMessages(apiUrl, "thread-first"))
      ?.map((message) => message.id),
    [],
  );

  await act(async () => {
    assert.ok(busyHandle);
    assert.equal(runRegistry?.settleThreadRun(busyHandle), true);
  });
  await waitFor(() => {
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.equal(snapshots.at(-1)?.error, null);
  });
});

test("pending thread creation is non-cancellable until the ordinary run is visible", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const createThread = createDeferred<Response>();
  const restoredTexts: string[] = [];
  const snapshots: RuntimeSnapshot[] = [];
  let currentSearchParams = new URLSearchParams({
    apiUrl,
    assistantId: "assistant-1",
    projectId: "project-1",
  });
  let runtimeControls: RuntimeControls | null = null;
  const streamRequests: string[] = [];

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
      return finishedUiStream("assistant-late");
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
    onRestoreSubmittedText: (text) => {
      restoredTexts.push(text);
    },
    onRuntimeSnapshot: (snapshot) => {
      snapshots.push(snapshot);
    },
    onUrlUpdate: (event) => {
      currentSearchParams = new URLSearchParams(event.searchParams);
    },
    queryClient,
  });

  await waitFor(() => assert.ok(runtimeControls));

  await act(async () => {
    runtimeControls?.submit(
      humanMessage("human-first", "first prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.equal(snapshots.at(-1)?.isBusy, true);
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.equal(snapshots.at(-1)?.canStop, false);
    assert.deepEqual(snapshots.at(-1)?.messages, []);
  });

  await act(async () => {
    runtimeControls?.stop();
  });

  await waitFor(() => {
    assert.equal(snapshots.at(-1)?.isBusy, true);
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.equal(snapshots.at(-1)?.error, null);
    assert.deepEqual(snapshots.at(-1)?.messages, []);
  });
  assert.deepEqual(restoredTexts, []);

  await act(async () => {
    createThread.resolve(
      Response.json(threadFixture("thread-late", "project-1")),
    );
    await createThread.promise;
  });

  await waitFor(() => {
    assert.deepEqual(streamRequests, [
      "/api/v1/chat/threads/thread-late/runs/stream",
    ]);
    assert.equal(currentSearchParams.get("threadId"), "thread-late");
  });
});

test("explicit new chat reset retires pending ownership and retains the late empty thread", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const createThread = createDeferred<Response>();
  const restoredTexts: string[] = [];
  const snapshots: RuntimeSnapshot[] = [];
  let createSignal: AbortSignal | null = null;
  let currentSearchParams = new URLSearchParams({
    apiUrl,
    assistantId: "assistant-1",
    projectId: "project-1",
  });
  let runtimeControls: RuntimeControls | null = null;
  const streamRequests: string[] = [];
  let deleteCount = 0;

  installFetchMock(t, (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      createSignal = request.signal;
      return createThread.promise;
    }
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-late/runs/stream"
    ) {
      streamRequests.push(url.pathname);
      return finishedUiStream("assistant-late");
    }
    if (request.method === "DELETE") {
      deleteCount += 1;
      return new Response(null, { status: 204 });
    }
    const defaultResponse = defaultFetchResponse(request);
    if (defaultResponse) {
      return defaultResponse;
    }
    return new Response("Unexpected request", { status: 500 });
  });

  renderRuntime({
    initialData,
    initialSearchParams: currentSearchParams.toString(),
    onRuntimeControls: (controls) => {
      runtimeControls = controls;
    },
    onRestoreSubmittedText: (text) => {
      restoredTexts.push(text);
    },
    onRuntimeSnapshot: (snapshot) => {
      snapshots.push(snapshot);
    },
    onUrlUpdate: (event) => {
      currentSearchParams = new URLSearchParams(event.searchParams);
    },
    queryClient,
  });

  await waitFor(() => assert.ok(runtimeControls));

  await act(async () => {
    runtimeControls?.submit(
      humanMessage("human-first", "first prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.equal(createSignal?.aborted, false);
    assert.equal(snapshots.at(-1)?.isBusy, true);
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.deepEqual(snapshots.at(-1)?.messages, []);
  });

  await act(async () => {
    runtimeControls?.resetPendingNewThreadSubmission();
  });

  await waitFor(() => {
    assert.equal(createSignal?.aborted, false);
    assert.equal(snapshots.at(-1)?.isBusy, false);
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.equal(snapshots.at(-1)?.error, null);
    assert.deepEqual(snapshots.at(-1)?.messages, []);
  });
  assert.deepEqual(restoredTexts, []);

  await act(async () => {
    createThread.resolve(
      Response.json(threadFixture("thread-late", "project-1")),
    );
    await createThread.promise;
  });

  assert.deepEqual(streamRequests, []);
  assert.equal(deleteCount, 0);
  assert.equal(
    queryClient.getQueryData(queryKeys.threadMessages(apiUrl, "thread-late")),
    undefined,
  );
  assert.equal(currentSearchParams.get("threadId"), null);
});

test("pending-submission reset does not affect a visible ordinary stream", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const streamResponse = createDeferred<Response>();
  const restoredTexts: string[] = [];
  const snapshots: RuntimeSnapshot[] = [];
  let currentSearchParams = new URLSearchParams({
    apiUrl,
    assistantId: "assistant-1",
    projectId: "project-1",
  });
  let runtimeControls: RuntimeControls | null = null;
  let streamSignal: AbortSignal | null = null;
  const streamRequests: string[] = [];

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
      streamSignal = request.signal;
      streamRequests.push(url.pathname);
      return streamResponse.promise;
    }
    const defaultResponse = defaultFetchResponse(request);
    if (defaultResponse) {
      return defaultResponse;
    }
    return new Response("Unexpected request", { status: 500 });
  });

  renderRuntime({
    initialData,
    initialSearchParams: currentSearchParams.toString(),
    onRuntimeControls: (controls) => {
      runtimeControls = controls;
    },
    onRestoreSubmittedText: (text) => {
      restoredTexts.push(text);
    },
    onRuntimeSnapshot: (snapshot) => {
      snapshots.push(snapshot);
    },
    onUrlUpdate: (event) => {
      currentSearchParams = new URLSearchParams(event.searchParams);
    },
    queryClient,
  });

  await waitFor(() => assert.ok(runtimeControls));

  await act(async () => {
    runtimeControls?.submit(
      humanMessage("human-first", "first prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.deepEqual(streamRequests, [
      "/api/v1/chat/threads/thread-first/runs/stream",
    ]);
    assert.equal(streamSignal?.aborted, false);
    assert.equal(currentSearchParams.get("threadId"), "thread-first");
    assert.equal(snapshots.at(-1)?.isLoading, true);
  });

  await act(async () => {
    runtimeControls?.resetPendingNewThreadSubmission();
  });

  await waitFor(() => {
    assert.equal(streamSignal?.aborted, false);
    assert.equal(currentSearchParams.get("threadId"), "thread-first");
    assert.equal(snapshots.at(-1)?.isLoading, true);
    assert.equal(snapshots.at(-1)?.error, null);
    assert.deepEqual(
      snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-first"],
    );
  });
  assert.deepEqual(restoredTexts, []);

  await act(async () => {
    streamResponse.resolve(finishedUiStream("assistant-first"));
    await streamResponse.promise;
  });

  await waitFor(() =>
    assertThreadMessageIds(queryClient, "thread-first", [
      "human-first",
      "assistant-first",
    ]),
  );
});

test("newly created thread remains loading after navigation commit and stop aborts it", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const streamResponse = createDeferred<Response>();
  const restoredTexts: string[] = [];
  const snapshots: RuntimeSnapshot[] = [];
  let currentSearchParams = new URLSearchParams({
    apiUrl,
    assistantId: "assistant-1",
    projectId: "project-1",
  });
  let runtimeControls: RuntimeControls | null = null;
  let streamSignal: AbortSignal | null = null;
  const streamRequests: string[] = [];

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
      streamSignal = request.signal;
      streamRequests.push(url.pathname);
      return streamResponse.promise;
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
    onRestoreSubmittedText: (text) => {
      restoredTexts.push(text);
    },
    onRuntimeSnapshot: (snapshot) => {
      snapshots.push(snapshot);
    },
    onUrlUpdate: (event) => {
      currentSearchParams = new URLSearchParams(event.searchParams);
    },
    queryClient,
  });

  await waitFor(() => assert.ok(runtimeControls));

  await act(async () => {
    runtimeControls?.submit(
      humanMessage("human-first", "first prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.deepEqual(streamRequests, [
      "/api/v1/chat/threads/thread-first/runs/stream",
    ]);
    assert.equal(snapshots.at(-1)?.isLoading, true);
    assert.equal(currentSearchParams.get("threadId"), "thread-first");
  });

  await act(async () => {
    runtimeControls?.stop();
  });

  await waitFor(() => {
    assert.equal(streamSignal?.aborted, true);
    assert.equal(snapshots.at(-1)?.isLoading, false);
  });
  assert.equal(currentSearchParams.get("threadId"), "thread-first");
  assert.deepEqual(restoredTexts, ["first prompt"]);

  await act(async () => {
    streamResponse.resolve(finishedUiStream("assistant-late"));
    await streamResponse.promise;
  });

  await waitFor(() =>
    assert.deepEqual(
      queryClient
        .getQueryData<
          Message[]
        >(queryKeys.threadMessages(apiUrl, "thread-first"))
        ?.map((message) => message.id),
      ["human-first"],
    ),
  );
});

test("visible newly created stream blocks follow-up actions before issuing requests", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const streamResponse = createDeferred<Response>();
  const snapshots: RuntimeSnapshot[] = [];
  let currentSearchParams = new URLSearchParams({
    apiUrl,
    assistantId: "assistant-1",
    projectId: "project-1",
  });
  let runtimeControls: RuntimeControls | null = null;
  const editRequests: string[] = [];
  const rerunRequests: string[] = [];
  const streamRequests: string[] = [];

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
      return streamResponse.promise;
    }
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-first/runs/stream"
    ) {
      editRequests.push(url.pathname);
      return finishedUiStream("assistant-edit");
    }
    if (
      request.method === "POST" &&
      url.pathname ===
        "/api/v1/chat/threads/thread-first/messages/assistant-first/rerun/stream"
    ) {
      rerunRequests.push(url.pathname);
      return finishedUiStream("assistant-rerun");
    }
    const defaultResponse = defaultFetchResponse(request);
    if (defaultResponse) {
      return defaultResponse;
    }
    return new Response("Unexpected request", { status: 500 });
  });

  renderRuntime({
    initialData,
    initialSearchParams: currentSearchParams.toString(),
    onRuntimeControls: (controls) => {
      runtimeControls = controls;
    },
    onRuntimeSnapshot: (snapshot) => {
      snapshots.push(snapshot);
    },
    onUrlUpdate: (event) => {
      currentSearchParams = new URLSearchParams(event.searchParams);
    },
    queryClient,
  });

  await waitFor(() => assert.ok(runtimeControls));

  await act(async () => {
    runtimeControls?.submit(
      humanMessage("human-first", "first prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.equal(currentSearchParams.get("threadId"), "thread-first");
    assert.equal(snapshots.at(-1)?.isLoading, true);
    assert.deepEqual(streamRequests, [
      "/api/v1/chat/threads/thread-first/runs/stream",
    ]);
  });

  await act(async () => {
    runtimeControls?.submit(
      humanMessage("human-follow-up", "follow-up prompt"),
      runContext("project-1"),
    );
    runtimeControls?.edit(
      "human-first",
      "edited prompt",
      runContext("project-1"),
    );
  });
  requireRuntimeControls(runtimeControls).rerun(
    "assistant-first",
    runContext("project-1"),
  );

  assert.deepEqual(streamRequests, [
    "/api/v1/chat/threads/thread-first/runs/stream",
  ]);
  assert.deepEqual(editRequests, []);
  assert.deepEqual(rerunRequests, []);
  assertThreadMessageIds(queryClient, "thread-first", ["human-first"]);

  await act(async () => {
    streamResponse.resolve(finishedUiStream("assistant-first"));
    await streamResponse.promise;
  });

  await waitFor(() => {
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.deepEqual(
      snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-first", "assistant-first"],
    );
  });
});

test("visible newly created stream failure surfaces on the selected thread", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const streamResponse = createDeferred<Response>();
  const snapshots: RuntimeSnapshot[] = [];
  let currentSearchParams = new URLSearchParams({
    apiUrl,
    assistantId: "assistant-1",
    projectId: "project-1",
  });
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
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      return Response.json(threadFixture("thread-first", "project-1"));
    }
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-first/runs/stream"
    ) {
      return streamResponse.promise;
    }
    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/chat/threads/thread-first/messages"
    ) {
      return Response.json([humanMessage("human-first", "first prompt")]);
    }
    const defaultResponse = defaultFetchResponse(request);
    if (defaultResponse) {
      return defaultResponse;
    }
    return new Response("Unexpected request", { status: 500 });
  });

  renderRuntime({
    initialData,
    initialSearchParams: currentSearchParams.toString(),
    onRuntimeControls: (controls) => {
      runtimeControls = controls;
    },
    onRuntimeSnapshot: (snapshot) => {
      snapshots.push(snapshot);
    },
    onUrlUpdate: (event) => {
      currentSearchParams = new URLSearchParams(event.searchParams);
    },
    queryClient,
  });

  await waitFor(() => assert.ok(runtimeControls));

  await act(async () => {
    runtimeControls?.submit(
      humanMessage("human-first", "first prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.equal(currentSearchParams.get("threadId"), "thread-first");
    assert.equal(snapshots.at(-1)?.isLoading, true);
  });

  await act(async () => {
    streamResponse.resolve(new Response("stream failed", { status: 500 }));
    await streamResponse.promise;
  });

  await waitFor(() => {
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.match(
      snapshots.at(-1)?.error?.message ?? "",
      /Chat stream request failed|stream failed/,
    );
    assert.deepEqual(
      snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-first"],
    );
  });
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
      humanMessage("human-new", "new prompt"),
      runContext("project-1"),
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

test("stop aborts a replacement canonical fetch and ignores its late response", async (t) => {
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
  const canonicalResponse = createDeferred<Response>();
  const snapshots: RuntimeSnapshot[] = [];
  let canonicalSignal: AbortSignal | null = null;
  let replacementSignal: AbortSignal | null = null;
  let runRegistry: RunRegistryTestControls | null = null;
  let runtimeControls: RuntimeControls | null = null;

  installFetchMock(t, (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname ===
        "/api/v1/chat/threads/thread-1/messages/assistant-old/rerun/stream"
    ) {
      replacementSignal = request.signal;
      return finishedUiStream("assistant-stream-only");
    }
    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/chat/threads/thread-1/messages"
    ) {
      canonicalSignal = request.signal;
      return canonicalResponse.promise;
    }
    return (
      defaultFetchResponse(request) ??
      new Response("Unexpected request", { status: 500 })
    );
  });

  renderRuntime({
    initialData,
    initialSearchParams: new URLSearchParams({
      apiUrl,
      assistantId: "assistant-1",
      projectId: "project-1",
      threadId: "thread-1",
    }).toString(),
    onRunRegistry: (controls) => {
      runRegistry = controls;
    },
    onRuntimeControls: (controls) => {
      runtimeControls = controls;
    },
    onRuntimeSnapshot: (snapshot) => {
      snapshots.push(snapshot);
    },
    queryClient,
  });

  await waitFor(() => {
    assert.ok(runRegistry);
    assert.ok(runtimeControls);
  });
  await act(async () => {
    runtimeControls?.rerun("assistant-old", runContext("project-1"));
  });
  await waitFor(() => {
    assert.equal(replacementSignal?.aborted, false);
    assert.equal(canonicalSignal?.aborted, false);
    assert.equal(snapshots.at(-1)?.isLoading, true);
  });

  await act(async () => {
    runtimeControls?.stop();
  });
  await waitFor(() => {
    assert.equal(replacementSignal?.aborted, true);
    assert.equal(canonicalSignal?.aborted, true);
    assert.equal(snapshots.at(-1)?.isLoading, false);
  });

  await act(async () => {
    canonicalResponse.resolve(
      Response.json([
        chatMessageReadFixture({
          content: "edited prompt",
          id: "human-old",
          role: "human",
        }),
        chatMessageReadFixture({
          content: "late canonical answer",
          id: "assistant-late",
          role: "ai",
        }),
      ]),
    );
    await canonicalResponse.promise;
  });

  assert.deepEqual(
    queryClient.getQueryData(queryKeys.threadMessages(apiUrl, "thread-1")),
    initialMessages,
  );
  assert.equal(snapshots.at(-1)?.error, null);

  let successorHandle: ChatRunHandle | null = null;
  await act(async () => {
    successorHandle =
      runRegistry?.tryStartThreadRun({
        apiUrl,
        projectId: "project-1",
        threadId: "thread-1",
      }) ?? null;
  });
  assert.ok(successorHandle);
  const acquiredHandle = successorHandle;
  await act(async () => {
    assert.equal(runRegistry?.settleThreadRun(acquiredHandle), true);
  });
});

test("edit keeps prior messages and active ownership until canonical messages install", async (t) => {
  const initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-1", "project-1"),
  ]);
  const queryClient = createQueryClient(initialData);
  const savedSelection = selectedRunContext({
    documentId: "doc-old",
    selectedText: "saved selection",
  }).selection;
  assert.ok(savedSelection);
  const initialMessages: Message[] = [
    {
      ...humanMessage("human-old", "old prompt"),
      metadata: {
        backend_message_id: "human-old",
        selection: savedSelection,
      },
    },
    assistantMessage("assistant-old", "old answer"),
  ];
  queryClient.setQueryData(
    queryKeys.threadMessages(apiUrl, "thread-1"),
    initialMessages,
  );
  const editStream = createDeferred<Response>();
  const canonicalResponse = createDeferred<Response>();
  const snapshots: RuntimeSnapshot[] = [];
  const canonicalRequests: Request[] = [];
  let editRequestCount = 0;
  let followUpRequestCount = 0;
  let runtimeControls: RuntimeControls | null = null;
  installFetchMock(t, (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname ===
        "/api/v1/chat/threads/thread-1/messages/human-old/edit/stream"
    ) {
      editRequestCount += 1;
      return editStream.promise;
    }
    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/chat/threads/thread-1/messages"
    ) {
      canonicalRequests.push(request);
      return canonicalResponse.promise;
    }
    if (
      request.method === "POST" &&
      (url.pathname === "/api/v1/chat/threads/thread-1/runs/stream" ||
        url.pathname.endsWith("/rerun/stream"))
    ) {
      followUpRequestCount += 1;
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
  const controls = requireRuntimeControls(runtimeControls);

  await act(async () => {
    controls.edit("human-old", "edited prompt", runContext("project-1"), {
      selectionMutation: { kind: "clear" },
    });
  });

  assert.equal(editRequestCount, 1);
  assert.equal(snapshots.at(-1)?.isLoading, true);
  assert.deepEqual(
    queryClient.getQueryData(queryKeys.threadMessages(apiUrl, "thread-1")),
    initialMessages,
  );

  await act(async () => {
    editStream.resolve(finishedUiStream("assistant-stream-only"));
    await editStream.promise;
  });
  await waitFor(() => assert.equal(canonicalRequests.length, 1));
  assert.equal(canonicalRequests[0]?.cache, "no-store");
  assert.equal(snapshots.at(-1)?.isLoading, true);
  assert.deepEqual(
    queryClient.getQueryData(queryKeys.threadMessages(apiUrl, "thread-1")),
    initialMessages,
  );

  await act(async () => {
    controls.submit(
      humanMessage("human-blocked", "blocked follow-up"),
      runContext("project-1"),
    );
    controls.rerun("assistant-old", runContext("project-1"));
  });
  assert.equal(followUpRequestCount, 0);

  await act(async () => {
    canonicalResponse.resolve(
      Response.json([
        chatMessageReadFixture({
          content: "edited prompt",
          id: "human-old",
          role: "human",
        }),
        chatMessageReadFixture({
          content: "canonical answer",
          id: "assistant-canonical",
          role: "ai",
        }),
      ]),
    );
    await canonicalResponse.promise;
  });

  await waitFor(() => {
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.deepEqual(
      queryClient
        .getQueryData<Message[]>(queryKeys.threadMessages(apiUrl, "thread-1"))
        ?.map((message) => [message.id, messageText(message)]),
      [
        ["human-old", "edited prompt"],
        ["assistant-canonical", "canonical answer"],
      ],
    );
  });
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
      humanMessage("human-new", "new prompt"),
      runContext("project-1"),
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
