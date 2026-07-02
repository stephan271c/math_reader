import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { act, waitFor } from "@testing-library/react";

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
  renderRuntime,
  runContext,
  threadFixture,
  type RouteControls,
  type RuntimeControls,
  type RuntimeSnapshot,
} from "./use-chat-actions-test-utils";

test("stale first submit create does not abort later concrete-thread submit", async (t) => {
  const initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-2", "project-1"),
  ]);
  const queryClient = createQueryClient(initialData);
  queryClient.setQueryData(queryKeys.threadMessages(apiUrl, "thread-2"), [
    humanMessage("human-visible", "visible prompt"),
  ]);
  const createThread = createDeferred<Response>();
  const concreteStream = createDeferred<Response>();
  const snapshots: RuntimeSnapshot[] = [];
  const streamRequests: Array<{ path: string; signal: AbortSignal }> = [];
  let currentSearchParams = new URLSearchParams({
    apiUrl,
    assistantId: "assistant-1",
    projectId: "project-1",
  });
  let routeControls: RouteControls | null = null;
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
      url.pathname === "/api/v1/chat/threads/thread-2/runs/stream"
    ) {
      streamRequests.push({ path: url.pathname, signal: request.signal });
      return concreteStream.promise;
    }

    if (request.method === "POST" && url.pathname.includes("/runs/stream")) {
      streamRequests.push({ path: url.pathname, signal: request.signal });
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
    }).toString(),
    onRouteControls: (controls) => {
      routeControls = controls;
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
    assert.ok(routeControls);
    assert.ok(runtimeControls);
  });

  await act(async () => {
    runtimeControls?.submit(
      humanMessage("human-first", "first prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.equal(snapshots.at(-1)?.isLoading, true);
    assert.deepEqual(
      snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-first"],
    );
  });

  await act(async () => {
    routeControls?.setThreadId("thread-2");
  });

  await waitFor(() => {
    assert.equal(currentSearchParams.get("threadId"), "thread-2");
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.equal(snapshots.at(-1)?.error, null);
    assert.deepEqual(
      snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-visible"],
    );
  });

  await act(async () => {
    runtimeControls?.submit(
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
    assert.equal(streamRequests[0]?.signal.aborted, false);
    assert.equal(snapshots.at(-1)?.isLoading, true);
    assert.deepEqual(
      queryClient
        .getQueryData<Message[]>(queryKeys.threadMessages(apiUrl, "thread-2"))
        ?.map((message) => message.id),
      ["human-visible", "human-concrete"],
    );
  });

  const staleThread = threadFixture("thread-stale", "project-1");
  await act(async () => {
    createThread.resolve(Response.json(staleThread));
    await createThread.promise;
  });

  assert.equal(currentSearchParams.get("threadId"), "thread-2");
  assert.equal(streamRequests.length, 1);
  assert.equal(streamRequests[0]?.signal.aborted, false);
  assert.equal(
    queryClient.getQueryData(queryKeys.threadMessages(apiUrl, "thread-stale")),
    undefined,
  );
  assert.equal(
    queryClient
      .getQueryData<ChatThread[]>(queryKeys.projectThreads(apiUrl, "project-1"))
      ?.some((thread) => thread.id === "thread-stale"),
    false,
  );

  await act(async () => {
    concreteStream.resolve(finishedUiStream("assistant-concrete"));
    await concreteStream.promise;
  });

  await waitFor(() => {
    assert.equal(currentSearchParams.get("threadId"), "thread-2");
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.equal(snapshots.at(-1)?.error, null);
    assert.deepEqual(
      queryClient
        .getQueryData<Message[]>(queryKeys.threadMessages(apiUrl, "thread-2"))
        ?.map((message) => message.id),
      ["human-visible", "human-concrete", "assistant-concrete"],
    );
    assert.deepEqual(
      snapshots.at(-1)?.messages.map((message) => message.id),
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
  const restoredTexts: string[] = [];
  const snapshots: RuntimeSnapshot[] = [];
  const streamRequests: Array<{ path: string; signal: AbortSignal }> = [];
  let currentSearchParams = new URLSearchParams({
    apiUrl,
    assistantId: "assistant-1",
    projectId: "project-1",
  });
  let routeControls: RouteControls | null = null;
  let runtimeControls: RuntimeControls | null = null;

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
      streamRequests.push({ path: url.pathname, signal: request.signal });
      return oldStream.promise;
    }

    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-2/runs/stream"
    ) {
      streamRequests.push({ path: url.pathname, signal: request.signal });
      return concreteStream.promise;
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
    onRestoreSubmittedText: (text) => {
      restoredTexts.push(text);
    },
    onRouteControls: (controls) => {
      routeControls = controls;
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
    assert.ok(routeControls);
    assert.ok(runtimeControls);
  });

  await act(async () => {
    runtimeControls?.submit(
      humanMessage("human-first", "first prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.equal(currentSearchParams.get("threadId"), "thread-old");
    assert.equal(streamRequests.length, 1);
    assert.equal(streamRequests[0]?.signal.aborted, false);
  });

  await act(async () => {
    routeControls?.setThreadId("thread-2");
  });

  await waitFor(() => {
    assert.equal(currentSearchParams.get("threadId"), "thread-2");
    assert.equal(streamRequests[0]?.signal.aborted, true);
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.equal(snapshots.at(-1)?.error, null);
    assert.deepEqual(
      snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-visible"],
    );
  });

  await act(async () => {
    runtimeControls?.submit(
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
    assert.equal(streamRequests[1]?.signal.aborted, false);
    assert.equal(snapshots.at(-1)?.isLoading, true);
    assert.deepEqual(
      queryClient
        .getQueryData<Message[]>(queryKeys.threadMessages(apiUrl, "thread-2"))
        ?.map((message) => message.id),
      ["human-visible", "human-concrete"],
    );
  });

  await act(async () => {
    runtimeControls?.stop();
  });

  await waitFor(() => {
    assert.equal(currentSearchParams.get("threadId"), "thread-2");
    assert.equal(streamRequests[1]?.signal.aborted, true);
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.equal(snapshots.at(-1)?.error, null);
  });
  assert.deepEqual(restoredTexts, ["concrete prompt"]);

  await act(async () => {
    oldStream.resolve(finishedUiStream("assistant-old-late"));
    concreteStream.resolve(finishedUiStream("assistant-concrete-late"));
    await Promise.all([oldStream.promise, concreteStream.promise]);
  });

  await waitFor(() => {
    assert.equal(currentSearchParams.get("threadId"), "thread-2");
    assert.deepEqual(restoredTexts, ["concrete prompt"]);
    assert.deepEqual(
      queryClient
        .getQueryData<Message[]>(queryKeys.threadMessages(apiUrl, "thread-old"))
        ?.map((message) => message.id),
      ["human-first"],
    );
    assert.deepEqual(
      queryClient
        .getQueryData<Message[]>(queryKeys.threadMessages(apiUrl, "thread-2"))
        ?.map((message) => message.id),
      ["human-visible", "human-concrete"],
    );
  });
});

test("stale first submit create does not abort or rollback later concrete-thread edit", async (t) => {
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
  const snapshots: RuntimeSnapshot[] = [];
  const streamRequests: Array<{ path: string; signal: AbortSignal }> = [];
  let currentSearchParams = new URLSearchParams({
    apiUrl,
    assistantId: "assistant-1",
    projectId: "project-1",
  });
  let routeControls: RouteControls | null = null;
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
      url.pathname ===
        "/api/v1/chat/threads/thread-2/messages/human-visible/edit/stream"
    ) {
      streamRequests.push({ path: url.pathname, signal: request.signal });
      return editStream.promise;
    }

    if (request.method === "POST" && url.pathname.includes("/runs/stream")) {
      streamRequests.push({ path: url.pathname, signal: request.signal });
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
    }).toString(),
    onRouteControls: (controls) => {
      routeControls = controls;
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
    assert.ok(routeControls);
    assert.ok(runtimeControls);
  });

  await act(async () => {
    runtimeControls?.submit(
      humanMessage("human-first", "first prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.equal(snapshots.at(-1)?.isLoading, true);
    assert.deepEqual(
      snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-first"],
    );
  });

  await act(async () => {
    routeControls?.setThreadId("thread-2");
  });

  await waitFor(() => {
    assert.equal(currentSearchParams.get("threadId"), "thread-2");
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.equal(snapshots.at(-1)?.error, null);
    assert.deepEqual(
      snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-visible", "assistant-visible"],
    );
  });

  await act(async () => {
    runtimeControls?.edit(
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
    assert.equal(streamRequests[0]?.signal.aborted, false);
    assert.equal(snapshots.at(-1)?.isLoading, true);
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

  const staleThread = threadFixture("thread-stale", "project-1");
  await act(async () => {
    createThread.resolve(Response.json(staleThread));
    await createThread.promise;
  });

  assert.equal(currentSearchParams.get("threadId"), "thread-2");
  assert.equal(streamRequests[0]?.signal.aborted, false);
  assert.equal(
    queryClient.getQueryData(queryKeys.threadMessages(apiUrl, "thread-stale")),
    undefined,
  );
  assert.equal(
    queryClient
      .getQueryData<ChatThread[]>(queryKeys.projectThreads(apiUrl, "project-1"))
      ?.some((thread) => thread.id === "thread-stale"),
    false,
  );

  await act(async () => {
    editStream.resolve(finishedUiStream("assistant-edited"));
    await editStream.promise;
  });

  await waitFor(() => {
    assert.equal(currentSearchParams.get("threadId"), "thread-2");
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.equal(snapshots.at(-1)?.error, null);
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

test("stale first submit create does not abort or rollback later concrete-thread rerun", async (t) => {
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
  const snapshots: RuntimeSnapshot[] = [];
  const streamRequests: Array<{ path: string; signal: AbortSignal }> = [];
  let currentSearchParams = new URLSearchParams({
    apiUrl,
    assistantId: "assistant-1",
    projectId: "project-1",
  });
  let routeControls: RouteControls | null = null;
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
      url.pathname ===
        "/api/v1/chat/threads/thread-2/messages/assistant-visible/rerun/stream"
    ) {
      streamRequests.push({ path: url.pathname, signal: request.signal });
      return rerunStream.promise;
    }

    if (request.method === "POST" && url.pathname.includes("/runs/stream")) {
      streamRequests.push({ path: url.pathname, signal: request.signal });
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
    }).toString(),
    onRouteControls: (controls) => {
      routeControls = controls;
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
    assert.ok(routeControls);
    assert.ok(runtimeControls);
  });

  await act(async () => {
    runtimeControls?.submit(
      humanMessage("human-first", "first prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.equal(snapshots.at(-1)?.isLoading, true);
    assert.deepEqual(
      snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-first"],
    );
  });

  await act(async () => {
    routeControls?.setThreadId("thread-2");
  });

  await waitFor(() => {
    assert.equal(currentSearchParams.get("threadId"), "thread-2");
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.equal(snapshots.at(-1)?.error, null);
    assert.deepEqual(
      snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-visible", "assistant-visible"],
    );
  });

  await act(async () => {
    runtimeControls?.rerun("assistant-visible", runContext("project-1"));
  });

  await waitFor(() => {
    assert.equal(streamRequests.length, 1);
    assert.equal(
      streamRequests[0]?.path,
      "/api/v1/chat/threads/thread-2/messages/assistant-visible/rerun/stream",
    );
    assert.equal(streamRequests[0]?.signal.aborted, false);
    assert.equal(snapshots.at(-1)?.isLoading, true);
    assert.deepEqual(
      queryClient
        .getQueryData<Message[]>(queryKeys.threadMessages(apiUrl, "thread-2"))
        ?.map((message) => message.id),
      ["human-visible"],
    );
  });

  const staleThread = threadFixture("thread-stale", "project-1");
  await act(async () => {
    createThread.resolve(Response.json(staleThread));
    await createThread.promise;
  });

  assert.equal(currentSearchParams.get("threadId"), "thread-2");
  assert.equal(streamRequests[0]?.signal.aborted, false);
  assert.equal(
    queryClient.getQueryData(queryKeys.threadMessages(apiUrl, "thread-stale")),
    undefined,
  );
  assert.equal(
    queryClient
      .getQueryData<ChatThread[]>(queryKeys.projectThreads(apiUrl, "project-1"))
      ?.some((thread) => thread.id === "thread-stale"),
    false,
  );

  await act(async () => {
    rerunStream.resolve(finishedUiStream("assistant-rerun"));
    await rerunStream.promise;
  });

  await waitFor(() => {
    assert.equal(currentSearchParams.get("threadId"), "thread-2");
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.equal(snapshots.at(-1)?.error, null);
    assert.deepEqual(
      queryClient
        .getQueryData<Message[]>(queryKeys.threadMessages(apiUrl, "thread-2"))
        ?.map((message) => message.id),
      ["human-visible", "assistant-rerun"],
    );
  });
});
