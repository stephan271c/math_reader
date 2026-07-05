import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { act, waitFor } from "@testing-library/react";

import type { ChatThreadWorkspaceStateUpdateForApi } from "@/lib/chat-api";
import type { ChatThread, Message } from "@/lib/chat-types";
import {
  selectedProjectThreadHistoryInfiniteData,
  selectedProjectThreadHistoryInfiniteKey,
} from "@/lib/project-thread-history-cache";
import { projectThreadInfiniteData } from "@/lib/project-thread-pagination";
import { queryKeys } from "@/lib/query-keys";
import {
  apiUrl,
  assistantMessage,
  assertThreadMessageIds,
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
  requireRuntimeControls,
  runContext,
  threadFixture,
  type RouteControls,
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

test("first submit exposes pending message, creates a thread, and streams into the new cache key", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const createThread = createDeferred<Response>();
  const streamResponse = createDeferred<Response>();
  const listKey = queryKeys.projectThreads(apiUrl, "project-1");
  const infiniteKey = selectedProjectThreadHistoryInfiniteKey(
    apiUrl,
    "project-1",
  );
  const cachedList = [threadFixture("thread-existing", "project-1")];
  const cachedInfinite = selectedProjectThreadHistoryInfiniteData(cachedList);
  const invalidations: unknown[] = [];
  const snapshots: RuntimeSnapshot[] = [];
  let currentSearchParams = new URLSearchParams({
    apiUrl,
    assistantId: "assistant-1",
    projectId: "project-1",
  });
  let runtimeControls: RuntimeControls | null = null;
  const streamRequests: string[] = [];

  queryClient.setQueryData(listKey, cachedList);
  queryClient.setQueryData(infiniteKey, cachedInfinite);
  t.mock.method(queryClient, "invalidateQueries", (filters: unknown) => {
    invalidations.push(filters);
    return Promise.resolve();
  });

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
    assert.deepEqual(
      messages.map((message) => message.id),
      ["human-first"],
    );
    assert.equal(
      queryClient.getQueryData<ChatThread>(
        queryKeys.chatThread(apiUrl, "thread-first"),
      )?.id,
      "thread-first",
    );
    assert.deepEqual(invalidations, [
      {
        queryKey: queryKeys.projectThreadsRoot(apiUrl, "project-1"),
      },
    ]);
  });
  const createdThread = threadFixture("thread-first", "project-1");
  const expectedThreads = [createdThread, ...cachedList];
  assert.deepEqual(queryClient.getQueryData(listKey), expectedThreads);
  assert.deepEqual(
    queryClient.getQueryData(infiniteKey),
    selectedProjectThreadHistoryInfiniteData(expectedThreads),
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
});

test("selected-history helper key is isolated from other infinite thread profiles", () => {
  const queryClient = createQueryClient(initialWorkspaceData(""));
  const selectedKey = selectedProjectThreadHistoryInfiniteKey(
    apiUrl,
    "project-1",
  );
  const otherProfileKey = queryKeys.projectThreadsInfinite(
    apiUrl,
    "project-1",
    "unrendered-test-profile",
  );
  const otherProfileData = selectedProjectThreadHistoryInfiniteData([
    threadFixture("thread-other-profile", "project-1"),
  ]);
  const selectedData = selectedProjectThreadHistoryInfiniteData([
    threadFixture("thread-selected", "project-1"),
  ]);

  queryClient.setQueryData(otherProfileKey, otherProfileData);

  assert.equal(queryClient.getQueryData(selectedKey), undefined);

  queryClient.setQueryData(selectedKey, selectedData);

  assert.deepEqual(queryClient.getQueryData(selectedKey), selectedData);
  assert.deepEqual(queryClient.getQueryData(otherProfileKey), otherProfileData);
});

test("first submit starts stream and navigation before captured workspace persistence resolves", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const createThread = createDeferred<Response>();
  const workspacePatch = createDeferred<Response>();
  const listKey = queryKeys.projectThreads(apiUrl, "project-1");
  const infiniteKey = queryKeys.projectThreadsInfinite(
    apiUrl,
    "project-1",
    "unrendered-test-profile",
  );
  const unrenderedProfilePagination = {
    appendLimit: 3,
    appendVisibleCount: 2,
    initialLimit: 3,
    initialVisibleCount: 2,
  };
  const staleListedThread: ChatThread = {
    ...threadFixture("thread-first", "project-1"),
    workspaceState: {
      activeDocumentId: "stale-doc",
      openDocumentIds: ["stale-doc"],
      pageByDocumentId: { "stale-doc": 9 },
      schemaVersion: 1,
    },
  };
  const cachedList = [staleListedThread];
  const cachedInfinite = projectThreadInfiniteData(
    unrenderedProfilePagination,
    cachedList,
  );
  queryClient.setQueryData(listKey, cachedList);
  queryClient.setQueryData(infiniteKey, cachedInfinite);
  const workspacePatchBodies: unknown[] = [];
  const streamRequests: string[] = [];
  let createRequestCount = 0;
  let capturedWorkspaceState: ChatThreadWorkspaceStateUpdateForApi = {
    activeDocumentId: "backend-doc",
    openDocumentIds: ["backend-doc"],
    pageByDocumentId: { "backend-doc": 2 },
  };
  let currentSearchParams = new URLSearchParams({
    apiUrl,
    assistantId: "assistant-1",
    projectId: "project-1",
  });
  let runtimeControls: RuntimeControls | null = null;

  installFetchMock(t, async (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      createRequestCount += 1;
      return createThread.promise;
    }
    if (
      request.method === "PATCH" &&
      url.pathname === "/api/v1/chat/threads/thread-first/workspace-state"
    ) {
      const body = await request.clone().json();
      workspacePatchBodies.push(body);
      return workspacePatch.promise;
    }
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-first/runs/stream"
    ) {
      streamRequests.push(url.pathname);
      return finishedUiStream("assistant-first");
    }
    const defaultResponse = defaultFetchResponse(request);
    if (defaultResponse) {
      return defaultResponse;
    }
    return new Response("Unexpected request", { status: 500 });
  });

  renderRuntime({
    captureWorkspaceState: () => ({
      activeDocumentId: capturedWorkspaceState.activeDocumentId,
      openDocumentIds: [...capturedWorkspaceState.openDocumentIds],
      pageByDocumentId: { ...capturedWorkspaceState.pageByDocumentId },
    }),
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
      humanMessage("human-first", "first prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.equal(createRequestCount, 1);
  });
  capturedWorkspaceState = {
    activeDocumentId: "later-doc",
    openDocumentIds: ["later-doc"],
    pageByDocumentId: { "later-doc": 8 },
  };
  await act(async () => {
    createThread.resolve(
      Response.json(threadFixture("thread-first", "project-1")),
    );
    await createThread.promise;
  });

  await waitFor(() => {
    assert.deepEqual(workspacePatchBodies, [
      {
        activeDocumentId: "backend-doc",
        openDocumentIds: ["backend-doc"],
        pageByDocumentId: { "backend-doc": 2 },
      },
    ]);
    assert.deepEqual(streamRequests, [
      "/api/v1/chat/threads/thread-first/runs/stream",
    ]);
    assert.equal(currentSearchParams.get("threadId"), "thread-first");
  });

  await act(async () => {
    workspacePatch.resolve(
      Response.json({
        activeDocumentId: "backend-doc",
        openDocumentIds: ["backend-doc"],
        pageByDocumentId: { "backend-doc": 2 },
        schemaVersion: 1,
      }),
    );
    await workspacePatch.promise;
  });

  await waitFor(() => {
    assert.equal(currentSearchParams.get("threadId"), "thread-first");
  });
  assert.deepEqual(
    queryClient.getQueryData<ChatThread>(
      queryKeys.chatThread(apiUrl, "thread-first"),
    )?.workspaceState,
    threadFixture("thread-first", "project-1").workspaceState,
  );
  const expectedListedThread: ChatThread = {
    ...threadFixture("thread-first", "project-1"),
    workspaceState: {
      activeDocumentId: "backend-doc",
      openDocumentIds: ["backend-doc"],
      pageByDocumentId: { "backend-doc": 2 },
      schemaVersion: 1,
    },
  };
  assert.deepEqual(queryClient.getQueryData(listKey), [expectedListedThread]);
  assert.deepEqual(
    queryClient.getQueryData(infiniteKey),
    projectThreadInfiniteData(unrenderedProfilePagination, [
      expectedListedThread,
    ]),
  );
});

for (const { label, stopBeforeWorkspacePatch } of [
  { label: "finishes", stopBeforeWorkspacePatch: false },
  { label: "is stopped", stopBeforeWorkspacePatch: true },
] as const) {
  test(`first-submit workspace handoff persists after stream ${label} before patch resolves`, async (t) => {
    const initialData = initialWorkspaceData("project-1");
    const queryClient = createQueryClient(initialData);
    const workspacePatch = createDeferred<Response>();
    const capturedWorkspaceState: ChatThreadWorkspaceStateUpdateForApi = {
      activeDocumentId: "backend-doc",
      openDocumentIds: ["backend-doc"],
      pageByDocumentId: { "backend-doc": 2 },
    };
    const seededWorkspaceState = {
      ...capturedWorkspaceState,
      schemaVersion: 1 as const,
    };
    const persistedWorkspaceState = {
      activeDocumentId: "persisted-doc",
      openDocumentIds: ["persisted-doc"],
      pageByDocumentId: { "persisted-doc": 5 },
      schemaVersion: 1 as const,
    };
    const unrelatedThread: ChatThread = {
      ...threadFixture("thread-other", "project-1"),
      workspaceState: {
        activeDocumentId: "other-doc",
        openDocumentIds: ["other-doc"],
        pageByDocumentId: { "other-doc": 9 },
        schemaVersion: 1,
      },
    };
    const workspacePatchBodies: unknown[] = [];
    let runtimeControls: RuntimeControls | null = null;
    let streamSignal: AbortSignal | null = null;
    let workspacePatchSignal: AbortSignal | null = null;
    let streamRequests = 0;

    queryClient.setQueryData(
      queryKeys.chatThread(apiUrl, "thread-other"),
      unrelatedThread,
    );

    installFetchMock(t, async (request) => {
      const url = new URL(request.url);
      if (
        request.method === "POST" &&
        url.pathname === "/api/v1/projects/project-1/chat/threads"
      ) {
        return Response.json(threadFixture("thread-first", "project-1"));
      }
      if (
        request.method === "GET" &&
        url.pathname === "/api/v1/chat/threads/thread-first"
      ) {
        return Response.json({
          ...threadFixture("thread-first", "project-1"),
          workspaceState: seededWorkspaceState,
        });
      }
      if (
        request.method === "PATCH" &&
        url.pathname === "/api/v1/chat/threads/thread-first/workspace-state"
      ) {
        workspacePatchSignal = request.signal;
        workspacePatchBodies.push(await request.clone().json());
        return workspacePatch.promise;
      }
      if (
        request.method === "POST" &&
        url.pathname === "/api/v1/chat/threads/thread-first/runs/stream"
      ) {
        streamRequests += 1;
        streamSignal = request.signal;
        if (!stopBeforeWorkspacePatch) {
          return finishedUiStream("assistant-first");
        }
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
      captureWorkspaceState: () => ({
        activeDocumentId: capturedWorkspaceState.activeDocumentId,
        openDocumentIds: [...capturedWorkspaceState.openDocumentIds],
        pageByDocumentId: { ...capturedWorkspaceState.pageByDocumentId },
      }),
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
        humanMessage("human-first", "first prompt"),
        runContext("project-1"),
      );
    });

    await waitFor(() => {
      assert.equal(streamRequests, 1);
      assert.deepEqual(workspacePatchBodies, [capturedWorkspaceState]);
    });

    if (stopBeforeWorkspacePatch) {
      await act(async () => {
        runtimeControls?.stop();
      });
      await waitFor(() => {
        assert.equal(streamSignal?.aborted, true);
        assert.equal(workspacePatchSignal?.aborted, false);
      });
    } else {
      await waitFor(() => {
        assert.equal(streamSignal?.aborted, false);
        assert.equal(workspacePatchSignal?.aborted, false);
        assertThreadMessageIds(queryClient, "thread-first", [
          "human-first",
          "assistant-first",
        ]);
      });
    }

    await act(async () => {
      workspacePatch.resolve(Response.json(persistedWorkspaceState));
      await workspacePatch.promise;
    });

    await waitFor(() => {
      assert.deepEqual(
        queryClient.getQueryData<ChatThread>(
          queryKeys.chatThread(apiUrl, "thread-first"),
        )?.workspaceState,
        persistedWorkspaceState,
      );
    });
    assert.deepEqual(
      queryClient.getQueryData<ChatThread>(
        queryKeys.chatThread(apiUrl, "thread-other"),
      ),
      unrelatedThread,
    );
    assert.deepEqual(workspacePatchBodies, [capturedWorkspaceState]);
  });
}

test("first submit lets selected-thread refetch replace failed workspace patch seed", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const capturedWorkspaceState: ChatThreadWorkspaceStateUpdateForApi = {
    activeDocumentId: "backend-doc",
    openDocumentIds: ["backend-doc"],
    pageByDocumentId: { "backend-doc": 2 },
  };
  const workspacePatchBodies: unknown[] = [];
  let runtimeControls: RuntimeControls | null = null;

  installFetchMock(t, async (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      return Response.json(threadFixture("thread-first", "project-1"));
    }
    if (
      request.method === "PATCH" &&
      url.pathname === "/api/v1/chat/threads/thread-first/workspace-state"
    ) {
      workspacePatchBodies.push(await request.clone().json());
      return new Response(
        JSON.stringify({
          error: {
            code: "chat_workspace_state_invalid",
            details: { invalidDocumentIds: ["backend-doc"] },
            message: "Workspace patch rejected.",
            request_id: "req-workspace-rejected",
          },
        }),
        { headers: { "content-type": "application/json" }, status: 422 },
      );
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
    captureWorkspaceState: () => ({
      activeDocumentId: capturedWorkspaceState.activeDocumentId,
      openDocumentIds: [...capturedWorkspaceState.openDocumentIds],
      pageByDocumentId: { ...capturedWorkspaceState.pageByDocumentId },
    }),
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
      humanMessage("human-first", "first prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.deepEqual(workspacePatchBodies, [capturedWorkspaceState]);
    const workspaceState = queryClient.getQueryData<ChatThread>(
      queryKeys.chatThread(apiUrl, "thread-first"),
    )?.workspaceState;
    assert.deepEqual(
      workspaceState,
      threadFixture("thread-first", "project-1").workspaceState,
    );
  });
});

test("stop after failed first-submit workspace patch aborts the visible first stream", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const capturedWorkspaceState: ChatThreadWorkspaceStateUpdateForApi = {
    activeDocumentId: "backend-doc",
    openDocumentIds: ["backend-doc"],
    pageByDocumentId: { "backend-doc": 2 },
  };
  const workspacePatchBodies: unknown[] = [];
  let currentSearchParams = new URLSearchParams({
    apiUrl,
    assistantId: "assistant-1",
    projectId: "project-1",
  });
  let runtimeControls: RuntimeControls | null = null;
  let streamSignal: AbortSignal | null = null;

  installFetchMock(t, async (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      return Response.json(threadFixture("thread-first", "project-1"));
    }
    if (
      request.method === "PATCH" &&
      url.pathname === "/api/v1/chat/threads/thread-first/workspace-state"
    ) {
      workspacePatchBodies.push(await request.clone().json());
      return new Response(
        JSON.stringify({
          error: {
            code: "chat_workspace_state_invalid",
            details: { invalidDocumentIds: ["backend-doc"] },
            message: "Workspace patch rejected.",
            request_id: "req-workspace-rejected",
          },
        }),
        { headers: { "content-type": "application/json" }, status: 422 },
      );
    }
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-first/runs/stream"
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
    captureWorkspaceState: () => ({
      activeDocumentId: capturedWorkspaceState.activeDocumentId,
      openDocumentIds: [...capturedWorkspaceState.openDocumentIds],
      pageByDocumentId: { ...capturedWorkspaceState.pageByDocumentId },
    }),
    initialData,
    initialSearchParams: currentSearchParams.toString(),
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
      humanMessage("human-first", "first prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.deepEqual(workspacePatchBodies, [capturedWorkspaceState]);
    assert.equal(streamSignal?.aborted, false);
    const workspaceState = queryClient.getQueryData<ChatThread>(
      queryKeys.chatThread(apiUrl, "thread-first"),
    )?.workspaceState;
    assert.deepEqual(
      workspaceState,
      threadFixture("thread-first", "project-1").workspaceState,
    );
  });

  await act(async () => {
    runtimeControls?.stop();
  });

  await waitFor(() => {
    assert.equal(streamSignal?.aborted, true);
    assert.equal(currentSearchParams.get("threadId"), "thread-first");
  });
});

test("first submit restores a stale selected-thread refetch once without reverting later workspace patches", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const capturedWorkspaceState = {
    activeDocumentId: "captured-doc",
    openDocumentIds: ["captured-doc"],
    pageByDocumentId: { "captured-doc": 3 },
    schemaVersion: 1 as const,
  };
  const laterWorkspaceState = {
    activeDocumentId: "later-doc",
    openDocumentIds: ["later-doc"],
    pageByDocumentId: { "later-doc": 7 },
    schemaVersion: 1 as const,
  };
  let runtimeControls: RuntimeControls | null = null;
  let routeControls: RouteControls | null = null;
  let currentSearchParams = new URLSearchParams({
    apiUrl,
    assistantId: "assistant-1",
    projectId: "project-1",
  });
  let selectedThreadFetches = 0;

  installFetchMock(t, async (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      return Response.json(threadFixture("thread-first", "project-1"));
    }
    if (
      request.method === "PATCH" &&
      url.pathname === "/api/v1/chat/threads/thread-first/workspace-state"
    ) {
      return Response.json(capturedWorkspaceState);
    }
    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/chat/threads/thread-first"
    ) {
      selectedThreadFetches += 1;
      const workspaceState =
        selectedThreadFetches === 1
          ? threadFixture("thread-first", "project-1").workspaceState
          : laterWorkspaceState;
      return Response.json({
        ...threadFixture("thread-first", "project-1"),
        workspaceState,
      });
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
    captureWorkspaceState: () => ({
      activeDocumentId: capturedWorkspaceState.activeDocumentId,
      openDocumentIds: capturedWorkspaceState.openDocumentIds,
      pageByDocumentId: capturedWorkspaceState.pageByDocumentId,
    }),
    initialData,
    initialSearchParams: new URLSearchParams({
      apiUrl,
      assistantId: "assistant-1",
      projectId: "project-1",
    }).toString(),
    onRuntimeControls: (controls) => {
      runtimeControls = controls;
    },
    onRouteControls: (controls) => {
      routeControls = controls;
    },
    onUrlUpdate: (event) => {
      currentSearchParams = new URLSearchParams(event.searchParams);
    },
    queryClient,
  });

  await waitFor(() => assert.ok(runtimeControls));
  await waitFor(() => assert.ok(routeControls));

  await act(async () => {
    runtimeControls?.submit(
      humanMessage("human-first", "first prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.equal(selectedThreadFetches, 1);
    assert.equal(currentSearchParams.get("threadId"), "thread-first");
    assert.deepEqual(
      queryClient.getQueryData<ChatThread>(
        queryKeys.chatThread(apiUrl, "thread-first"),
      )?.workspaceState,
      threadFixture("thread-first", "project-1").workspaceState,
    );
  });

  await act(async () => {
    queryClient.setQueryData<ChatThread | undefined>(
      queryKeys.chatThread(apiUrl, "thread-first"),
      (thread) =>
        thread ? { ...thread, workspaceState: laterWorkspaceState } : thread,
    );
  });

  assert.deepEqual(
    queryClient.getQueryData<ChatThread>(
      queryKeys.chatThread(apiUrl, "thread-first"),
    )?.workspaceState,
    laterWorkspaceState,
  );

  await act(async () => {
    routeControls?.setThreadId(null);
  });
  await waitFor(() => {
    assert.equal(currentSearchParams.get("threadId"), null);
    assert.equal(selectedThreadFetches, 1);
  });

  await act(async () => {
    routeControls?.setThreadId("thread-first");
  });

  await waitFor(() => {
    assert.equal(selectedThreadFetches, 2);
    assert.equal(currentSearchParams.get("threadId"), "thread-first");
    assert.deepEqual(
      queryClient.getQueryData<ChatThread>(
        queryKeys.chatThread(apiUrl, "thread-first"),
      )?.workspaceState,
      laterWorkspaceState,
    );
  });
});

test("first submit route cleanup releases captured workspace owner before selected-thread refetch completes", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const firstSelectedThreadRefetch = createDeferred<Response>();
  const capturedWorkspaceState = {
    activeDocumentId: "captured-doc",
    openDocumentIds: ["captured-doc"],
    pageByDocumentId: { "captured-doc": 3 },
    schemaVersion: 1 as const,
  };
  const staleWorkspaceState = {
    activeDocumentId: "stale-doc",
    openDocumentIds: ["stale-doc"],
    pageByDocumentId: { "stale-doc": 4 },
    schemaVersion: 1 as const,
  };
  const latestWorkspaceState = {
    activeDocumentId: "latest-doc",
    openDocumentIds: ["latest-doc"],
    pageByDocumentId: { "latest-doc": 9 },
    schemaVersion: 1 as const,
  };
  let runtimeControls: RuntimeControls | null = null;
  let routeControls: RouteControls | null = null;
  let currentSearchParams = new URLSearchParams({
    apiUrl,
    assistantId: "assistant-1",
    projectId: "project-1",
  });
  let selectedThreadFetches = 0;

  installFetchMock(t, (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      return Response.json(threadFixture("thread-first", "project-1"));
    }
    if (
      request.method === "PATCH" &&
      url.pathname === "/api/v1/chat/threads/thread-first/workspace-state"
    ) {
      return Response.json(capturedWorkspaceState);
    }
    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/chat/threads/thread-first"
    ) {
      selectedThreadFetches += 1;
      if (selectedThreadFetches === 1) {
        return firstSelectedThreadRefetch.promise;
      }
      return Response.json({
        ...threadFixture("thread-first", "project-1"),
        workspaceState: latestWorkspaceState,
      });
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
    captureWorkspaceState: () => ({
      activeDocumentId: capturedWorkspaceState.activeDocumentId,
      openDocumentIds: capturedWorkspaceState.openDocumentIds,
      pageByDocumentId: capturedWorkspaceState.pageByDocumentId,
    }),
    initialData,
    initialSearchParams: currentSearchParams.toString(),
    onRuntimeControls: (controls) => {
      runtimeControls = controls;
    },
    onRouteControls: (controls) => {
      routeControls = controls;
    },
    onUrlUpdate: (event) => {
      currentSearchParams = new URLSearchParams(event.searchParams);
    },
    queryClient,
  });

  await waitFor(() => assert.ok(runtimeControls));
  await waitFor(() => assert.ok(routeControls));

  await act(async () => {
    runtimeControls?.submit(
      humanMessage("human-first", "first prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.equal(currentSearchParams.get("threadId"), "thread-first");
    assert.equal(selectedThreadFetches, 1);
    assert.deepEqual(
      queryClient.getQueryData<ChatThread>(
        queryKeys.chatThread(apiUrl, "thread-first"),
      )?.workspaceState,
      capturedWorkspaceState,
    );
  });

  await act(async () => {
    routeControls?.setThreadId(null);
  });
  await waitFor(() => {
    assert.equal(currentSearchParams.get("threadId"), null);
  });

  await act(async () => {
    firstSelectedThreadRefetch.resolve(
      Response.json({
        ...threadFixture("thread-first", "project-1"),
        workspaceState: staleWorkspaceState,
      }),
    );
    await firstSelectedThreadRefetch.promise;
  });

  await act(async () => {
    routeControls?.setThreadId("thread-first");
  });

  await waitFor(() => {
    assert.equal(currentSearchParams.get("threadId"), "thread-first");
    assert.equal(selectedThreadFetches, 2);
    assert.deepEqual(
      queryClient.getQueryData<ChatThread>(
        queryKeys.chatThread(apiUrl, "thread-first"),
      )?.workspaceState,
      latestWorkspaceState,
    );
  });
});

test("route-lagged first submits keep server-refetched workspace state per thread", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const oldStream = createDeferred<Response>();
  const oldCapturedWorkspaceState = {
    activeDocumentId: "old-captured-doc",
    openDocumentIds: ["old-captured-doc"],
    pageByDocumentId: { "old-captured-doc": 4 },
    schemaVersion: 1 as const,
  };
  const newCapturedWorkspaceState = {
    activeDocumentId: "new-captured-doc",
    openDocumentIds: ["new-captured-doc"],
    pageByDocumentId: { "new-captured-doc": 8 },
    schemaVersion: 1 as const,
  };
  const latestOldWorkspaceState = {
    activeDocumentId: "old-latest-doc",
    openDocumentIds: ["old-latest-doc"],
    pageByDocumentId: { "old-latest-doc": 9 },
    schemaVersion: 1 as const,
  };
  let captureWorkspaceStateCalls = 0;
  let createRequestCount = 0;
  let currentSearchParams = new URLSearchParams({
    apiUrl,
    assistantId: "assistant-1",
    projectId: "project-1",
  });
  let runtimeControls: RuntimeControls | null = null;
  let routeControls: RouteControls | null = null;
  let selectedOldThreadFetches = 0;
  const streamSignals: AbortSignal[] = [];
  const threadWithWorkspaceState = (
    threadId: string,
    workspaceState: ChatThread["workspaceState"],
  ): ChatThread => ({
    ...threadFixture(threadId, "project-1"),
    workspaceState,
  });

  installFetchMock(t, (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      createRequestCount += 1;
      return Response.json(
        threadFixture(
          createRequestCount === 1 ? "thread-old" : "thread-new",
          "project-1",
        ),
      );
    }
    if (
      request.method === "PATCH" &&
      url.pathname === "/api/v1/chat/threads/thread-old/workspace-state"
    ) {
      return new Response(
        JSON.stringify({
          error: {
            code: "chat_workspace_state_invalid",
            details: { invalidDocumentIds: ["old-captured-doc"] },
            message: "Workspace patch rejected.",
            request_id: "req-old-workspace-rejected",
          },
        }),
        { headers: { "content-type": "application/json" }, status: 422 },
      );
    }
    if (
      request.method === "PATCH" &&
      url.pathname === "/api/v1/chat/threads/thread-new/workspace-state"
    ) {
      return Response.json(newCapturedWorkspaceState);
    }
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-old/runs/stream"
    ) {
      streamSignals.push(request.signal);
      return oldStream.promise;
    }
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-new/runs/stream"
    ) {
      streamSignals.push(request.signal);
      return finishedUiStream("assistant-new");
    }
    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/chat/threads/thread-old"
    ) {
      selectedOldThreadFetches += 1;
      return Response.json(
        threadWithWorkspaceState("thread-old", latestOldWorkspaceState),
      );
    }
    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/chat/threads/thread-new"
    ) {
      return Response.json(
        threadWithWorkspaceState("thread-new", newCapturedWorkspaceState),
      );
    }
    const defaultResponse = defaultFetchResponse(request);
    if (defaultResponse) {
      return defaultResponse;
    }
    return new Response("Unexpected request", { status: 500 });
  });

  renderRuntime({
    captureWorkspaceState: () => {
      captureWorkspaceStateCalls += 1;
      const workspaceState =
        captureWorkspaceStateCalls === 1
          ? oldCapturedWorkspaceState
          : newCapturedWorkspaceState;
      return {
        activeDocumentId: workspaceState.activeDocumentId,
        openDocumentIds: workspaceState.openDocumentIds,
        pageByDocumentId: workspaceState.pageByDocumentId,
      };
    },
    initialData,
    initialSearchParams: currentSearchParams.toString(),
    onChatThreadNavigation: (nextThreadId, commit) => {
      if (nextThreadId === "thread-old") {
        return new Promise(() => {});
      }
      return commit(nextThreadId);
    },
    onRuntimeControls: (controls) => {
      runtimeControls = controls;
    },
    onRouteControls: (controls) => {
      routeControls = controls;
    },
    onUrlUpdate: (event) => {
      currentSearchParams = new URLSearchParams(event.searchParams);
    },
    queryClient,
  });

  await waitFor(() => assert.ok(runtimeControls));
  await waitFor(() => assert.ok(routeControls));

  await act(async () => {
    runtimeControls?.submit(
      humanMessage("human-old", "old first prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.equal(createRequestCount, 1);
    assert.equal(currentSearchParams.get("threadId"), null);
    assert.equal(streamSignals.length, 1);
    assert.equal(streamSignals[0]?.aborted, false);
    assert.deepEqual(
      queryClient.getQueryData<ChatThread>(
        queryKeys.chatThread(apiUrl, "thread-old"),
      )?.workspaceState,
      oldCapturedWorkspaceState,
    );
  });

  await act(async () => {
    runtimeControls?.startNewChat();
  });

  await act(async () => {
    runtimeControls?.submit(
      humanMessage("human-new", "new first prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.equal(createRequestCount, 2);
    assert.equal(streamSignals[0]?.aborted, false);
    assert.equal(streamSignals.length, 2);
    assert.equal(currentSearchParams.get("threadId"), "thread-new");
    assert.deepEqual(
      queryClient.getQueryData<ChatThread>(
        queryKeys.chatThread(apiUrl, "thread-new"),
      )?.workspaceState,
      newCapturedWorkspaceState,
    );
  });

  await act(async () => {
    routeControls?.setThreadId("thread-old");
  });

  await waitFor(() => {
    assert.equal(currentSearchParams.get("threadId"), "thread-old");
    assert.equal(selectedOldThreadFetches, 1);
    assert.deepEqual(
      queryClient.getQueryData<ChatThread>(
        queryKeys.chatThread(apiUrl, "thread-old"),
      )?.workspaceState,
      latestOldWorkspaceState,
    );
  });

  await act(async () => {
    oldStream.resolve(finishedUiStream("assistant-old-late"));
    await oldStream.promise;
  });
});

test("stop while first-thread creation is pending clears loading and ignores the late thread", async (t) => {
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
    assert.equal(snapshots.at(-1)?.isLoading, true);
    assert.deepEqual(
      snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-first"],
    );
  });

  await act(async () => {
    runtimeControls?.stop();
  });

  await waitFor(() => {
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.equal(snapshots.at(-1)?.error, null);
    assert.deepEqual(snapshots.at(-1)?.messages, []);
  });
  assert.deepEqual(restoredTexts, ["first prompt"]);

  await act(async () => {
    createThread.resolve(
      Response.json(threadFixture("thread-late", "project-1")),
    );
    await createThread.promise;
  });

  assert.deepEqual(streamRequests, []);
  assert.equal(
    queryClient.getQueryData(queryKeys.threadMessages(apiUrl, "thread-late")),
    undefined,
  );
  assert.equal(
    queryClient
      .getQueryData<ChatThread[]>(queryKeys.projectThreads(apiUrl, "project-1"))
      ?.some((thread) => thread.id === "thread-late") ?? false,
    false,
  );
  assert.equal(currentSearchParams.get("threadId"), null);
});

test("start new chat while first-thread creation is pending hides the draft without aborting creation", async (t) => {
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
    assert.equal(snapshots.at(-1)?.isLoading, true);
    assert.deepEqual(
      snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-first"],
    );
  });

  await act(async () => {
    runtimeControls?.startNewChat();
  });

  await waitFor(() => {
    assert.equal(createSignal?.aborted, false);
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
    assertThreadMessageIds(queryClient, "thread-late", [
      "human-first",
      "assistant-late",
    ]);
  });
  assert.equal(currentSearchParams.get("threadId"), null);
});

test("start new chat during visible first-created stream hides it without aborting the stream", async (t) => {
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
    runtimeControls?.startNewChat();
  });

  await waitFor(() => {
    assert.equal(streamSignal?.aborted, false);
    assert.equal(currentSearchParams.get("threadId"), null);
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.equal(snapshots.at(-1)?.error, null);
    assert.deepEqual(snapshots.at(-1)?.messages, []);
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

test("first-created thread remains loading after navigation commit and stop aborts it", async (t) => {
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

test("visible first-created stream blocks follow-up edit and rerun until it finishes", async (t) => {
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
      url.pathname ===
        "/api/v1/chat/threads/thread-first/messages/human-first/edit/stream"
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
    runtimeControls?.rerun("assistant-first", runContext("project-1"));
  });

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

test("visible first-created stream failure surfaces on the selected thread", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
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
      return new Response("stream failed", { status: 500 });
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
