import "@/test/dom-test-setup";

import test, { type TestContext } from "node:test";
import assert from "node:assert/strict";
import { act, waitFor } from "@testing-library/react";

import type { ChatThreadWorkspaceStateUpdateForApi } from "@/lib/chat-api";
import type { ChatThread } from "@/lib/chat-types";
import { projectThreadInfiniteData } from "@/lib/project-thread-pagination";
import { queryKeys } from "@/lib/query-keys";
import {
  apiUrl,
  assertThreadMessageIds,
  createDeferred,
  createQueryClient,
  defaultFetchResponse,
  finishedUiStream,
  humanMessage,
  initialWorkspaceData,
  installFetchMock,
  renderRuntime,
  runContext,
  threadFixture,
  type RuntimeControls,
  type StreamRequestRecord,
} from "./use-chat-actions-test-utils";

type WorkspacePayload = ChatThreadWorkspaceStateUpdateForApi;

type WorkspacePayloadRef = {
  current: WorkspacePayload;
};

type WorkspaceRouteHandlers = {
  createThread?: (request: Request) => Promise<Response> | Response;
  getCreatedThread?: (request: Request) => Promise<Response> | Response;
  patchWorkspace?: (request: Request) => Promise<Response> | Response;
  stream?: (request: Request) => Promise<Response> | Response;
};

type WorkspaceRouteCapture = {
  createRequestCount: number;
  streamRequests: StreamRequestRecord[];
  workspacePatchBodies: unknown[];
  workspacePatchSignal: AbortSignal | null;
};

function cloneWorkspacePayload(payload: WorkspacePayload): WorkspacePayload {
  return {
    activeDocumentId: payload.activeDocumentId,
    openDocumentIds: [...payload.openDocumentIds],
    pageByDocumentId: { ...payload.pageByDocumentId },
  };
}

function initialSearchParams(): URLSearchParams {
  return new URLSearchParams({
    apiUrl,
    assistantId: "assistant-1",
    projectId: "project-1",
  });
}

function captureConsoleErrors(t: TestContext): unknown[][] {
  const originalConsoleError = console.error;
  const consoleErrors: unknown[][] = [];

  t.after(() => {
    console.error = originalConsoleError;
  });
  console.error = (...args: unknown[]) => {
    consoleErrors.push(args);
  };

  return consoleErrors;
}

async function assertWorkspacePatchFailureLoggedOnce(
  consoleErrors: unknown[][],
): Promise<void> {
  await waitFor(() => {
    assert.equal(
      consoleErrors.filter(
        (args) => args[0] === "Failed to persist initial thread workspace",
      ).length,
      1,
    );
  });
}

function rejectedWorkspacePatchResponse(): Response {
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

function streamRequestRecord(request: Request): StreamRequestRecord {
  return {
    path: new URL(request.url).pathname,
    signal: request.signal,
  };
}

function installFirstSubmitWorkspaceRoutes(
  t: TestContext,
  handlers: WorkspaceRouteHandlers,
): WorkspaceRouteCapture {
  const capture: WorkspaceRouteCapture = {
    createRequestCount: 0,
    streamRequests: [],
    workspacePatchBodies: [],
    workspacePatchSignal: null,
  };

  installFetchMock(t, async (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      capture.createRequestCount += 1;
      return (
        handlers.createThread?.(request) ??
        Response.json(threadFixture("thread-first", "project-1"))
      );
    }
    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/chat/threads/thread-first" &&
      handlers.getCreatedThread
    ) {
      return handlers.getCreatedThread(request);
    }
    if (
      request.method === "PATCH" &&
      url.pathname === "/api/v1/chat/threads/thread-first/workspace-state"
    ) {
      capture.workspacePatchSignal = request.signal;
      capture.workspacePatchBodies.push(await request.clone().json());
      return (
        handlers.patchWorkspace?.(request) ??
        Response.json({
          activeDocumentId: "backend-doc",
          openDocumentIds: ["backend-doc"],
          pageByDocumentId: { "backend-doc": 2 },
          schemaVersion: 1,
        })
      );
    }
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-first/runs/stream"
    ) {
      capture.streamRequests.push(streamRequestRecord(request));
      return handlers.stream?.(request) ?? finishedUiStream("assistant-first");
    }
    const defaultResponse = defaultFetchResponse(request);
    if (defaultResponse) {
      return defaultResponse;
    }
    return new Response("Unexpected request", { status: 500 });
  });

  return capture;
}

function renderFirstSubmitWorkspaceScenario({
  capturedWorkspaceState,
  queryClient,
}: {
  capturedWorkspaceState: WorkspacePayloadRef;
  queryClient: ReturnType<typeof createQueryClient>;
}) {
  let currentSearchParams = initialSearchParams();
  let runtimeControls: RuntimeControls | null = null;

  renderRuntime({
    captureWorkspaceState: () =>
      cloneWorkspacePayload(capturedWorkspaceState.current),
    initialData: initialWorkspaceData("project-1"),
    initialSearchParams: currentSearchParams.toString(),
    onRuntimeControls: (controls) => {
      runtimeControls = controls;
    },
    onUrlUpdate: (event) => {
      currentSearchParams = new URLSearchParams(event.searchParams);
    },
    queryClient,
  });

  return {
    get currentSearchParams() {
      return currentSearchParams;
    },
    get runtimeControls() {
      return runtimeControls;
    },
  };
}

async function waitForRuntimeControls(scenario: {
  runtimeControls: RuntimeControls | null;
}): Promise<RuntimeControls> {
  await waitFor(() => assert.ok(scenario.runtimeControls));
  const controls = scenario.runtimeControls;
  assert.ok(controls);
  return controls;
}

async function submitFirstPrompt(controls: RuntimeControls): Promise<void> {
  await act(async () => {
    controls.submit(
      humanMessage("human-first", "first prompt"),
      runContext("project-1"),
    );
  });
}

test("first submit starts stream and navigation before captured workspace persistence resolves", async (t) => {
  const queryClient = createQueryClient(initialWorkspaceData("project-1"));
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
  const capturedWorkspaceState: WorkspacePayloadRef = {
    current: {
      activeDocumentId: "backend-doc",
      openDocumentIds: ["backend-doc"],
      pageByDocumentId: { "backend-doc": 2 },
    },
  };

  queryClient.setQueryData(listKey, cachedList);
  queryClient.setQueryData(infiniteKey, cachedInfinite);

  const routes = installFirstSubmitWorkspaceRoutes(t, {
    createThread: () => createThread.promise,
    patchWorkspace: () => workspacePatch.promise,
  });
  const scenario = renderFirstSubmitWorkspaceScenario({
    capturedWorkspaceState,
    queryClient,
  });
  const controls = await waitForRuntimeControls(scenario);

  await submitFirstPrompt(controls);

  await waitFor(() => {
    assert.equal(routes.createRequestCount, 1);
  });
  capturedWorkspaceState.current = {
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
    assert.deepEqual(routes.workspacePatchBodies, [
      {
        activeDocumentId: "backend-doc",
        openDocumentIds: ["backend-doc"],
        pageByDocumentId: { "backend-doc": 2 },
      },
    ]);
    assert.deepEqual(
      routes.streamRequests.map((request) => request.path),
      ["/api/v1/chat/threads/thread-first/runs/stream"],
    );
    assert.equal(scenario.currentSearchParams.get("threadId"), "thread-first");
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
    assert.equal(scenario.currentSearchParams.get("threadId"), "thread-first");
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
    const queryClient = createQueryClient(initialWorkspaceData("project-1"));
    const workspacePatch = createDeferred<Response>();
    const capturedWorkspaceState: WorkspacePayloadRef = {
      current: {
        activeDocumentId: "backend-doc",
        openDocumentIds: ["backend-doc"],
        pageByDocumentId: { "backend-doc": 2 },
      },
    };
    const seededWorkspaceState = {
      ...capturedWorkspaceState.current,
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

    queryClient.setQueryData(
      queryKeys.chatThread(apiUrl, "thread-other"),
      unrelatedThread,
    );

    const routes = installFirstSubmitWorkspaceRoutes(t, {
      getCreatedThread: () =>
        Response.json({
          ...threadFixture("thread-first", "project-1"),
          workspaceState: seededWorkspaceState,
        }),
      patchWorkspace: () => workspacePatch.promise,
      stream: (request) => {
        if (!stopBeforeWorkspacePatch) {
          return finishedUiStream("assistant-first");
        }
        return new Promise<Response>((_resolve, reject) => {
          request.signal.addEventListener("abort", () => {
            reject(new DOMException("Aborted", "AbortError"));
          });
        });
      },
    });
    const scenario = renderFirstSubmitWorkspaceScenario({
      capturedWorkspaceState,
      queryClient,
    });
    const controls = await waitForRuntimeControls(scenario);

    await submitFirstPrompt(controls);

    await waitFor(() => {
      assert.equal(routes.streamRequests.length, 1);
      assert.deepEqual(routes.workspacePatchBodies, [
        capturedWorkspaceState.current,
      ]);
    });

    if (stopBeforeWorkspacePatch) {
      await act(async () => {
        scenario.runtimeControls?.stop();
      });
      await waitFor(() => {
        assert.equal(routes.streamRequests[0]?.signal.aborted, true);
        assert.equal(routes.workspacePatchSignal?.aborted, false);
      });
    } else {
      await waitFor(() => {
        assert.equal(routes.streamRequests[0]?.signal.aborted, false);
        assert.equal(routes.workspacePatchSignal?.aborted, false);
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
    assert.deepEqual(routes.workspacePatchBodies, [
      capturedWorkspaceState.current,
    ]);
  });
}

test("first submit lets selected-thread refetch replace failed workspace patch seed", async (t) => {
  const consoleErrors = captureConsoleErrors(t);
  const queryClient = createQueryClient(initialWorkspaceData("project-1"));
  const capturedWorkspaceState: WorkspacePayloadRef = {
    current: {
      activeDocumentId: "backend-doc",
      openDocumentIds: ["backend-doc"],
      pageByDocumentId: { "backend-doc": 2 },
    },
  };
  const routes = installFirstSubmitWorkspaceRoutes(t, {
    patchWorkspace: () => rejectedWorkspacePatchResponse(),
  });
  const scenario = renderFirstSubmitWorkspaceScenario({
    capturedWorkspaceState,
    queryClient,
  });
  const controls = await waitForRuntimeControls(scenario);

  await submitFirstPrompt(controls);

  await waitFor(() => {
    assert.deepEqual(routes.workspacePatchBodies, [
      capturedWorkspaceState.current,
    ]);
    const workspaceState = queryClient.getQueryData<ChatThread>(
      queryKeys.chatThread(apiUrl, "thread-first"),
    )?.workspaceState;
    assert.deepEqual(
      workspaceState,
      threadFixture("thread-first", "project-1").workspaceState,
    );
  });
  await assertWorkspacePatchFailureLoggedOnce(consoleErrors);
});

test("stop after failed first-submit workspace patch aborts the visible first stream", async (t) => {
  const consoleErrors = captureConsoleErrors(t);
  const queryClient = createQueryClient(initialWorkspaceData("project-1"));
  const capturedWorkspaceState: WorkspacePayloadRef = {
    current: {
      activeDocumentId: "backend-doc",
      openDocumentIds: ["backend-doc"],
      pageByDocumentId: { "backend-doc": 2 },
    },
  };
  const routes = installFirstSubmitWorkspaceRoutes(t, {
    patchWorkspace: () => rejectedWorkspacePatchResponse(),
    stream: (request) =>
      new Promise<Response>((_resolve, reject) => {
        request.signal.addEventListener("abort", () => {
          reject(new DOMException("Aborted", "AbortError"));
        });
      }),
  });
  const scenario = renderFirstSubmitWorkspaceScenario({
    capturedWorkspaceState,
    queryClient,
  });
  const controls = await waitForRuntimeControls(scenario);

  await submitFirstPrompt(controls);

  await waitFor(() => {
    assert.deepEqual(routes.workspacePatchBodies, [
      capturedWorkspaceState.current,
    ]);
    assert.equal(routes.streamRequests[0]?.signal.aborted, false);
    const workspaceState = queryClient.getQueryData<ChatThread>(
      queryKeys.chatThread(apiUrl, "thread-first"),
    )?.workspaceState;
    assert.deepEqual(
      workspaceState,
      threadFixture("thread-first", "project-1").workspaceState,
    );
  });
  await assertWorkspacePatchFailureLoggedOnce(consoleErrors);

  await act(async () => {
    scenario.runtimeControls?.stop();
  });

  await waitFor(() => {
    assert.equal(routes.streamRequests[0]?.signal.aborted, true);
    assert.equal(scenario.currentSearchParams.get("threadId"), "thread-first");
  });
});
