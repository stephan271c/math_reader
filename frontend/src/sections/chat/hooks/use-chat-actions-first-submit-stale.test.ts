import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { flushSync } from "react-dom";
import { act, waitFor } from "@testing-library/react";
import { toast } from "sonner";

import type { ChatRunContext } from "@/lib/chat-scope";
import type { ChatThread, Message } from "@/lib/chat-types";
import { queryKeys } from "@/lib/query-keys";
import {
  apiUrl,
  createDeferred,
  createQueryClient,
  defaultFetchResponse,
  emptyUiStream,
  finishedUiStream,
  humanMessage,
  initialWorkspaceData,
  installFetchMock,
  renderRuntime,
  runContext,
  threadFixture,
  type ProjectControls,
  type RouteControls,
  type RuntimeControls,
  type RuntimeSnapshot,
} from "./use-chat-actions-test-utils";

test("first submit does not expose a thread resolved after project switch", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const createThread = createDeferred<Response>();
  const snapshots: RuntimeSnapshot[] = [];
  const anchoredContext: ChatRunContext = {
    ...runContext("project-1"),
    selection: {
      document_id: "doc-1",
      pages: [{ page_index: 0, rects: [] }],
      sentence_indices: [2],
      source_offsets: { start: 5, end: 18 },
      text: "selected first prompt",
    },
  };
  let anchorRequests = 0;
  const streamRequests: string[] = [];
  let currentSearchParams = new URLSearchParams({
    apiUrl,
    assistantId: "assistant-1",
    projectId: "project-1",
  });
  let projectControls: ProjectControls | null = null;
  let runtimeControls: RuntimeControls | null = null;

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
    }).toString(),
    onProjectControls: (controls) => {
      projectControls = controls;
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
    assert.ok(projectControls);
    assert.ok(runtimeControls);
  });

  await act(async () => {
    runtimeControls?.submit(
      humanMessage("human-first", "first prompt"),
      anchoredContext,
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
    flushSync(() => {
      projectControls?.setProjectId("project-2");
    });
  });

  await waitFor(() => {
    assert.equal(currentSearchParams.get("projectId"), "project-2");
    assert.equal(currentSearchParams.get("threadId"), null);
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.equal(snapshots.at(-1)?.error, null);
    assert.deepEqual(snapshots.at(-1)?.messages, []);
  });

  const staleThread = threadFixture("thread-stale", "project-1");
  await act(async () => {
    createThread.resolve(Response.json(staleThread));
    await createThread.promise;
  });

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
  assert.deepEqual(streamRequests, []);
  assert.equal(anchorRequests, 0);
  assert.equal(
    queryClient.getQueryData(queryKeys.documentChatAnchors(apiUrl, "doc-1")),
    undefined,
  );
  assert.equal(currentSearchParams.get("projectId"), "project-2");
  assert.equal(currentSearchParams.get("threadId"), null);
  assert.equal(snapshots.at(-1)?.isLoading, false);
  assert.equal(snapshots.at(-1)?.error, null);
  assert.deepEqual(snapshots.at(-1)?.messages, []);
});

test("first submit does not expose a thread resolved after thread switch", async (t) => {
  const initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-2", "project-1"),
  ]);
  const queryClient = createQueryClient(initialData);
  queryClient.setQueryData(queryKeys.threadMessages(apiUrl, "thread-2"), [
    humanMessage("human-visible", "visible prompt"),
  ]);
  const createThread = createDeferred<Response>();
  const snapshots: RuntimeSnapshot[] = [];
  const anchoredContext: ChatRunContext = {
    ...runContext("project-1"),
    selection: {
      document_id: "doc-1",
      pages: [{ page_index: 0, rects: [] }],
      sentence_indices: [2],
      source_offsets: { start: 5, end: 18 },
      text: "selected first prompt",
    },
  };
  let anchorRequests = 0;
  const streamRequests: string[] = [];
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

    if (request.method === "POST" && url.pathname.includes("/runs/stream")) {
      streamRequests.push(url.pathname);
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
      anchoredContext,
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

  const staleThread = threadFixture("thread-stale", "project-1");
  await act(async () => {
    createThread.resolve(Response.json(staleThread));
    await createThread.promise;
  });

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
  assert.deepEqual(streamRequests, []);
  assert.equal(anchorRequests, 0);
  assert.equal(
    queryClient.getQueryData(queryKeys.documentChatAnchors(apiUrl, "doc-1")),
    undefined,
  );
  assert.equal(currentSearchParams.get("threadId"), "thread-2");
  assert.equal(snapshots.at(-1)?.isLoading, false);
  assert.equal(snapshots.at(-1)?.error, null);
  assert.deepEqual(
    snapshots.at(-1)?.messages.map((message) => message.id),
    ["human-visible"],
  );
});

test("first submit does not expose a thread resolved after API URL switch", async (t) => {
  const changedApiUrl = "http://api.changed.test";
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const createThread = createDeferred<Response>();
  const consoleErrors: unknown[][] = [];
  const snapshots: RuntimeSnapshot[] = [];
  const toastCount = toast.getToasts().length;
  const anchoredContext: ChatRunContext = {
    ...runContext("project-1"),
    selection: {
      document_id: "doc-1",
      pages: [{ page_index: 0, rects: [] }],
      sentence_indices: [2],
      source_offsets: { start: 5, end: 18 },
      text: "selected first prompt",
    },
  };
  let anchorRequests = 0;
  const streamRequests: string[] = [];
  let currentSearchParams = new URLSearchParams({
    apiUrl,
    assistantId: "assistant-1",
    projectId: "project-1",
  });
  let routeControls: RouteControls | null = null;
  let runtimeControls: RuntimeControls | null = null;
  const originalConsoleError = console.error;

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
      return createThread.promise;
    }

    if (request.method === "POST" && url.pathname.includes("/runs/stream")) {
      streamRequests.push(url.pathname);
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
      anchoredContext,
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
    routeControls?.setApiUrl(changedApiUrl);
  });

  await waitFor(() => {
    assert.equal(currentSearchParams.get("apiUrl"), changedApiUrl);
    assert.equal(currentSearchParams.get("projectId"), "project-1");
    assert.equal(currentSearchParams.get("threadId"), null);
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.equal(snapshots.at(-1)?.error, null);
    assert.deepEqual(snapshots.at(-1)?.messages, []);
  });

  const staleThread = threadFixture("thread-stale", "project-1");
  await act(async () => {
    createThread.resolve(Response.json(staleThread));
    await createThread.promise;
  });

  assert.equal(
    queryClient.getQueryData(queryKeys.threadMessages(apiUrl, "thread-stale")),
    undefined,
  );
  assert.equal(
    queryClient.getQueryData(
      queryKeys.threadMessages(changedApiUrl, "thread-stale"),
    ),
    undefined,
  );
  for (const cacheApiUrl of [apiUrl, changedApiUrl]) {
    const projectThreads = queryClient.getQueryData<ChatThread[]>(
      queryKeys.projectThreads(cacheApiUrl, "project-1"),
    );
    assert.equal(
      projectThreads?.some((thread) => thread.id === "thread-stale") ?? false,
      false,
    );
  }
  assert.deepEqual(streamRequests, []);
  assert.equal(anchorRequests, 0);
  assert.equal(
    queryClient.getQueryData(queryKeys.documentChatAnchors(apiUrl, "doc-1")),
    undefined,
  );
  assert.equal(
    queryClient.getQueryData(
      queryKeys.documentChatAnchors(changedApiUrl, "doc-1"),
    ),
    undefined,
  );
  assert.equal(currentSearchParams.get("apiUrl"), changedApiUrl);
  assert.equal(currentSearchParams.get("projectId"), "project-1");
  assert.equal(currentSearchParams.get("threadId"), null);
  assert.equal(snapshots.at(-1)?.isLoading, false);
  assert.equal(snapshots.at(-1)?.error, null);
  assert.deepEqual(snapshots.at(-1)?.messages, []);
  assert.equal(toast.getToasts().length, toastCount);
  assert.equal(
    consoleErrors.some((args) => args[0] === "Chat request failed"),
    false,
  );
});

test("stale first stream completion does not clear newer first-submit restored text", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const oldStream = createDeferred<Response>();
  const secondCreateThread = createDeferred<Response>();
  const restoredTexts: string[] = [];
  const snapshots: RuntimeSnapshot[] = [];
  const streamRequests: Array<{ path: string; signal: AbortSignal }> = [];
  let createRequestCount = 0;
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
      createRequestCount += 1;
      return createRequestCount === 1
        ? Response.json(threadFixture("thread-old", "project-1"))
        : secondCreateThread.promise;
    }

    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-old/runs/stream"
    ) {
      streamRequests.push({ path: url.pathname, signal: request.signal });
      return oldStream.promise;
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
      humanMessage("human-old", "old first prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.equal(currentSearchParams.get("threadId"), "thread-old");
    assert.equal(streamRequests.length, 1);
    assert.equal(snapshots.at(-1)?.isLoading, true);
  });

  await act(async () => {
    routeControls?.setThreadId(null);
  });

  await waitFor(() => {
    assert.equal(currentSearchParams.get("threadId"), null);
    assert.equal(streamRequests[0]?.signal.aborted, true);
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.equal(snapshots.at(-1)?.error, null);
    assert.deepEqual(snapshots.at(-1)?.messages, []);
  });

  await act(async () => {
    runtimeControls?.submit(
      humanMessage("human-new", "new first prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.equal(snapshots.at(-1)?.isLoading, true);
    assert.deepEqual(
      snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-new"],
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
  assert.deepEqual(restoredTexts, ["new first prompt"]);

  await act(async () => {
    oldStream.resolve(finishedUiStream("assistant-old-late"));
    secondCreateThread.resolve(
      Response.json(threadFixture("thread-new-late", "project-1")),
    );
    await Promise.all([oldStream.promise, secondCreateThread.promise]);
  });

  await waitFor(() => {
    assert.deepEqual(restoredTexts, ["new first prompt"]);
    assert.equal(currentSearchParams.get("threadId"), null);
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.equal(snapshots.at(-1)?.error, null);
    assert.deepEqual(
      queryClient
        .getQueryData<Message[]>(queryKeys.threadMessages(apiUrl, "thread-old"))
        ?.map((message) => message.id),
      ["human-old"],
    );
    assert.equal(
      queryClient.getQueryData(
        queryKeys.threadMessages(apiUrl, "thread-new-late"),
      ),
      undefined,
    );
  });
});

const staleCreateFailureScopes = [
  {
    expectedFinalSearchParams: {
      apiUrl,
      projectId: "project-2",
      threadId: null,
    },
    name: "project switch",
    switchScope: async ({
      projectControls,
    }: {
      getCurrentSearchParams: () => URLSearchParams;
      projectControls: ProjectControls | null;
      routeControls: RouteControls | null;
    }) => {
      flushSync(() => {
        projectControls?.setProjectId("project-2");
      });
    },
  },
  {
    expectedFinalSearchParams: {
      apiUrl: "http://api.changed.test",
      projectId: "project-1",
      threadId: null,
    },
    name: "API URL switch",
    switchScope: async ({
      getCurrentSearchParams,
      routeControls,
    }: {
      getCurrentSearchParams: () => URLSearchParams;
      projectControls: ProjectControls | null;
      routeControls: RouteControls | null;
    }) => {
      routeControls?.setApiUrl("http://api.changed.test");
      await waitFor(() =>
        assert.equal(
          getCurrentSearchParams().get("apiUrl"),
          "http://api.changed.test",
        ),
      );
    },
  },
] as const;

for (const {
  expectedFinalSearchParams,
  name,
  switchScope,
} of staleCreateFailureScopes) {
  test(`stale first submit create failure after ${name} does not log or toast`, async (t) => {
    const initialData = initialWorkspaceData("project-1");
    const queryClient = createQueryClient(initialData);
    const createThread = createDeferred<Response>();
    const consoleErrors: unknown[][] = [];
    const snapshots: RuntimeSnapshot[] = [];
    const toastCount = toast.getToasts().length;
    const streamRequests: string[] = [];
    let currentSearchParams = new URLSearchParams({
      apiUrl,
      assistantId: "assistant-1",
      projectId: "project-1",
    });
    let projectControls: ProjectControls | null = null;
    let routeControls: RouteControls | null = null;
    let runtimeControls: RuntimeControls | null = null;
    const originalConsoleError = console.error;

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
        return createThread.promise;
      }
      if (request.method === "POST" && url.pathname.includes("/runs/stream")) {
        streamRequests.push(url.pathname);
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
      onProjectControls: (controls) => {
        projectControls = controls;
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
      assert.ok(projectControls);
      assert.ok(routeControls);
      assert.ok(runtimeControls);
    });

    await act(async () => {
      runtimeControls?.submit(
        humanMessage("human-first", "first prompt"),
        runContext("project-1"),
      );
    });

    await act(async () => {
      await switchScope({
        getCurrentSearchParams: () => currentSearchParams,
        projectControls,
        routeControls,
      });
      createThread.reject(new Error("stale create failed"));
      await createThread.promise.catch(() => {});
    });

    await waitFor(() => {
      assert.equal(snapshots.at(-1)?.error, null);
      assert.equal(snapshots.at(-1)?.isLoading, false);
      assert.deepEqual(snapshots.at(-1)?.messages, []);
    });
    assert.deepEqual(streamRequests, []);
    assert.equal(
      currentSearchParams.get("apiUrl"),
      expectedFinalSearchParams.apiUrl,
    );
    assert.equal(
      currentSearchParams.get("projectId"),
      expectedFinalSearchParams.projectId,
    );
    assert.equal(
      currentSearchParams.get("threadId"),
      expectedFinalSearchParams.threadId,
    );
    assert.equal(toast.getToasts().length, toastCount);
    assert.equal(
      consoleErrors.some((args) => args[0] === "Chat request failed"),
      false,
    );
  });
}
