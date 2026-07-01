import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { flushSync } from "react-dom";
import { act, waitFor } from "@testing-library/react";
import { toast } from "sonner";

import type { ChatThread, Message } from "@/lib/chat-types";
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
  renderRuntime,
  runContext,
  threadFixture,
  type ProjectControls,
  type RouteControls,
  type RuntimeControls,
  type RuntimeSnapshot,
} from "./use-chat-actions-test-utils";

test("api url switch aborts active stream and aborted work does not patch visible state", async (t) => {
  const initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-1", "project-1"),
  ]);
  const queryClient = createQueryClient(initialData);
  queryClient.setQueryData(queryKeys.threadMessages(apiUrl, "thread-1"), [
    humanMessage("human-old", "old prompt"),
  ]);
  const consoleErrors: unknown[][] = [];
  const snapshots: RuntimeSnapshot[] = [];
  const toastCount = toast.getToasts().length;
  const urlUpdates: string[] = [];
  const nextApiUrl = "http://api.changed.test";
  let routeControls: RouteControls | null = null;
  let runtimeControls: RuntimeControls | null = null;
  let streamSignal: AbortSignal | null = null;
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
      url.origin === apiUrl &&
      url.pathname === "/api/v1/chat/threads/thread-1/runs/stream"
    ) {
      streamSignal = request.signal;
      return new Promise<Response>((_resolve, reject) => {
        request.signal.addEventListener("abort", () => {
          reject(new DOMException("Aborted", "AbortError"));
        });
      });
    }
    if (
      request.method === "GET" &&
      url.origin === nextApiUrl &&
      url.pathname === "/api/v1/chat/threads/thread-1/messages"
    ) {
      return new Promise<Response>(() => {});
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
      urlUpdates.push(event.searchParams.toString());
    },
    queryClient,
  });

  await waitFor(() => {
    assert.ok(routeControls);
    assert.ok(runtimeControls);
  });

  await act(async () => {
    runtimeControls?.submit(
      humanMessage("human-new", "new prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.ok(streamSignal);
    assert.equal(snapshots.at(-1)?.isLoading, true);
  });

  await act(async () => {
    routeControls?.setApiUrl(nextApiUrl);
  });

  await waitFor(() => {
    assert.equal(
      urlUpdates.some(
        (searchParams) =>
          new URLSearchParams(searchParams).get("apiUrl") === nextApiUrl,
      ),
      true,
    );
    assert.equal(snapshots.at(-1)?.isLoading, false);
  });

  assert.deepEqual(
    queryClient
      .getQueryData<Message[]>(queryKeys.threadMessages(apiUrl, "thread-1"))
      ?.map((message) => message.id),
    ["human-old", "human-new"],
  );
  assert.equal(
    queryClient.getQueryData(queryKeys.threadMessages(nextApiUrl, "thread-1")),
    undefined,
  );
  assert.equal(toast.getToasts().length, toastCount);
  assert.equal(
    consoleErrors.some((args) => args[0] === "Chat request failed"),
    false,
  );
});

test("thread switch clears visible loading and hides stale run failure", async (t) => {
  const initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-1", "project-1"),
    threadFixture("thread-2", "project-1"),
  ]);
  const queryClient = createQueryClient(initialData);
  queryClient.setQueryData(queryKeys.threadMessages(apiUrl, "thread-1"), [
    humanMessage("human-old", "old prompt"),
  ]);
  queryClient.setQueryData(queryKeys.threadMessages(apiUrl, "thread-2"), [
    humanMessage("human-visible", "visible prompt"),
  ]);
  const streamFailure = createDeferred<Response>();
  const consoleErrors: unknown[][] = [];
  const snapshots: RuntimeSnapshot[] = [];
  const toastCount = toast.getToasts().length;
  const urlUpdates: string[] = [];
  let routeControls: RouteControls | null = null;
  let runtimeControls: RuntimeControls | null = null;
  let streamSignal: AbortSignal | null = null;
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
      url.pathname === "/api/v1/chat/threads/thread-1/runs/stream"
    ) {
      streamSignal = request.signal;
      return streamFailure.promise;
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
      urlUpdates.push(event.searchParams.toString());
    },
    queryClient,
  });

  await waitFor(() => {
    assert.ok(routeControls);
    assert.ok(runtimeControls);
  });

  await act(async () => {
    runtimeControls?.submit(
      humanMessage("human-new", "new prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.ok(streamSignal);
    assert.equal(snapshots.at(-1)?.isLoading, true);
  });

  await act(async () => {
    routeControls?.setThreadId("thread-2");
  });

  await waitFor(() => {
    assert.equal(
      urlUpdates.some(
        (searchParams) =>
          new URLSearchParams(searchParams).get("threadId") === "thread-2",
      ),
      true,
    );
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.equal(snapshots.at(-1)?.error, null);
    assert.deepEqual(
      snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-visible"],
    );
  });

  await act(async () => {
    streamFailure.reject(new Error("stale thread failed"));
    await streamFailure.promise.catch(() => {});
  });

  await waitFor(() => {
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.equal(snapshots.at(-1)?.error, null);
  });
  assert.equal(toast.getToasts().length, toastCount);
  assert.equal(
    consoleErrors.some((args) => args[0] === "Chat request failed"),
    false,
  );
});

test("stale anchor success after thread switch does not patch anchor cache", async (t) => {
  const initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-1", "project-1"),
    threadFixture("thread-2", "project-1"),
  ]);
  const queryClient = createQueryClient(initialData);
  queryClient.setQueryData(queryKeys.threadMessages(apiUrl, "thread-2"), [
    humanMessage("human-visible", "visible prompt"),
  ]);
  const anchorResponse = createDeferred<Response>();
  const anchorBodies: unknown[] = [];
  let routeControls: RouteControls | null = null;
  let runtimeControls: RuntimeControls | null = null;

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
    onRouteControls: (controls) => {
      routeControls = controls;
    },
    onRuntimeControls: (controls) => {
      runtimeControls = controls;
    },
    queryClient,
  });

  await waitFor(() => {
    assert.ok(routeControls);
    assert.ok(runtimeControls);
  });

  await act(async () => {
    runtimeControls?.submit(humanMessage("human-anchor", "prompt"), {
      ...runContext("project-1"),
      selection: {
        document_id: "doc-1",
        pages: [{ page_index: 0, rects: [] }],
        sentence_indices: null,
        source_offsets: null,
        text: "selected text",
      },
    });
  });

  await waitFor(() => assert.equal(anchorBodies.length, 1));

  await act(async () => {
    routeControls?.setThreadId("thread-2");
  });

  await act(async () => {
    anchorResponse.resolve(
      Response.json({
        created_at: "2026-01-01T00:00:00.000Z",
        document_id: "doc-1",
        id: "anchor-stale",
        message_id: "human-anchor",
        pages: [],
        selected_text: "selected text",
        sentence_indices: null,
        source_offsets: null,
        thread_id: "thread-1",
        updated_at: "2026-01-01T00:00:00.000Z",
      }),
    );
    await anchorResponse.promise;
  });

  await waitFor(() =>
    assert.equal(
      queryClient.getQueryData(queryKeys.documentChatAnchors(apiUrl, "doc-1")),
      undefined,
    ),
  );
});

test("stale anchor failure after thread switch does not log or toast", async (t) => {
  const initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-1", "project-1"),
    threadFixture("thread-2", "project-1"),
  ]);
  const queryClient = createQueryClient(initialData);
  queryClient.setQueryData(queryKeys.threadMessages(apiUrl, "thread-2"), [
    humanMessage("human-visible", "visible prompt"),
  ]);
  const anchorResponse = createDeferred<Response>();
  let anchorRequests = 0;
  const consoleErrors: unknown[][] = [];
  const toastCount = toast.getToasts().length;
  let routeControls: RouteControls | null = null;
  let runtimeControls: RuntimeControls | null = null;
  const originalConsoleError = console.error;

  t.after(() => {
    console.error = originalConsoleError;
  });
  console.error = (...args: unknown[]) => {
    consoleErrors.push(args);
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
      anchorRequests += 1;
      await request.clone().json();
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
    onRouteControls: (controls) => {
      routeControls = controls;
    },
    onRuntimeControls: (controls) => {
      runtimeControls = controls;
    },
    queryClient,
  });

  await waitFor(() => {
    assert.ok(routeControls);
    assert.ok(runtimeControls);
  });

  await act(async () => {
    runtimeControls?.submit(humanMessage("human-anchor", "prompt"), {
      ...runContext("project-1"),
      selection: {
        document_id: "doc-1",
        pages: [{ page_index: 0, rects: [] }],
        sentence_indices: null,
        source_offsets: null,
        text: "selected text",
      },
    });
  });

  await waitFor(() => assert.equal(anchorRequests, 1));

  await act(async () => {
    routeControls?.setThreadId("thread-2");
  });

  await act(async () => {
    anchorResponse.reject(new Error("stale anchor failed"));
    await anchorResponse.promise.catch(() => {});
  });

  await waitFor(() => {
    assert.equal(toast.getToasts().length, toastCount);
    assert.equal(
      consoleErrors.some((args) => args[0] === "Failed to create chat anchor"),
      false,
    );
  });
});

test("new chat clears old thread loading state", async (t) => {
  const initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-1", "project-1"),
  ]);
  const queryClient = createQueryClient(initialData);
  queryClient.setQueryData(queryKeys.threadMessages(apiUrl, "thread-1"), [
    humanMessage("human-old", "old prompt"),
  ]);
  const streamResponse = createDeferred<Response>();
  const snapshots: RuntimeSnapshot[] = [];
  const urlUpdates: string[] = [];
  let routeControls: RouteControls | null = null;
  let runtimeControls: RuntimeControls | null = null;
  let streamSignal: AbortSignal | null = null;

  installFetchMock(t, (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-1/runs/stream"
    ) {
      streamSignal = request.signal;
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
      threadId: "thread-1",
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
      urlUpdates.push(event.searchParams.toString());
    },
    queryClient,
  });

  await waitFor(() => {
    assert.ok(routeControls);
    assert.ok(runtimeControls);
  });

  await act(async () => {
    runtimeControls?.submit(
      humanMessage("human-new", "new prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.ok(streamSignal);
    assert.equal(snapshots.at(-1)?.isLoading, true);
  });

  await act(async () => {
    routeControls?.setThreadId(null);
  });

  await waitFor(() => {
    assert.equal(
      urlUpdates.some(
        (searchParams) =>
          new URLSearchParams(searchParams).get("threadId") === null,
      ),
      true,
    );
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.equal(snapshots.at(-1)?.error, null);
    assert.deepEqual(snapshots.at(-1)?.messages, []);
  });
});

test("stale run failure does not rollback cache after a newer run starts", async (t) => {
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
  const rerunFailure = createDeferred<Response>();
  let runtimeControls: RuntimeControls | null = null;
  const originalFetch = globalThis.fetch;

  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);

    if (
      request.method === "POST" &&
      url.pathname ===
        "/api/v1/chat/threads/thread-1/messages/assistant-old/rerun/stream"
    ) {
      return rerunFailure.promise;
    }

    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-1/runs/stream"
    ) {
      return new Promise<Response>(() => {});
    }

    return new Response("Unexpected request", { status: 500 });
  };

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
    runtimeControls?.rerun("assistant-old", runContext("project-1"));
  });

  assert.deepEqual(
    queryClient
      .getQueryData<Message[]>(queryKeys.threadMessages(apiUrl, "thread-1"))
      ?.map((message) => message.id),
    ["human-old"],
  );

  await act(async () => {
    runtimeControls?.submit(
      humanMessage("human-new", "new prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() =>
    assert.deepEqual(
      queryClient
        .getQueryData<Message[]>(queryKeys.threadMessages(apiUrl, "thread-1"))
        ?.map((message) => message.id),
      ["human-old", "human-new"],
    ),
  );

  await act(async () => {
    rerunFailure.reject(new Error("late rerun failure"));
    await rerunFailure.promise.catch(() => {});
  });

  await waitFor(() =>
    assert.deepEqual(
      queryClient
        .getQueryData<Message[]>(queryKeys.threadMessages(apiUrl, "thread-1"))
        ?.map((message) => message.id),
      ["human-old", "human-new"],
    ),
  );
});

test("first submit does not expose a thread resolved after project switch", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const createThread = createDeferred<Response>();
  const urlUpdates: string[] = [];
  let projectControls: ProjectControls | null = null;
  let runtimeControls: RuntimeControls | null = null;
  const originalFetch = globalThis.fetch;

  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);

    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      return createThread.promise;
    }

    return new Response("Unexpected request", { status: 500 });
  };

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
    onUrlUpdate: (event) => {
      urlUpdates.push(event.searchParams.toString());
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
      runContext("project-1"),
    );
  });

  await act(async () => {
    flushSync(() => {
      projectControls?.setProjectId("project-2");
    });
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
  assert.equal(
    urlUpdates.some(
      (searchParams) =>
        new URLSearchParams(searchParams).get("threadId") === "thread-stale",
    ),
    false,
  );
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
  const urlUpdates: string[] = [];
  let routeControls: RouteControls | null = null;
  let runtimeControls: RuntimeControls | null = null;
  const originalFetch = globalThis.fetch;

  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);

    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      return createThread.promise;
    }

    return new Response("Unexpected request", { status: 500 });
  };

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
      urlUpdates.push(event.searchParams.toString());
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
    assert.equal(snapshots.at(-1)?.isLoading, false);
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
  assert.equal(
    urlUpdates.some(
      (searchParams) =>
        new URLSearchParams(searchParams).get("threadId") === "thread-stale",
    ),
    false,
  );
});

const staleCreateFailureScopes = [
  {
    name: "project switch",
    switchScope: async ({
      projectControls,
    }: {
      projectControls: ProjectControls | null;
      routeControls: RouteControls | null;
      urlUpdates: string[];
    }) => {
      flushSync(() => {
        projectControls?.setProjectId("project-2");
      });
    },
  },
  {
    name: "API URL switch",
    switchScope: async ({
      routeControls,
      urlUpdates,
    }: {
      projectControls: ProjectControls | null;
      routeControls: RouteControls | null;
      urlUpdates: string[];
    }) => {
      routeControls?.setApiUrl("http://api.changed.test");
      await waitFor(() =>
        assert.equal(
          urlUpdates.some(
            (searchParams) =>
              new URLSearchParams(searchParams).get("apiUrl") ===
              "http://api.changed.test",
          ),
          true,
        ),
      );
    },
  },
] as const;

for (const { name, switchScope } of staleCreateFailureScopes) {
  test(`stale first submit create failure after ${name} does not log or toast`, async (t) => {
    const initialData = initialWorkspaceData("project-1");
    const queryClient = createQueryClient(initialData);
    const createThread = createDeferred<Response>();
    const consoleErrors: unknown[][] = [];
    const snapshots: RuntimeSnapshot[] = [];
    const toastCount = toast.getToasts().length;
    const urlUpdates: string[] = [];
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
        urlUpdates.push(event.searchParams.toString());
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
      await switchScope({ projectControls, routeControls, urlUpdates });
      createThread.reject(new Error("stale create failed"));
      await createThread.promise.catch(() => {});
    });

    await waitFor(() => {
      assert.equal(snapshots.at(-1)?.error, null);
      assert.equal(snapshots.at(-1)?.isLoading, false);
    });
    assert.equal(toast.getToasts().length, toastCount);
    assert.equal(
      consoleErrors.some((args) => args[0] === "Chat request failed"),
      false,
    );
  });
}
