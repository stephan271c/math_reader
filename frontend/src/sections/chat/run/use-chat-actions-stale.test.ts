import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { act, waitFor } from "@testing-library/react";
import { toast } from "sonner";

import type { Message } from "@/lib/chat-types";
import { removeDeletedThreadFromCache } from "@/lib/destructive-query-cache";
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
  renderRuntime,
  runContext,
  threadFixture,
  type RunRetirementControls,
  type RouteControls,
  type RuntimeControls,
  type RuntimeSnapshot,
} from "./use-chat-actions-test-utils";

function requireAbortSignal(signal: AbortSignal | null): AbortSignal {
  assert.ok(signal);
  return signal;
}

test("api url switch hides active stream without aborting durable thread run", async (t) => {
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
  let currentSearchParams = new URLSearchParams({
    apiUrl,
    assistantId: "assistant-1",
    projectId: "project-1",
    threadId: "thread-1",
  });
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
    assert.equal(currentSearchParams.get("apiUrl"), nextApiUrl);
    assert.equal(snapshots.at(-1)?.isLoading, false);
  });
  assert.equal(requireAbortSignal(streamSignal).aborted, false);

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

test("thread switch hides background loading and stores failure on original thread", async (t) => {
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
  let currentSearchParams = new URLSearchParams({
    apiUrl,
    assistantId: "assistant-1",
    projectId: "project-1",
    threadId: "thread-1",
  });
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
    assert.equal(currentSearchParams.get("threadId"), "thread-2");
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
    assert.equal(currentSearchParams.get("threadId"), "thread-2");
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.equal(snapshots.at(-1)?.error, null);
  });
  assert.equal(toast.getToasts().length, toastCount);
  assert.equal(
    consoleErrors.some((args) => args[0] === "Chat request failed"),
    true,
  );

  await act(async () => {
    routeControls?.setThreadId("thread-1");
  });

  await waitFor(() => {
    assert.equal(currentSearchParams.get("threadId"), "thread-1");
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.match(snapshots.at(-1)?.error?.message ?? "", /stale thread failed/);
  });
});

test("thread B run and stop do not abort background thread A stream", async (t) => {
  const initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-1", "project-1"),
    threadFixture("thread-2", "project-1"),
  ]);
  const queryClient = createQueryClient(initialData);
  queryClient.setQueryData(queryKeys.threadMessages(apiUrl, "thread-1"), [
    humanMessage("human-a-old", "old A prompt"),
  ]);
  queryClient.setQueryData(queryKeys.threadMessages(apiUrl, "thread-2"), [
    humanMessage("human-b-old", "old B prompt"),
  ]);
  const threadAStream = createDeferred<Response>();
  const snapshots: RuntimeSnapshot[] = [];
  let currentSearchParams = new URLSearchParams({
    apiUrl,
    assistantId: "assistant-1",
    projectId: "project-1",
    threadId: "thread-1",
  });
  let routeControls: RouteControls | null = null;
  let runtimeControls: RuntimeControls | null = null;
  let threadASignal: AbortSignal | null = null;
  let threadBSignal: AbortSignal | null = null;

  installFetchMock(t, (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-1/runs/stream"
    ) {
      threadASignal = request.signal;
      return threadAStream.promise;
    }
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-2/runs/stream"
    ) {
      threadBSignal = request.signal;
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
    initialSearchParams: currentSearchParams.toString(),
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
      humanMessage("human-a-new", "new A prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.ok(threadASignal);
    assert.equal(snapshots.at(-1)?.isLoading, true);
  });

  await act(async () => {
    routeControls?.setThreadId("thread-2");
  });

  await waitFor(() => {
    assert.equal(currentSearchParams.get("threadId"), "thread-2");
    assert.equal(snapshots.at(-1)?.isLoading, false);
  });
  assert.equal(requireAbortSignal(threadASignal).aborted, false);

  await act(async () => {
    runtimeControls?.submit(
      humanMessage("human-b-new", "new B prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.ok(threadBSignal);
    assert.equal(snapshots.at(-1)?.isLoading, true);
    assert.deepEqual(
      queryClient
        .getQueryData<Message[]>(queryKeys.threadMessages(apiUrl, "thread-2"))
        ?.map((message) => message.id),
      ["human-b-old", "human-b-new"],
    );
  });

  await act(async () => {
    runtimeControls?.stop();
  });

  await waitFor(() => {
    assert.equal(requireAbortSignal(threadBSignal).aborted, true);
    assert.equal(snapshots.at(-1)?.isLoading, false);
  });
  assert.equal(requireAbortSignal(threadASignal).aborted, false);

  await act(async () => {
    threadAStream.resolve(finishedUiStream("assistant-a"));
    await threadAStream.promise;
  });

  await waitFor(() =>
    assert.deepEqual(
      queryClient
        .getQueryData<Message[]>(queryKeys.threadMessages(apiUrl, "thread-1"))
        ?.map((message) => message.id),
      ["human-a-old", "human-a-new", "assistant-a"],
    ),
  );
  assert.deepEqual(
    queryClient
      .getQueryData<Message[]>(queryKeys.threadMessages(apiUrl, "thread-2"))
      ?.map((message) => message.id),
    ["human-b-old", "human-b-new"],
  );

  await act(async () => {
    routeControls?.setThreadId("thread-1");
  });

  await waitFor(() => {
    assert.equal(currentSearchParams.get("threadId"), "thread-1");
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.deepEqual(
      snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-a-old", "human-a-new", "assistant-a"],
    );
  });
});

test("deleted thread retirement prevents late stream chunks from recreating message cache", async (t) => {
  const initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-1", "project-1"),
  ]);
  const queryClient = createQueryClient(initialData);
  queryClient.setQueryData(queryKeys.threadMessages(apiUrl, "thread-1"), [
    humanMessage("human-old", "old prompt"),
  ]);
  const streamResponse = createDeferred<Response>();
  let runRegistry: RunRetirementControls | null = null;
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
    onRuntimeControls: (controls) => {
      runtimeControls = controls;
    },
    onRunRegistry: (controls) => {
      runRegistry = controls;
    },
    queryClient,
  });

  await waitFor(() => {
    assert.ok(runRegistry);
    assert.ok(runtimeControls);
  });

  await act(async () => {
    runtimeControls?.submit(
      humanMessage("human-new", "new prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => assert.ok(streamSignal));

  await act(async () => {
    runRegistry?.retireRunsForThread({
      apiUrl,
      projectId: "project-1",
      threadId: "thread-1",
    });
    removeDeletedThreadFromCache(queryClient, {
      apiUrl,
      projectId: "project-1",
      threadId: "thread-1",
    });
  });

  assert.equal(requireAbortSignal(streamSignal).aborted, true);
  assert.equal(
    queryClient.getQueryData(queryKeys.threadMessages(apiUrl, "thread-1")),
    undefined,
  );

  await act(async () => {
    streamResponse.resolve(finishedUiStream("assistant-late"));
    await streamResponse.promise;
  });

  assert.equal(
    queryClient.getQueryData(queryKeys.threadMessages(apiUrl, "thread-1")),
    undefined,
  );
});

test("background anchor success after thread switch patches original document cache", async (t) => {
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
    assert.deepEqual(
      queryClient.getQueryData(queryKeys.documentChatAnchors(apiUrl, "doc-1")),
      [
        {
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
        },
      ],
    ),
  );
});

test("background anchor failure after thread switch logs and warns for original run", async (t) => {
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
    assert.equal(toast.getToasts().length, toastCount + 1);
    assert.equal(
      consoleErrors.some((args) => args[0] === "Failed to create chat anchor"),
      true,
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
  let currentSearchParams = new URLSearchParams({
    apiUrl,
    assistantId: "assistant-1",
    projectId: "project-1",
    threadId: "thread-1",
  });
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
    assert.equal(currentSearchParams.get("threadId"), null);
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.equal(snapshots.at(-1)?.error, null);
    assert.deepEqual(snapshots.at(-1)?.messages, []);
  });
  assert.equal(requireAbortSignal(streamSignal).aborted, false);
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
