import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { createElement, useCallback, useEffect, useState } from "react";
import { flushSync } from "react-dom";
import { act, render, waitFor } from "@testing-library/react";

import type { ChatThread, Message } from "@/lib/chat-types";
import { queryKeys } from "@/lib/query-keys";
import { useChatActions } from "@/sections/chat/hooks/use-chat-actions";
import {
  apiUrl,
  ChatRuntimeTestHarness,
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
  type RuntimeSnapshot,
} from "./use-chat-actions-test-utils";

function ControlledRouteChatActionsProbe({
  optimisticRouteUpdate = true,
  onRouteControls,
  onRuntimeControls,
  onRuntimeSnapshot,
  onThreadIdRequest,
  routeHandoff,
}: {
  optimisticRouteUpdate?: boolean;
  onRouteControls?: (controls: {
    setThreadId: (threadId: string | null) => void;
  }) => void;
  onRuntimeControls: (controls: RuntimeControls) => void;
  onRuntimeSnapshot: (snapshot: RuntimeSnapshot) => void;
  onThreadIdRequest: (threadId: string | null) => void;
  routeHandoff: Promise<void>;
}) {
  const [threadId, setThreadIdState] = useState<string | null>(null);
  const setThreadId = useCallback(
    async (nextThreadId: string | null) => {
      if (optimisticRouteUpdate) {
        flushSync(() => {
          setThreadIdState(nextThreadId);
        });
      }
      onThreadIdRequest(nextThreadId);
      await routeHandoff;
    },
    [onThreadIdRequest, optimisticRouteUpdate, routeHandoff],
  );
  const chatActions = useChatActions({
    apiUrl,
    projectId: "project-1",
    setThreadId,
    threadId,
  });

  useEffect(() => {
    onRouteControls?.({
      setThreadId: (nextThreadId) => {
        flushSync(() => {
          setThreadIdState(nextThreadId);
        });
      },
    });
  }, [onRouteControls]);

  useEffect(() => {
    onRuntimeControls({
      edit: chatActions.edit,
      rerun: chatActions.rerun,
      stop: chatActions.stop,
      submit: chatActions.submit,
    });
  }, [
    chatActions.edit,
    chatActions.rerun,
    chatActions.stop,
    chatActions.submit,
    onRuntimeControls,
  ]);

  useEffect(() => {
    onRuntimeSnapshot({
      error: chatActions.error,
      isLoading: chatActions.isLoading,
      messages: chatActions.messages,
    });
  }, [
    chatActions.error,
    chatActions.isLoading,
    chatActions.messages,
    onRuntimeSnapshot,
  ]);

  return null;
}

test("stop aborts first-thread creation and clears loading without creating a thread", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const snapshots: RuntimeSnapshot[] = [];
  const urlUpdates: string[] = [];
  let createThreadSignal: AbortSignal | null = null;
  let runtimeControls: RuntimeControls | null = null;

  installFetchMock(t, (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      createThreadSignal = request.signal;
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
      humanMessage("human-first", "first prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.equal(createThreadSignal?.aborted, false);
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
    assert.equal(createThreadSignal?.aborted, true);
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.deepEqual(
      snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-first"],
    );
  });
  assert.deepEqual(
    queryClient.getQueryData<ChatThread[]>(
      queryKeys.projectThreads(apiUrl, "project-1"),
    ),
    [],
  );
  assert.equal(
    urlUpdates.some((searchParams) =>
      new URLSearchParams(searchParams).has("threadId"),
    ),
    false,
  );
});

test("stop during first-thread route handoff prevents the concrete stream from starting", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const routeHandoff = createDeferred<void>();
  const routeRequest = createDeferred<void>();
  const snapshots: RuntimeSnapshot[] = [];
  let routeControls: { setThreadId: (threadId: string | null) => void } | null =
    null;
  let createThreadSignal: AbortSignal | null = null;
  let requestedThreadId: string | null = null;
  let runtimeControls: RuntimeControls | null = null;
  let streamRequestCount = 0;

  installFetchMock(t, (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      createThreadSignal = request.signal;
      return Response.json(threadFixture("thread-first", "project-1"));
    }
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-first/runs/stream"
    ) {
      streamRequestCount += 1;
      return finishedUiStream("assistant-first");
    }
    const defaultResponse = defaultFetchResponse(request);
    if (defaultResponse) {
      return defaultResponse;
    }
    return new Response("Unexpected request", { status: 500 });
  });

  render(
    createElement(
      ChatRuntimeTestHarness,
      {
        initialSearchParams: new URLSearchParams({
          apiUrl,
          assistantId: "assistant-1",
          projectId: "project-1",
        }).toString(),
        queryClient,
      },
      createElement(ControlledRouteChatActionsProbe, {
        onRouteControls: (controls) => {
          routeControls = controls;
        },
        onRuntimeControls: (controls) => {
          runtimeControls = controls;
        },
        onRuntimeSnapshot: (snapshot) => {
          snapshots.push(snapshot);
        },
        onThreadIdRequest: (threadId) => {
          requestedThreadId = threadId;
          routeRequest.resolve();
        },
        routeHandoff: routeHandoff.promise,
      }),
    ),
  );

  await waitFor(() => assert.ok(runtimeControls));

  await act(async () => {
    runtimeControls?.submit(
      humanMessage("human-first", "first prompt"),
      runContext("project-1"),
    );
  });

  await act(async () => {
    await routeRequest.promise;
  });

  assert.equal(requestedThreadId, "thread-first");
  assert.equal(createThreadSignal?.aborted, false);
  assert.equal(streamRequestCount, 0);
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
    assert.equal(createThreadSignal?.aborted, true);
    assert.equal(snapshots.at(-1)?.isLoading, false);
  });

  await act(async () => {
    routeHandoff.resolve();
    await routeHandoff.promise;
  });

  await waitFor(() => {
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.equal(streamRequestCount, 0);
  });
  assert.deepEqual(
    queryClient
      .getQueryData<Message[]>(queryKeys.threadMessages(apiUrl, "thread-first"))
      ?.map((message) => message.id),
    ["human-first"],
  );

  await act(async () => {
    routeControls?.setThreadId(null);
  });

  await waitFor(() => {
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.deepEqual(snapshots.at(-1)?.messages, []);
  });
});

test("route change back to no-thread during pending first-thread handoff clears bootstrap without starting stream", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const routeHandoff = createDeferred<void>();
  const routeRequest = createDeferred<void>();
  const snapshots: RuntimeSnapshot[] = [];
  let routeControls: { setThreadId: (threadId: string | null) => void } | null =
    null;
  let createThreadSignal: AbortSignal | null = null;
  let requestedThreadId: string | null = null;
  let runtimeControls: RuntimeControls | null = null;
  let streamRequestCount = 0;

  installFetchMock(t, (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      createThreadSignal = request.signal;
      return Response.json(threadFixture("thread-first", "project-1"));
    }
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-first/runs/stream"
    ) {
      streamRequestCount += 1;
      return finishedUiStream("assistant-first");
    }
    const defaultResponse = defaultFetchResponse(request);
    if (defaultResponse) {
      return defaultResponse;
    }
    return new Response("Unexpected request", { status: 500 });
  });

  render(
    createElement(
      ChatRuntimeTestHarness,
      {
        initialSearchParams: new URLSearchParams({
          apiUrl,
          assistantId: "assistant-1",
          projectId: "project-1",
        }).toString(),
        queryClient,
      },
      createElement(ControlledRouteChatActionsProbe, {
        onRouteControls: (controls) => {
          routeControls = controls;
        },
        onRuntimeControls: (controls) => {
          runtimeControls = controls;
        },
        onRuntimeSnapshot: (snapshot) => {
          snapshots.push(snapshot);
        },
        onThreadIdRequest: (threadId) => {
          requestedThreadId = threadId;
          routeRequest.resolve();
        },
        routeHandoff: routeHandoff.promise,
      }),
    ),
  );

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

  await act(async () => {
    await routeRequest.promise;
  });

  assert.equal(requestedThreadId, "thread-first");
  assert.equal(createThreadSignal?.aborted, false);
  assert.equal(streamRequestCount, 0);
  await waitFor(() => {
    assert.equal(snapshots.at(-1)?.isLoading, true);
    assert.deepEqual(
      snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-first"],
    );
  });

  await act(async () => {
    routeControls?.setThreadId(null);
  });

  await waitFor(() => {
    assert.equal(createThreadSignal?.aborted, true);
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.deepEqual(snapshots.at(-1)?.messages, []);
    assert.equal(streamRequestCount, 0);
  });

  await act(async () => {
    routeHandoff.resolve();
    await routeHandoff.promise;
  });

  await waitFor(() => {
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.deepEqual(snapshots.at(-1)?.messages, []);
    assert.equal(streamRequestCount, 0);
  });
  assert.deepEqual(
    queryClient
      .getQueryData<Message[]>(queryKeys.threadMessages(apiUrl, "thread-first"))
      ?.map((message) => message.id),
    ["human-first"],
  );
});

test("no-thread stop during delayed first-thread route handoff prevents stream start and clears bootstrap loading", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const routeHandoff = createDeferred<void>();
  const routeRequest = createDeferred<void>();
  const snapshots: RuntimeSnapshot[] = [];
  let createThreadSignal: AbortSignal | null = null;
  let requestedThreadId: string | null = null;
  let runtimeControls: RuntimeControls | null = null;
  let streamRequestCount = 0;

  installFetchMock(t, (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      createThreadSignal = request.signal;
      return Response.json(threadFixture("thread-first", "project-1"));
    }
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-first/runs/stream"
    ) {
      streamRequestCount += 1;
      return finishedUiStream("assistant-first");
    }
    const defaultResponse = defaultFetchResponse(request);
    if (defaultResponse) {
      return defaultResponse;
    }
    return new Response("Unexpected request", { status: 500 });
  });

  render(
    createElement(
      ChatRuntimeTestHarness,
      {
        initialSearchParams: new URLSearchParams({
          apiUrl,
          assistantId: "assistant-1",
          projectId: "project-1",
        }).toString(),
        queryClient,
      },
      createElement(ControlledRouteChatActionsProbe, {
        optimisticRouteUpdate: false,
        onRuntimeControls: (controls) => {
          runtimeControls = controls;
        },
        onRuntimeSnapshot: (snapshot) => {
          snapshots.push(snapshot);
        },
        onThreadIdRequest: (threadId) => {
          requestedThreadId = threadId;
          routeRequest.resolve();
        },
        routeHandoff: routeHandoff.promise,
      }),
    ),
  );

  await waitFor(() => assert.ok(runtimeControls));

  await act(async () => {
    runtimeControls?.submit(
      humanMessage("human-first", "first prompt"),
      runContext("project-1"),
    );
  });

  await act(async () => {
    await routeRequest.promise;
  });

  assert.equal(requestedThreadId, "thread-first");
  assert.equal(createThreadSignal?.aborted, false);
  assert.equal(streamRequestCount, 0);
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
    assert.equal(createThreadSignal?.aborted, true);
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.deepEqual(
      snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-first"],
    );
  });

  await act(async () => {
    routeHandoff.resolve();
    await routeHandoff.promise;
  });

  await waitFor(() => {
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.equal(streamRequestCount, 0);
  });
  assert.deepEqual(
    queryClient
      .getQueryData<Message[]>(queryKeys.threadMessages(apiUrl, "thread-first"))
      ?.map((message) => message.id),
    ["human-first"],
  );
});
