import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { createElement, StrictMode, useEffect, useState } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, render, waitFor } from "@testing-library/react";

import { useThreadMessages } from "@/hooks/use-server-state";
import { queryKeys } from "@/lib/query-keys";
import type { Message } from "@/lib/chat/types";
import {
  useThreadLiveState,
  type ThreadLiveProjection,
} from "./use-thread-live-state";

function controlledSse() {
  let controller!: ReadableStreamDefaultController<Uint8Array>;
  const response = new Response(
    new ReadableStream<Uint8Array>({
      start(value) {
        controller = value;
      },
    }),
    { headers: { "content-type": "text/event-stream" } },
  );
  return {
    emit(event: unknown) {
      controller.enqueue(
        new TextEncoder().encode(`data: ${JSON.stringify(event)}\n\n`),
      );
    },
    fail(error: Error) {
      controller.error(error);
    },
    close() {
      controller.close();
    },
    response,
  };
}

function createDeferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((resolveValue) => {
    resolve = resolveValue;
  });
  return { promise, resolve };
}

type ControlledMessageRead = Readonly<{
  request: Request;
  response: ReturnType<typeof createDeferred<Response>>;
}>;

function controlledMessageReads(stream: ReturnType<typeof controlledSse>) {
  const readsByThread = new Map<string, ControlledMessageRead[]>();
  const fetch: typeof globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    if (url.pathname.endsWith("/events")) return stream.response;
    assert.ok(url.pathname.endsWith("/messages"), url.pathname);
    const threadId = url.pathname.split("/").at(-2);
    assert.ok(threadId);
    const response = createDeferred<Response>();
    readsByThread.set(threadId, [
      ...(readsByThread.get(threadId) ?? []),
      { request, response },
    ]);
    return response.promise;
  };
  return {
    fetch,
    reads(threadId: string) {
      return readsByThread.get(threadId) ?? [];
    },
  };
}

function canonicalMessagesResponse(
  threadId: string,
  includeAssistant: boolean,
): Response {
  const timestamp = "2026-07-13T12:00:00Z";
  return Response.json([
    {
      content: "Question",
      created_at: timestamp,
      id: "human-1",
      metadata_json: null,
      role: "human",
      thread_id: threadId,
      updated_at: timestamp,
    },
    ...(includeAssistant
      ? [
          {
            content: "Complete answer",
            created_at: timestamp,
            id: "assistant-canonical",
            metadata_json: null,
            role: "ai",
            thread_id: threadId,
            updated_at: timestamp,
          },
        ]
      : []),
  ]);
}

function ThreadMessagesProbe({ threadId }: { threadId: string }) {
  useThreadMessages("http://api.test", threadId);
  return null;
}

function renderLiveState(
  queryClient: QueryClient,
  onProjection: (projection: ThreadLiveProjection) => void,
  messageThreadIds: readonly string[] = [],
) {
  function Probe() {
    const projection = useThreadLiveState({
      apiUrl: "http://api.test",
      projectId: "project-1",
      threadId: "thread-1",
    });
    useEffect(() => onProjection(projection), [projection]);
    return null;
  }
  return render(
    createElement(
      QueryClientProvider,
      { client: queryClient },
      createElement(Probe),
      ...messageThreadIds.map((messageThreadId) =>
        createElement(ThreadMessagesProbe, {
          key: messageThreadId,
          threadId: messageThreadId,
        }),
      ),
    ),
  );
}

function installReconnectResourceTracker() {
  const originalSetTimeout = window.setTimeout;
  const originalClearTimeout = window.clearTimeout;
  const originalAddEventListener = AbortSignal.prototype.addEventListener;
  const originalRemoveEventListener = AbortSignal.prototype.removeEventListener;
  let nextTimerId = 9000;
  const resource = {
    callback: null as (() => void) | null,
    handler: null as EventListener | null,
    listenerSignal: null as AbortSignal | null,
    timerId: null as number | null,
  };
  const listenerSignals: AbortSignal[] = [];

  window.setTimeout = ((
    handler: TimerHandler,
    timeout?: number,
    ...args: unknown[]
  ) => {
    if (timeout !== 500 || typeof handler !== "function") {
      return originalSetTimeout(handler, timeout, ...args);
    }
    const reconnectHandler = handler as (...handlerArgs: unknown[]) => void;
    resource.timerId = nextTimerId++;
    resource.callback = () => reconnectHandler(...args);
    resource.handler = reconnectHandler as EventListener;
    return resource.timerId;
  }) as typeof window.setTimeout;
  window.clearTimeout = ((timerId: number | undefined) => {
    if (timerId !== undefined && timerId >= 9000 && timerId < nextTimerId) {
      if (resource.timerId === timerId) {
        resource.timerId = null;
      }
      return;
    }
    originalClearTimeout(timerId);
  }) as typeof window.clearTimeout;
  AbortSignal.prototype.addEventListener = function (
    this: AbortSignal,
    type: string,
    listener: EventListenerOrEventListenerObject,
    options?: boolean | AddEventListenerOptions,
  ) {
    if (type === "abort" && listener === resource.handler) {
      assert.equal(resource.listenerSignal, null);
      resource.listenerSignal = this;
      listenerSignals.push(this);
    }
    Reflect.apply(originalAddEventListener, this, [type, listener, options]);
  } as typeof AbortSignal.prototype.addEventListener;
  AbortSignal.prototype.removeEventListener = function (
    this: AbortSignal,
    type: string,
    listener: EventListenerOrEventListenerObject,
    options?: boolean | EventListenerOptions,
  ) {
    if (
      type === "abort" &&
      listener === resource.handler &&
      resource.listenerSignal === this
    ) {
      resource.listenerSignal = null;
    }
    Reflect.apply(originalRemoveEventListener, this, [type, listener, options]);
  } as typeof AbortSignal.prototype.removeEventListener;

  return {
    activeListenerCount: () => (resource.listenerSignal ? 1 : 0),
    currentTimerCallback: () => resource.callback,
    fireNext() {
      const callback = resource.callback;
      assert.ok(resource.timerId && callback);
      resource.timerId = null;
      callback();
    },
    listenerSignals,
    pendingTimerIds: () => (resource.timerId ? [resource.timerId] : []),
    restore() {
      window.setTimeout = originalSetTimeout;
      window.clearTimeout = originalClearTimeout;
      AbortSignal.prototype.addEventListener = originalAddEventListener;
      AbortSignal.prototype.removeEventListener = originalRemoveEventListener;
    },
  };
}

test("timer-completed reconnect waits release their abort listeners", async () => {
  const queryClient = new QueryClient();
  const streams = [
    controlledSse(),
    controlledSse(),
    controlledSse(),
    controlledSse(),
  ];
  let connectionCount = 0;
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async () => {
    const stream = streams[connectionCount];
    assert.ok(stream);
    connectionCount += 1;
    return stream.response;
  };
  const resources = installReconnectResourceTracker();

  try {
    const view = renderLiveState(queryClient, () => undefined);
    await waitFor(() => assert.equal(connectionCount, 1));

    for (let index = 0; index < 3; index += 1) {
      act(() => streams[index]?.close());
      await waitFor(() => {
        assert.equal(resources.pendingTimerIds().length, 1);
        assert.equal(resources.activeListenerCount(), 1);
      });

      act(() => resources.fireNext());
      assert.equal(resources.pendingTimerIds().length, 0);
      assert.equal(resources.activeListenerCount(), 0);
      await waitFor(() => assert.equal(connectionCount, index + 2));
      assert.equal(connectionCount, index + 2);
    }

    assert.equal(resources.listenerSignals.length, 3);
    assert.equal(new Set(resources.listenerSignals).size, 1);
    view.unmount();
    assert.equal(resources.pendingTimerIds().length, 0);
    assert.equal(resources.activeListenerCount(), 0);
  } finally {
    resources.restore();
    globalThis.fetch = originalFetch;
    queryClient.clear();
  }
});

test("abort-completed reconnect wait cancels its timer and completes once", async () => {
  const queryClient = new QueryClient();
  const stream = controlledSse();
  let connectionCount = 0;
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async () => {
    connectionCount += 1;
    return stream.response;
  };
  const resources = installReconnectResourceTracker();

  try {
    const view = renderLiveState(queryClient, () => undefined);
    await waitFor(() => assert.equal(connectionCount, 1));
    act(() => stream.close());
    await waitFor(() => {
      assert.equal(resources.pendingTimerIds().length, 1);
      assert.equal(resources.activeListenerCount(), 1);
    });
    const timerId = resources.pendingTimerIds()[0];
    const timerCallback = resources.currentTimerCallback();
    assert.ok(timerId);
    assert.ok(timerCallback);

    view.unmount();
    await waitFor(() => {
      assert.equal(resources.pendingTimerIds().length, 0);
      assert.equal(resources.activeListenerCount(), 0);
    });
    act(() => timerCallback());
    await Promise.resolve();
    assert.equal(connectionCount, 1);
    assert.equal(resources.pendingTimerIds().length, 0);
    assert.equal(resources.activeListenerCount(), 0);
  } finally {
    resources.restore();
    globalThis.fetch = originalFetch;
    queryClient.clear();
  }
});

test("observed-start chunks render ephemerally and canonical change clears them", async () => {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false, staleTime: Infinity } },
  });
  const canonical: Message[] = [
    { id: "human-1", role: "user", metadata: {}, parts: [] },
  ];
  queryClient.setQueryData(
    queryKeys.threadMessages("http://api.test", "thread-1"),
    canonical,
  );
  const firstAnchorKey = queryKeys.documentChatAnchors(
    "http://api.test",
    "document-1",
  );
  const secondAnchorKey = queryKeys.documentChatAnchors(
    "http://api.test",
    "document-2",
  );
  const otherApiAnchorKey = queryKeys.documentChatAnchors(
    "http://other-api.test",
    "document-1",
  );
  queryClient.setQueryData(firstAnchorKey, []);
  queryClient.setQueryData(secondAnchorKey, []);
  queryClient.setQueryData(otherApiAnchorKey, []);
  const stream = controlledSse();
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async () => stream.response;
  const projections: ThreadLiveProjection[] = [];

  try {
    const view = renderLiveState(queryClient, (projection) => {
      projections.push(projection);
    });
    act(() => {
      stream.emit({
        type: "thread.run.status",
        threadId: "thread-1",
        activity: "idle",
        activeRunId: null,
        regeneration: { availability: "ineligible" },
      });
      stream.emit({
        type: "thread.run.started",
        threadId: "thread-1",
        runId: "run-1",
        assistantId: "assistant-live",
      });
      stream.emit({
        type: "thread.run.chunk",
        threadId: "thread-1",
        runId: "wrong-run",
        chunk: { type: "text-delta", id: "text-1", delta: "wrong" },
      });
      stream.emit({
        type: "thread.run.chunk",
        threadId: "thread-1",
        runId: "run-1",
        chunk: {
          type: "start",
          messageId: "assistant-live",
          messageMetadata: { backend_message_id: "assistant-live" },
        },
      });
      stream.emit({
        type: "thread.run.chunk",
        threadId: "thread-1",
        runId: "run-1",
        chunk: { type: "text-start", id: "text-1" },
      });
      stream.emit({
        type: "thread.run.chunk",
        threadId: "thread-1",
        runId: "run-1",
        chunk: { type: "text-delta", id: "text-1", delta: "partial" },
      });
    });

    await waitFor(() => {
      const live = projections.at(-1)?.live;
      assert.equal(live?.assistant?.id, "assistant-live");
      assert.equal(live?.assistant?.parts[0]?.type, "text");
      assert.equal(
        live?.assistant?.parts[0]?.type === "text"
          ? live.assistant.parts[0].text
          : null,
        "partial",
      );
    });
    assert.deepEqual(
      queryClient.getQueryData(
        queryKeys.threadMessages("http://api.test", "thread-1"),
      ),
      canonical,
    );

    act(() => {
      stream.emit({
        type: "thread.messages.changed",
        threadId: "thread-1",
        runId: "run-1",
      });
    });
    await waitFor(() => {
      assert.equal(projections.at(-1)?.live?.assistant, null);
      assert.equal(
        queryClient.getQueryState(
          queryKeys.threadMessages("http://api.test", "thread-1"),
        )?.isInvalidated,
        true,
      );
    });
    assert.deepEqual(
      queryClient.getQueryData(
        queryKeys.threadMessages("http://api.test", "thread-1"),
      ),
      canonical,
    );
    assert.equal(
      queryClient.getQueryState(firstAnchorKey)?.isInvalidated,
      true,
    );
    assert.equal(
      queryClient.getQueryState(secondAnchorKey)?.isInvalidated,
      true,
    );
    assert.equal(
      queryClient.getQueryState(otherApiAnchorKey)?.isInvalidated,
      false,
    );
    view.unmount();
  } finally {
    globalThis.fetch = originalFetch;
    queryClient.clear();
  }
});

test("anchor invalidation failure is logged without interrupting live events", async (t) => {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false, staleTime: Infinity } },
  });
  const stream = controlledSse();
  const originalFetch = globalThis.fetch;
  let connections = 0;
  globalThis.fetch = async () => {
    connections += 1;
    return stream.response;
  };
  const projections: ThreadLiveProjection[] = [];
  const logs: unknown[][] = [];
  t.mock.method(console, "error", (...args: unknown[]) => logs.push(args));
  const invalidateQueries = queryClient.invalidateQueries.bind(queryClient);
  t.mock.method(
    queryClient,
    "invalidateQueries",
    (filters: Parameters<QueryClient["invalidateQueries"]>[0]) => {
      if (
        JSON.stringify(filters?.queryKey) ===
        JSON.stringify(queryKeys.documentChatAnchorsRoot("http://api.test"))
      ) {
        return Promise.reject(new Error("anchor cache unavailable"));
      }
      return invalidateQueries(filters);
    },
  );

  try {
    const view = renderLiveState(queryClient, (projection) => {
      projections.push(projection);
    });
    act(() => {
      stream.emit({
        type: "thread.run.status",
        threadId: "thread-1",
        activity: "idle",
        activeRunId: null,
        regeneration: { availability: "ineligible" },
      });
      stream.emit({
        type: "thread.messages.changed",
        threadId: "thread-1",
        runId: null,
      });
    });
    await waitFor(() =>
      assert.equal(
        logs.some(
          ([message]) => message === "Failed to refresh chat selection anchors",
        ),
        true,
      ),
    );

    act(() => {
      stream.emit({
        type: "thread.run.started",
        threadId: "thread-1",
        runId: "run-after-cache-failure",
        assistantId: "assistant-after-cache-failure",
      });
    });
    await waitFor(() =>
      assert.equal(projections.at(-1)?.live?.activity, "running"),
    );
    assert.equal(connections, 1);
    view.unmount();
  } finally {
    globalThis.fetch = originalFetch;
    queryClient.clear();
  }
});

test("initial status cancels a cold canonical read before exact recovery", async () => {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false, staleTime: Infinity } },
  });
  const messagesKey = queryKeys.threadMessages("http://api.test", "thread-1");
  const unrelatedKey = queryKeys.threadMessages("http://api.test", "thread-2");
  const stream = controlledSse();
  const requests = controlledMessageReads(stream);
  const originalFetch = globalThis.fetch;
  globalThis.fetch = requests.fetch;
  const originalCancelQueriesMethod = queryClient.cancelQueries;
  const originalCancelQueries = originalCancelQueriesMethod.bind(queryClient);
  const cancellationCompleted = createDeferred<void>();
  const cancellationSettlementGate = createDeferred<void>();
  queryClient.cancelQueries = async (...args) => {
    await originalCancelQueries(...args);
    cancellationCompleted.resolve();
    await cancellationSettlementGate.promise;
  };
  const projections: ThreadLiveProjection[] = [];
  const unhandledRejections: unknown[] = [];
  const recordUnhandledRejection = (error: unknown) => {
    unhandledRejections.push(error);
  };
  process.on("unhandledRejection", recordUnhandledRejection);
  let view: ReturnType<typeof renderLiveState> | undefined;

  try {
    view = renderLiveState(
      queryClient,
      (projection) => {
        projections.push(projection);
      },
      ["thread-1", "thread-2"],
    );
    await waitFor(() => {
      assert.equal(requests.reads("thread-1").length, 1);
      assert.equal(requests.reads("thread-2").length, 1);
    });
    const staleRead = requests.reads("thread-1")[0];
    const unrelatedRead = requests.reads("thread-2")[0];
    assert.ok(staleRead);
    assert.ok(unrelatedRead);
    assert.equal(queryClient.getQueryData(messagesKey), undefined);

    act(() => {
      stream.emit({
        type: "thread.run.status",
        threadId: "thread-1",
        activity: "idle",
        activeRunId: null,
        regeneration: { availability: "ineligible" },
      });
    });
    await act(async () => {
      await cancellationCompleted.promise;
    });
    await waitFor(() => {
      assert.equal(staleRead.request.signal.aborted, true);
      assert.equal(requests.reads("thread-1").length, 1);
      assert.equal(requests.reads("thread-2").length, 1);
      assert.equal(unrelatedRead.request.signal.aborted, false);
      assert.equal(projections.at(-1)?.live?.activity, "idle");
      assert.equal(projections.at(-1)?.live?.assistant, null);
    });

    await act(async () => {
      cancellationSettlementGate.resolve();
      await Promise.resolve();
    });
    await waitFor(() => {
      assert.equal(requests.reads("thread-1").length, 2);
      assert.equal(
        queryClient.getQueryState(messagesKey)?.fetchStatus,
        "fetching",
      );
    });
    const recoveryRead = requests.reads("thread-1")[1];
    assert.ok(recoveryRead);
    assert.equal(staleRead.request.signal.aborted, true);
    assert.equal(queryClient.getQueryData(messagesKey), undefined);

    await act(async () => {
      recoveryRead.response.resolve(
        canonicalMessagesResponse("thread-1", true),
      );
      await Promise.resolve();
    });
    await waitFor(() => {
      assert.deepEqual(
        queryClient
          .getQueryData<Message[]>(messagesKey)
          ?.map((message) => message.id),
        ["human-1", "assistant-canonical"],
      );
    });

    await act(async () => {
      staleRead.response.resolve(canonicalMessagesResponse("thread-1", false));
      await Promise.resolve();
      await Promise.resolve();
    });
    assert.deepEqual(
      queryClient
        .getQueryData<Message[]>(messagesKey)
        ?.map((message) => message.id),
      ["human-1", "assistant-canonical"],
    );
    assert.equal(
      queryClient
        .getQueryData<Message[]>(messagesKey)
        ?.some((message) => message.id === "assistant-live"),
      false,
    );
    assert.equal(requests.reads("thread-2").length, 1);
    assert.equal(queryClient.getQueryData(unrelatedKey), undefined);
    assert.equal(projections.at(-1)?.connectionError, null);
    assert.deepEqual(unhandledRejections, []);

    await act(async () => {
      unrelatedRead.response.resolve(
        canonicalMessagesResponse("thread-2", false),
      );
      await Promise.resolve();
    });
    await waitFor(() => {
      assert.equal(
        queryClient.getQueryState(unrelatedKey)?.fetchStatus,
        "idle",
      );
    });
  } finally {
    view?.unmount();
    queryClient.cancelQueries = originalCancelQueriesMethod;
    cancellationCompleted.resolve();
    cancellationSettlementGate.resolve();
    for (const threadId of ["thread-1", "thread-2"] as const) {
      for (const read of requests.reads(threadId)) {
        read.response.resolve(canonicalMessagesResponse(threadId, false));
      }
    }
    process.off("unhandledRejection", recordUnhandledRejection);
    globalThis.fetch = originalFetch;
    queryClient.clear();
  }
});

test("connected canonical change supersedes the status replacement read", async () => {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false, staleTime: Infinity } },
  });
  const messagesKey = queryKeys.threadMessages("http://api.test", "thread-1");
  const stream = controlledSse();
  const requests = controlledMessageReads(stream);
  const originalFetch = globalThis.fetch;
  globalThis.fetch = requests.fetch;
  const projections: ThreadLiveProjection[] = [];

  try {
    const view = renderLiveState(
      queryClient,
      (projection) => {
        projections.push(projection);
      },
      ["thread-1"],
    );
    await waitFor(() => assert.equal(requests.reads("thread-1").length, 1));
    const preStatusRead = requests.reads("thread-1")[0];
    assert.ok(preStatusRead);

    act(() => {
      stream.emit({
        type: "thread.run.status",
        threadId: "thread-1",
        activity: "idle",
        activeRunId: null,
        regeneration: { availability: "ineligible" },
      });
    });
    await waitFor(() => {
      assert.equal(preStatusRead.request.signal.aborted, true);
      assert.equal(requests.reads("thread-1").length, 2);
    });
    const statusRecoveryRead = requests.reads("thread-1")[1];
    assert.ok(statusRecoveryRead);
    assert.equal(
      queryClient.getQueryState(messagesKey)?.fetchStatus,
      "fetching",
    );

    act(() => {
      stream.emit({
        type: "thread.run.started",
        threadId: "thread-1",
        runId: "run-1",
        assistantId: "assistant-live",
      });
      stream.emit({
        type: "thread.run.chunk",
        threadId: "thread-1",
        runId: "run-1",
        chunk: { type: "text-start", id: "text-live" },
      });
      stream.emit({
        type: "thread.run.chunk",
        threadId: "thread-1",
        runId: "run-1",
        chunk: { type: "text-delta", id: "text-live", delta: "partial" },
      });
    });
    await waitFor(() => {
      const part = projections.at(-1)?.live?.assistant?.parts[0];
      assert.equal(part?.type === "text" ? part.text : null, "partial");
      assert.equal(requests.reads("thread-1").length, 2);
      assert.equal(statusRecoveryRead.request.signal.aborted, false);
    });

    act(() => {
      stream.emit({
        type: "thread.messages.changed",
        threadId: "thread-1",
        runId: "run-1",
      });
    });
    await waitFor(() => {
      assert.equal(statusRecoveryRead.request.signal.aborted, true);
      assert.equal(requests.reads("thread-1").length, 3);
      assert.equal(projections.at(-1)?.live?.assistant, null);
    });
    const changeRecoveryRead = requests.reads("thread-1")[2];
    assert.ok(changeRecoveryRead);
    assert.equal(statusRecoveryRead.request.signal.aborted, true);

    await act(async () => {
      changeRecoveryRead.response.resolve(
        canonicalMessagesResponse("thread-1", true),
      );
      await Promise.resolve();
    });
    await waitFor(() => {
      assert.deepEqual(
        queryClient
          .getQueryData<Message[]>(messagesKey)
          ?.map((message) => message.id),
        ["human-1", "assistant-canonical"],
      );
    });

    await act(async () => {
      statusRecoveryRead.response.resolve(
        canonicalMessagesResponse("thread-1", false),
      );
      preStatusRead.response.resolve(
        canonicalMessagesResponse("thread-1", false),
      );
      await Promise.resolve();
      await Promise.resolve();
    });
    assert.deepEqual(
      queryClient
        .getQueryData<Message[]>(messagesKey)
        ?.map((message) => message.id),
      ["human-1", "assistant-canonical"],
    );
    assert.equal(projections.at(-1)?.connectionError, null);
    view.unmount();
  } finally {
    globalThis.fetch = originalFetch;
    queryClient.clear();
  }
});

for (const reconnectActivity of ["idle", "running"] as const) {
  test(`reconnecting with ${reconnectActivity} status refreshes missed canonical messages`, async () => {
    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false, staleTime: Infinity } },
    });
    const messagesKey = queryKeys.threadMessages("http://api.test", "thread-1");
    const staleCanonical: Message[] = [
      { id: "human-1", role: "user", metadata: {}, parts: [] },
    ];
    const recoveredCanonical: Message[] = [
      ...staleCanonical,
      {
        id: "assistant-canonical",
        role: "assistant",
        metadata: {},
        parts: [{ type: "text", text: "complete" }],
      },
    ];
    let canonical = staleCanonical;
    let canonicalReads = 0;
    queryClient.setQueryDefaults(messagesKey, {
      queryFn: async () => {
        canonicalReads += 1;
        return canonical;
      },
    });
    queryClient.setQueryData(messagesKey, staleCanonical);

    const streams = [controlledSse(), controlledSse()];
    let connectionCount = 0;
    const originalFetch = globalThis.fetch;
    globalThis.fetch = async () => {
      const stream = streams[connectionCount];
      assert.ok(stream, "unexpected extra event connection");
      connectionCount += 1;
      return stream.response;
    };
    const originalSetTimeout = window.setTimeout;
    const reconnectControl: { release: (() => void) | null } = {
      release: null,
    };
    window.setTimeout = ((
      handler: TimerHandler,
      timeout?: number,
      ...args: unknown[]
    ) => {
      if (timeout === 500 && typeof handler === "function") {
        reconnectControl.release = () => handler(...args);
        return 991;
      }
      return originalSetTimeout(handler, timeout, ...args);
    }) as typeof window.setTimeout;
    const projections: ThreadLiveProjection[] = [];

    try {
      const view = renderLiveState(queryClient, (projection) => {
        projections.push(projection);
      });
      act(() => {
        streams[0].emit({
          type: "thread.run.status",
          threadId: "thread-1",
          activity: "idle",
          activeRunId: null,
          regeneration: { availability: "ineligible" },
        });
        streams[0].emit({
          type: "thread.run.started",
          threadId: "thread-1",
          runId: "run-disconnected",
          assistantId: "assistant-live",
        });
        streams[0].emit({
          type: "thread.run.chunk",
          threadId: "thread-1",
          runId: "run-disconnected",
          chunk: { type: "text-start", id: "text-live" },
        });
        streams[0].emit({
          type: "thread.run.chunk",
          threadId: "thread-1",
          runId: "run-disconnected",
          chunk: { type: "text-delta", id: "text-live", delta: "partial" },
        });
      });
      await waitFor(() => {
        assert.equal(canonicalReads, 1);
        const part = projections.at(-1)?.live?.assistant?.parts[0];
        assert.equal(part?.type === "text" ? part.text : null, "partial");
      });
      assert.deepEqual(queryClient.getQueryData(messagesKey), staleCanonical);

      act(() => streams[0].close());
      await waitFor(() => {
        assert.equal(
          projections.at(-1)?.connectionError?.message,
          "Chat live updates disconnected.",
        );
        assert.ok(reconnectControl.release);
      });
      canonical = recoveredCanonical;
      assert.deepEqual(queryClient.getQueryData(messagesKey), staleCanonical);

      const reconnect = reconnectControl.release;
      assert.ok(reconnect);
      act(() => reconnect());
      await waitFor(() => assert.equal(connectionCount, 2));
      assert.deepEqual(queryClient.getQueryData(messagesKey), staleCanonical);

      act(() => {
        streams[1].emit({
          type: "thread.run.status",
          threadId: "thread-1",
          activity: reconnectActivity,
          activeRunId:
            reconnectActivity === "running" ? "run-reconnected" : null,
          regeneration: {
            availability:
              reconnectActivity === "running" ? "unavailable" : "eligible",
            ...(reconnectActivity === "idle"
              ? {
                  target: {
                    humanMessageId: "human-1",
                    expectedAssistantMessageId: "assistant-canonical",
                  },
                }
              : {}),
          },
        });
      });
      await waitFor(() => {
        assert.equal(canonicalReads, 2);
        assert.deepEqual(
          queryClient.getQueryData(messagesKey),
          recoveredCanonical,
        );
        assert.equal(projections.at(-1)?.live?.activity, reconnectActivity);
        assert.equal(projections.at(-1)?.live?.assistant, null);
      });
      assert.equal(
        recoveredCanonical.some((message) =>
          message.parts.some(
            (part) => part.type === "text" && part.text === "partial",
          ),
        ),
        false,
      );
      view.unmount();
    } finally {
      window.setTimeout = originalSetTimeout;
      globalThis.fetch = originalFetch;
      queryClient.clear();
    }
  });
}

for (const terminal of ["failed", "cancelled"] as const) {
  test(`${terminal} observed run discards ephemeral output`, async () => {
    const queryClient = new QueryClient();
    const stream = controlledSse();
    const originalFetch = globalThis.fetch;
    globalThis.fetch = async () => stream.response;
    const projections: ThreadLiveProjection[] = [];

    try {
      const view = renderLiveState(queryClient, (projection) => {
        projections.push(projection);
      });
      act(() => {
        stream.emit({
          type: "thread.run.status",
          threadId: "thread-1",
          activity: "idle",
          activeRunId: null,
          regeneration: { availability: "ineligible" },
        });
        stream.emit({
          type: "thread.run.started",
          threadId: "thread-1",
          runId: "run-1",
          assistantId: "assistant-live",
        });
        stream.emit({
          type: "thread.run.chunk",
          threadId: "thread-1",
          runId: "run-1",
          chunk: { type: "text-start", id: "text-1" },
        });
        stream.emit({
          type: "thread.run.chunk",
          threadId: "thread-1",
          runId: "run-1",
          chunk: { type: "text-delta", id: "text-1", delta: "partial" },
        });
      });
      await waitFor(() =>
        assert.equal(projections.at(-1)?.live?.assistant?.id, "assistant-live"),
      );

      act(() => {
        stream.emit({
          type: `thread.run.${terminal}`,
          threadId: "thread-1",
          runId: "run-1",
          ...(terminal === "failed"
            ? { error: "The assistant response failed." }
            : {}),
        });
      });
      await waitFor(() => {
        const live = projections.at(-1)?.live;
        assert.equal(live?.activity, "idle");
        assert.equal(live?.assistant, null);
        assert.equal(live?.backgroundGeneration, false);
        assert.equal(
          live?.error,
          terminal === "failed" ? "The assistant response failed." : null,
        );
      });
      view.unmount();
    } finally {
      globalThis.fetch = originalFetch;
      queryClient.clear();
    }
  });
}

test("mid-run status shows background generation and never renders a suffix", async () => {
  const queryClient = new QueryClient();
  const stream = controlledSse();
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async () => stream.response;
  const projections: ThreadLiveProjection[] = [];

  try {
    const view = renderLiveState(queryClient, (projection) => {
      projections.push(projection);
    });
    act(() => {
      stream.emit({
        type: "thread.run.status",
        threadId: "thread-1",
        activity: "running",
        activeRunId: "run-late",
        regeneration: { availability: "unavailable" },
      });
      stream.emit({
        type: "thread.run.started",
        threadId: "thread-1",
        runId: "run-late",
        assistantId: "assistant-late",
      });
      stream.emit({
        type: "thread.run.chunk",
        threadId: "thread-1",
        runId: "run-late",
        chunk: { type: "text-start", id: "text-late" },
      });
      stream.emit({
        type: "thread.run.chunk",
        threadId: "thread-1",
        runId: "run-late",
        chunk: { type: "text-delta", id: "text-late", delta: "suffix" },
      });
    });
    await waitFor(() => {
      const live = projections.at(-1)?.live;
      assert.equal(live?.activity, "running");
      assert.equal(live?.backgroundGeneration, true);
      assert.equal(live?.assistant, null);
    });

    act(() => {
      stream.emit({
        type: "thread.run.failed",
        threadId: "thread-1",
        runId: "run-late",
        error: "The assistant response failed.",
      });
      stream.emit({
        type: "thread.run.idle",
        threadId: "thread-1",
        runId: "run-late",
        error: "The assistant response failed.",
        regeneration: {
          availability: "eligible",
          target: {
            humanMessageId: "human-1",
            expectedAssistantMessageId: null,
          },
        },
      });
    });
    await waitFor(() => {
      const live = projections.at(-1)?.live;
      assert.equal(live?.activity, "idle");
      assert.equal(live?.backgroundGeneration, false);
      assert.equal(live?.error, "The assistant response failed.");
      assert.equal(live?.regeneration.availability, "eligible");
    });
    view.unmount();
  } finally {
    globalThis.fetch = originalFetch;
    queryClient.clear();
  }
});

test("rejects a connection whose first event is not current status", async () => {
  const queryClient = new QueryClient();
  const stream = controlledSse();
  const projections: ThreadLiveProjection[] = [];
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async () => stream.response;

  try {
    const view = renderLiveState(queryClient, (projection) => {
      projections.push(projection);
    });
    act(() => {
      stream.emit({ type: "thread.messages.changed", threadId: "thread-1" });
    });
    await waitFor(() => {
      assert.match(
        projections.at(-1)?.connectionError?.message ?? "",
        /begin with current run status/,
      );
    });
    assert.equal(projections.at(-1)?.live, null);
    view.unmount();
  } finally {
    globalThis.fetch = originalFetch;
    queryClient.clear();
  }
});

test("connection failure does not manufacture a generation failure", async () => {
  const queryClient = new QueryClient();
  const stream = controlledSse();
  const projections: ThreadLiveProjection[] = [];
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async () => stream.response;

  try {
    const view = renderLiveState(queryClient, (projection) => {
      projections.push(projection);
    });
    act(() => {
      stream.emit({
        type: "thread.run.status",
        threadId: "thread-1",
        activity: "idle",
        activeRunId: null,
        regeneration: { availability: "ineligible" },
      });
      stream.emit({
        type: "thread.run.started",
        threadId: "thread-1",
        runId: "run-observed",
        assistantId: "assistant-observed",
      });
      stream.emit({
        type: "thread.run.chunk",
        threadId: "thread-1",
        runId: "run-observed",
        chunk: { type: "text-start", id: "text-observed" },
      });
    });
    await waitFor(() =>
      assert.equal(
        projections.at(-1)?.live?.assistant?.id,
        "assistant-observed",
      ),
    );

    act(() => stream.fail(new Error("mailbox overflow")));
    await waitFor(() => assert.ok(projections.at(-1)?.connectionError));
    assert.equal(projections.at(-1)?.live?.activity, "running");
    assert.equal(projections.at(-1)?.live?.assistant, null);
    assert.equal(projections.at(-1)?.live?.backgroundGeneration, true);
    assert.equal(projections.at(-1)?.live?.error, null);
    view.unmount();
  } finally {
    globalThis.fetch = originalFetch;
    queryClient.clear();
  }
});

test("clean stream EOF discards incomplete output before reconnecting", async () => {
  const queryClient = new QueryClient();
  const stream = controlledSse();
  const projections: ThreadLiveProjection[] = [];
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async () => stream.response;

  try {
    const view = renderLiveState(queryClient, (projection) => {
      projections.push(projection);
    });
    act(() => {
      stream.emit({
        type: "thread.run.status",
        threadId: "thread-1",
        activity: "idle",
        activeRunId: null,
        regeneration: { availability: "ineligible" },
      });
      stream.emit({
        type: "thread.run.started",
        threadId: "thread-1",
        runId: "run-observed",
        assistantId: "assistant-observed",
      });
      stream.emit({
        type: "thread.run.chunk",
        threadId: "thread-1",
        runId: "run-observed",
        chunk: { type: "text-start", id: "text-observed" },
      });
      stream.emit({
        type: "thread.run.chunk",
        threadId: "thread-1",
        runId: "run-observed",
        chunk: {
          type: "text-delta",
          id: "text-observed",
          delta: "incomplete",
        },
      });
    });
    await waitFor(() => {
      const assistant = projections.at(-1)?.live?.assistant;
      assert.equal(assistant?.parts[0]?.type, "text");
      assert.equal(
        assistant?.parts[0]?.type === "text" ? assistant.parts[0].text : null,
        "incomplete",
      );
    });

    act(() => stream.close());
    await waitFor(() =>
      assert.equal(
        projections.at(-1)?.connectionError?.message,
        "Chat live updates disconnected.",
      ),
    );
    assert.equal(projections.at(-1)?.live?.activity, "running");
    assert.equal(projections.at(-1)?.live?.assistant, null);
    assert.equal(projections.at(-1)?.live?.backgroundGeneration, true);
    assert.equal(projections.at(-1)?.live?.error, null);
    view.unmount();
  } finally {
    globalThis.fetch = originalFetch;
    queryClient.clear();
  }
});

test("route replacement and Strict Mode leave one effective visible subscription", async () => {
  const queryClient = new QueryClient();
  const activeCounts = new Map<string, number>();
  let maximumActiveConnections = 0;
  const requestMethods: string[] = [];
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    requestMethods.push(request.method);
    const threadId = new URL(request.url).pathname.split("/").at(-2);
    assert.ok(threadId);
    const nextCount = (activeCounts.get(threadId) ?? 0) + 1;
    activeCounts.set(threadId, nextCount);
    maximumActiveConnections = Math.max(
      maximumActiveConnections,
      [...activeCounts.values()].reduce((total, count) => total + count, 0),
    );
    request.signal.addEventListener(
      "abort",
      () => {
        const remaining = (activeCounts.get(threadId) ?? 1) - 1;
        if (remaining > 0) activeCounts.set(threadId, remaining);
        else activeCounts.delete(threadId);
      },
      { once: true },
    );
    const event = {
      type: "thread.run.status",
      threadId,
      activity: "idle",
      activeRunId: null,
      regeneration: { availability: "ineligible" },
    };
    return new Response(
      new ReadableStream<Uint8Array>({
        start(controller) {
          controller.enqueue(
            new TextEncoder().encode(`data: ${JSON.stringify(event)}\n\n`),
          );
        },
      }),
      { headers: { "content-type": "text/event-stream" } },
    );
  };
  let selectThread: ((threadId: string) => void) | null = null;

  function Probe() {
    const [threadId, setThreadId] = useState("thread-1");
    useEffect(() => {
      selectThread = setThreadId;
      return () => {
        selectThread = null;
      };
    }, []);
    useThreadLiveState({
      apiUrl: "http://api.test",
      projectId: "project-1",
      threadId,
    });
    return null;
  }

  try {
    const view = render(
      createElement(
        StrictMode,
        null,
        createElement(
          QueryClientProvider,
          { client: queryClient },
          createElement(Probe),
        ),
      ),
    );
    await waitFor(() =>
      assert.deepEqual([...activeCounts.entries()], [["thread-1", 1]]),
    );
    act(() => {
      assert.ok(selectThread);
      selectThread("thread-2");
    });
    await waitFor(() =>
      assert.deepEqual([...activeCounts.entries()], [["thread-2", 1]]),
    );
    view.unmount();
    await waitFor(() => assert.equal(activeCounts.size, 0));
    assert.equal(maximumActiveConnections, 1);
    assert.ok(requestMethods.every((method) => method === "GET"));
  } finally {
    globalThis.fetch = originalFetch;
    queryClient.clear();
  }
});

test("returning to a thread clears its prior live output before current status", async () => {
  const queryClient = new QueryClient();
  const visits = new Map<string, number>();
  const streams = new Map<string, ReturnType<typeof controlledSse>[]>();
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const threadId = new URL(request.url).pathname.split("/").at(-2);
    assert.ok(threadId);
    const visit = (visits.get(threadId) ?? 0) + 1;
    visits.set(threadId, visit);
    const stream = controlledSse();
    streams.set(threadId, [...(streams.get(threadId) ?? []), stream]);
    if (visit === 1) {
      stream.emit({
        type: "thread.run.status",
        threadId,
        activity: "idle",
        activeRunId: null,
        regeneration: { availability: "ineligible" },
      });
    }
    return stream.response;
  };
  const projections: ThreadLiveProjection[] = [];
  let selectThread: ((threadId: string | null) => void) | null = null;

  function Probe() {
    const [threadId, setThreadId] = useState<string | null>("thread-1");
    useEffect(() => {
      selectThread = setThreadId;
      return () => {
        selectThread = null;
      };
    }, []);
    const projection = useThreadLiveState({
      apiUrl: "http://api.test",
      projectId: "project-1",
      threadId,
    });
    useEffect(() => {
      projections.push(projection);
    }, [projection]);
    return null;
  }

  try {
    const view = render(
      createElement(
        QueryClientProvider,
        { client: queryClient },
        createElement(Probe),
      ),
    );
    await waitFor(() =>
      assert.equal(projections.at(-1)?.live?.activity, "idle"),
    );
    const initialStream = streams.get("thread-1")?.[0];
    assert.ok(initialStream);
    act(() => {
      initialStream.emit({
        type: "thread.run.started",
        threadId: "thread-1",
        runId: "run-initial",
        assistantId: "assistant-initial",
      });
      initialStream.emit({
        type: "thread.run.chunk",
        threadId: "thread-1",
        runId: "run-initial",
        chunk: { type: "text-start", id: "text-initial" },
      });
      initialStream.emit({
        type: "thread.run.chunk",
        threadId: "thread-1",
        runId: "run-initial",
        chunk: { type: "text-delta", id: "text-initial", delta: "stale" },
      });
    });
    await waitFor(() => {
      const part = projections.at(-1)?.live?.assistant?.parts[0];
      assert.equal(part?.type === "text" ? part.text : null, "stale");
    });

    act(() => {
      assert.ok(selectThread);
      selectThread(null);
    });
    await waitFor(() => assert.equal(projections.at(-1)?.live, null));
    act(() => {
      assert.ok(selectThread);
      selectThread("thread-1");
    });
    await waitFor(() => {
      assert.equal(visits.get("thread-1"), 2);
      assert.equal(projections.at(-1)?.live, null);
    });

    const returnedStream = streams.get("thread-1")?.at(-1);
    assert.ok(returnedStream);
    act(() => {
      returnedStream.emit({
        type: "thread.run.status",
        threadId: "thread-1",
        activity: "running",
        activeRunId: "run-returned",
        regeneration: { availability: "unavailable" },
      });
      returnedStream.emit({
        type: "thread.run.started",
        threadId: "thread-1",
        runId: "run-returned",
        assistantId: "assistant-returned",
      });
      returnedStream.emit({
        type: "thread.run.chunk",
        threadId: "thread-1",
        runId: "run-returned",
        chunk: { type: "text-delta", id: "text-returned", delta: "suffix" },
      });
    });
    await waitFor(() => {
      const live = projections.at(-1)?.live;
      assert.equal(live?.activity, "running");
      assert.equal(live?.backgroundGeneration, true);
      assert.equal(live?.assistant, null);
    });
    view.unmount();
  } finally {
    globalThis.fetch = originalFetch;
    queryClient.clear();
  }
});
