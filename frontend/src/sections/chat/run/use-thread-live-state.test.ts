import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { createElement, StrictMode, useEffect, useState } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, render, waitFor } from "@testing-library/react";

import { queryKeys } from "@/lib/query-keys";
import type { Message } from "@/lib/chat-types";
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

function renderLiveState(
  queryClient: QueryClient,
  onProjection: (projection: ThreadLiveProjection) => void,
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
    ),
  );
}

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
    selectThread = setThreadId;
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
    selectThread = setThreadId;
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
