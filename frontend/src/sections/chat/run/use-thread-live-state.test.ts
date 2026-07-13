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

test("observed-start chunks render ephemerally and canonical settlement clears them", async () => {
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
      assert.equal(live?.activity, "quiescent");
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
    assert.equal(projections.at(-1)?.hasStatus, false);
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

test("route replacement and Strict Mode leave only current presentation state", async () => {
  const queryClient = new QueryClient();
  const activeThreadIds = new Set<string>();
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const threadId = new URL(request.url).pathname.split("/").at(-2);
    assert.ok(threadId);
    activeThreadIds.add(threadId);
    request.signal.addEventListener(
      "abort",
      () => activeThreadIds.delete(threadId),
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
    await waitFor(() => assert.deepEqual([...activeThreadIds], ["thread-1"]));
    act(() => {
      assert.ok(selectThread);
      selectThread("thread-2");
    });
    await waitFor(() => assert.deepEqual([...activeThreadIds], ["thread-2"]));
    view.unmount();
    await waitFor(() => assert.equal(activeThreadIds.size, 0));
  } finally {
    globalThis.fetch = originalFetch;
    queryClient.clear();
  }
});
