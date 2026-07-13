import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { createElement, StrictMode, useEffect, useState } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, render, waitFor } from "@testing-library/react";

import { queryKeys } from "@/lib/query-keys";
import {
  useThreadLiveState,
  type ThreadLiveProjection,
} from "./use-thread-live-state";

function sse(events: unknown[]): Response {
  return new Response(
    events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join(""),
    { headers: { "content-type": "text/event-stream" } },
  );
}

function snapshot(
  overrides: Record<string, unknown> = {},
): Record<string, unknown> {
  return {
    assistant: null,
    error: null,
    regeneration: { availability: "ineligible" },
    status: "idle",
    threadId: "thread-1",
    ...overrides,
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

test("projects full replacement snapshots and invalidates canonical messages", async () => {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false, staleTime: Infinity } },
  });
  const projections: ThreadLiveProjection[] = [];
  const originalFetch = globalThis.fetch;
  let eventRequests = 0;
  globalThis.fetch = async () => {
    eventRequests += 1;
    return sse([
      {
        type: "thread.run.snapshot",
        snapshot: snapshot({
          assistant: {
            id: "assistant-live",
            metadata: {},
            parts: [{ type: "text", text: "partial" }],
          },
          regeneration: { availability: "unavailable" },
          status: "running",
        }),
      },
      {
        type: "thread.messages.changed",
        snapshot: snapshot({
          regeneration: {
            availability: "eligible",
            target: {
              expectedAssistantMessageId: "assistant-1",
              humanMessageId: "human-1",
            },
          },
        }),
      },
    ]);
  };

  try {
    queryClient.setQueryData(
      queryKeys.threadMessages("http://api.test", "thread-1"),
      [],
    );
    queryClient.setQueryData(
      queryKeys.documentChatAnchors("http://api.test", "document-1"),
      [],
    );
    const view = renderLiveState(queryClient, (projection) => {
      projections.push(projection);
    });
    await waitFor(() => {
      const projection = projections.at(-1);
      assert.equal(projection?.hasSnapshot, true);
      assert.equal(projection?.live?.activity, "quiescent");
      assert.equal(projection?.live?.assistant, null);
      assert.deepEqual(projection?.live?.regeneration, {
        availability: "eligible",
        target: {
          expectedAssistantMessageId: "assistant-1",
          humanMessageId: "human-1",
        },
      });
    });
    assert.equal(
      queryClient.getQueryState(
        queryKeys.threadMessages("http://api.test", "thread-1"),
      )?.isInvalidated,
      true,
    );
    assert.equal(
      queryClient.getQueryState(
        queryKeys.documentChatAnchors("http://api.test", "document-1"),
      )?.isInvalidated,
      true,
    );
    assert.equal(eventRequests, 1);
    view.unmount();
  } finally {
    globalThis.fetch = originalFetch;
    queryClient.clear();
  }
});

test("rejects a connection whose first event is not the required snapshot", async () => {
  const queryClient = new QueryClient();
  const projections: ThreadLiveProjection[] = [];
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async () =>
    sse([
      {
        type: "thread.messages.changed",
        snapshot: snapshot(),
      },
    ]);

  try {
    const view = renderLiveState(queryClient, (projection) => {
      projections.push(projection);
    });
    await waitFor(() => {
      assert.match(
        projections.at(-1)?.connectionError?.message ?? "",
        /begin with a snapshot/,
      );
    });
    assert.equal(projections.at(-1)?.hasSnapshot, false);
    view.unmount();
  } finally {
    globalThis.fetch = originalFetch;
    queryClient.clear();
  }
});

test("route replacement and Strict Mode leave only the current subscription live", async () => {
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
      type: "thread.run.snapshot",
      snapshot: snapshot({ threadId }),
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
