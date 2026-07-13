import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import {
  createElement,
  useEffect,
  useState,
  type ComponentProps,
  type ComponentType,
  type ReactNode,
} from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { SearchParamsContext } from "next/dist/shared/lib/hooks-client-context.shared-runtime";
import { act, render, waitFor } from "@testing-library/react";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";

import { jsonResponse } from "@/lib/test-fetch";
import { queryKeys } from "@/lib/query-keys";
import type { ChatRunContext } from "@/lib/chat-scope";
import type { ChatThread, Message } from "@/lib/chat-types";
import { installWorkspaceQueryFixture } from "@/test/workspace-query-fixture";
import { WorkspaceScopeProvider } from "@/sections/workspace/workspace-scope";
import { WorkspaceNavigationProvider } from "@/sections/workspace/workspace-navigation";
import { useChatActions, type ChatActions } from "./use-chat-actions";

const apiUrl = "http://api.test";
const threadId = "thread-1";
const now = "2026-07-13T12:00:00.000Z";

type NuqsProps = Omit<ComponentProps<typeof NuqsTestingAdapter>, "children"> & {
  children?: ReactNode;
};
const OptionalChildrenNuqsTestingAdapter =
  NuqsTestingAdapter as ComponentType<NuqsProps>;

const context: ChatRunContext = {
  agentApiKey: null,
  agentBaseUrl: null,
  agentModel: null,
  agentProvider: null,
  agentReasoningEffort: null,
  currentPdfDocumentId: null,
  currentPdfName: null,
  currentPdfPage: null,
  project_id: "project-1",
  selection: null,
};

function contextWithSelection(documentId: string): ChatRunContext {
  return {
    ...context,
    currentPdfDocumentId: documentId,
    currentPdfName: "Paper.pdf",
    currentPdfPage: {
      document_id: documentId,
      page_index: 0,
      page_number: 1,
    },
    selection: {
      document_id: documentId,
      pages: [{ page_index: 0, rects: [] }],
      sentence_indices: null,
      source_offsets: null,
      text: "Selected text",
    },
  };
}

function human(id: string, text: string): Message {
  return { id, role: "user", parts: [{ type: "text", text }] };
}

function assistant(id: string, text: string): Message {
  return {
    id,
    role: "assistant",
    parts: [{ type: "text", text, state: "done" }],
  };
}

function threadFixture(): ChatThread {
  return {
    created_at: now,
    id: threadId,
    preview: "Question",
    project_id: "project-1",
    title: "Question",
    updated_at: now,
    workspaceState: {
      activeDocumentId: null,
      openDocumentIds: [],
      pageByDocumentId: {},
      schemaVersion: 1,
    },
  };
}

function liveEventStream(initialSnapshot: Record<string, unknown>) {
  const encoder = new TextEncoder();
  let controller!: ReadableStreamDefaultController<Uint8Array>;
  const response = new Response(
    new ReadableStream<Uint8Array>({
      start(nextController) {
        controller = nextController;
        nextController.enqueue(
          encoder.encode(
            `data: ${JSON.stringify({
              type: "thread.run.snapshot",
              snapshot: initialSnapshot,
            })}\n\n`,
          ),
        );
      },
    }),
    { headers: { "content-type": "text/event-stream" } },
  );
  return {
    emit(type: string, snapshot: Record<string, unknown>) {
      controller.enqueue(
        encoder.encode(`data: ${JSON.stringify({ type, snapshot })}\n\n`),
      );
    },
    response,
  };
}

function snapshot(
  status: "cancelled" | "failed" | "idle" | "running",
  overrides: Record<string, unknown> = {},
) {
  return {
    assistant: null,
    error: null,
    regeneration: {
      availability: status === "running" ? "unavailable" : "ineligible",
    },
    status,
    threadId,
    ...overrides,
  };
}

function createHarness(initialMessages: Message[]) {
  const queryClient = new QueryClient({
    defaultOptions: {
      mutations: { retry: false },
      queries: { retry: false, staleTime: Infinity },
    },
  });
  const thread = threadFixture();
  installWorkspaceQueryFixture(queryClient, {
    activeProjectId: "project-1",
    apiUrl,
    projectDocuments: [],
    projects: [{ id: "project-1", name: "Project 1" }],
    threads: [thread],
  });
  queryClient.setQueryData(queryKeys.chatThread(apiUrl, threadId), thread);
  queryClient.setQueryData(
    queryKeys.threadMessages(apiUrl, threadId),
    initialMessages,
  );
  const latest: { current: ChatActions | null } = { current: null };
  const searchParams = new URLSearchParams({
    apiUrl,
    projectId: "project-1",
    threadId,
  });

  function Probe() {
    const actions = useChatActions({
      apiUrl,
      projectId: "project-1",
      threadId,
    });
    useEffect(() => {
      latest.current = actions;
    }, [actions]);
    return null;
  }

  function Harness() {
    const [params, setParams] = useState(searchParams);
    return createElement(
      OptionalChildrenNuqsTestingAdapter,
      {
        hasMemory: true,
        searchParams: params,
        onUrlUpdate: (event) =>
          setParams(new URLSearchParams(event.searchParams)),
      },
      createElement(
        QueryClientProvider,
        { client: queryClient },
        createElement(
          SearchParamsContext.Provider,
          { value: params },
          createElement(
            WorkspaceScopeProvider,
            null,
            createElement(
              WorkspaceNavigationProvider,
              null,
              createElement(Probe),
            ),
          ),
        ),
      ),
    );
  }

  const view = render(createElement(Harness));
  return {
    get actions() {
      assert.ok(latest.current);
      return latest.current;
    },
    queryClient,
    unmount: view.unmount,
  };
}

test("204 Stop keeps conflicts gated until the terminal snapshot, then regenerate is eligible", async () => {
  const live = liveEventStream(
    snapshot("running", {
      assistant: {
        id: "assistant-live",
        metadata: {},
        parts: [{ type: "text", text: "partial" }],
      },
    }),
  );
  const originalFetch = globalThis.fetch;
  let stopCalls = 0;
  let regenerateCalls = 0;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    if (url.pathname.endsWith("/events")) return live.response;
    if (request.method === "DELETE" && url.pathname.endsWith("/runs/current")) {
      stopCalls += 1;
      return new Response(null, { status: 204 });
    }
    if (request.method === "POST" && url.pathname.endsWith("/regenerate")) {
      regenerateCalls += 1;
      return jsonResponse(
        { humanMessageId: "human-1", threadId },
        { status: 202 },
      );
    }
    if (request.method === "GET" && url.pathname.endsWith("/messages")) {
      return jsonResponse([]);
    }
    return new Response("Unexpected request", { status: 500 });
  };
  const harness = createHarness([human("human-1", "Question")]);

  try {
    await waitFor(() => assert.equal(harness.actions.canStop, true));
    await act(async () => {
      assert.equal(await harness.actions.stop(), true);
    });
    assert.equal(stopCalls, 1);
    assert.equal(harness.actions.isStopping, true);
    assert.equal(harness.actions.isBusy, true);
    assert.equal(await harness.actions.stop(), false);

    act(() => {
      live.emit(
        "thread.run.cancelled",
        snapshot("cancelled", {
          assistant: {
            id: "assistant-live",
            metadata: {},
            parts: [{ type: "text", text: "partial" }],
          },
          regeneration: {
            availability: "eligible",
            target: {
              expectedAssistantMessageId: null,
              humanMessageId: "human-1",
            },
          },
        }),
      );
    });
    await waitFor(() => {
      assert.equal(harness.actions.isStopping, false);
      assert.equal(harness.actions.isBusy, false);
    });

    await act(async () => {
      assert.equal(
        await harness.actions.regenerate(
          {
            expectedAssistantMessageId: null,
            humanMessageId: "human-1",
          },
          { agentReasoningEffort: "default" },
        ),
        true,
      );
    });
    assert.equal(regenerateCalls, 1);
  } finally {
    harness.unmount();
    globalThis.fetch = originalFetch;
    harness.queryClient.clear();
  }
});

test("terminal completion wins even when it arrives before the Stop command settles", async () => {
  const live = liveEventStream(snapshot("running"));
  const originalFetch = globalThis.fetch;
  let resolveStop!: (response: Response) => void;
  const stopResponse = new Promise<Response>((resolve) => {
    resolveStop = resolve;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    if (url.pathname.endsWith("/events")) return live.response;
    if (request.method === "DELETE" && url.pathname.endsWith("/runs/current")) {
      return stopResponse;
    }
    return new Response("Unexpected request", { status: 500 });
  };
  const harness = createHarness([human("human-1", "Question")]);

  try {
    await waitFor(() => assert.equal(harness.actions.canStop, true));
    let stop!: Promise<boolean>;
    act(() => {
      stop = harness.actions.stop();
    });
    await waitFor(() => assert.equal(harness.actions.isStopping, true));
    act(() => live.emit("thread.messages.changed", snapshot("idle")));
    await waitFor(() => {
      assert.equal(harness.actions.isRunning, false);
      assert.equal(harness.actions.isStopping, false);
    });
    await act(async () => {
      resolveStop(new Response(null, { status: 204 }));
      assert.equal(await stop, true);
    });
    assert.equal(harness.actions.isStopping, false);
  } finally {
    harness.unmount();
    globalThis.fetch = originalFetch;
    harness.queryClient.clear();
  }
});

test("ambiguous submit reconciles once by exact human id and never replays", async () => {
  const live = liveEventStream(snapshot("idle"));
  const originalFetch = globalThis.fetch;
  let startCalls = 0;
  let messageReads = 0;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    if (url.pathname.endsWith("/events")) return live.response;
    if (request.method === "POST" && url.pathname.endsWith("/runs")) {
      startCalls += 1;
      throw new TypeError("connection lost");
    }
    if (request.method === "GET" && url.pathname.endsWith("/messages")) {
      messageReads += 1;
      return jsonResponse([
        {
          content: "Question",
          created_at: now,
          id: "human-stable",
          metadata_json: null,
          role: "human",
          thread_id: threadId,
          updated_at: now,
        },
      ]);
    }
    return new Response("Unexpected request", { status: 500 });
  };
  const harness = createHarness([]);

  try {
    await waitFor(() => assert.equal(harness.actions.isBusy, false));
    let settlement!: Awaited<ReturnType<ChatActions["submit"]>>;
    await act(async () => {
      settlement = await harness.actions.submit(
        human("human-stable", "Question"),
        context,
      );
    });
    assert.equal(settlement.kind, "admitted");
    assert.equal(settlement.error, null);
    assert.equal(startCalls, 1);
    assert.equal(messageReads, 1);
    assert.deepEqual(
      harness.queryClient
        .getQueryData<Message[]>(queryKeys.threadMessages(apiUrl, threadId))
        ?.map((message) => message.id),
      ["human-stable"],
    );
  } finally {
    harness.unmount();
    globalThis.fetch = originalFetch;
    harness.queryClient.clear();
  }
});

test("500 submit with the exact canonical human reconciles once and refreshes selection anchors", async (t) => {
  const live = liveEventStream(snapshot("idle"));
  const originalFetch = globalThis.fetch;
  const anchorKey = queryKeys.documentChatAnchors(apiUrl, "document-1");
  let startCalls = 0;
  let messageReads = 0;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    if (url.pathname.endsWith("/events")) return live.response;
    if (request.method === "POST" && url.pathname.endsWith("/runs")) {
      startCalls += 1;
      return jsonResponse(
        { detail: "upstream response lost" },
        { status: 500 },
      );
    }
    if (request.method === "GET" && url.pathname.endsWith("/messages")) {
      messageReads += 1;
      return jsonResponse([
        {
          content: "Question",
          created_at: now,
          id: "human-stable",
          metadata_json: {
            selection: contextWithSelection("document-1").selection,
          },
          role: "human",
          thread_id: threadId,
          updated_at: now,
        },
      ]);
    }
    return new Response("Unexpected request", { status: 500 });
  };
  const harness = createHarness([]);
  harness.queryClient.setQueryData(anchorKey, []);
  t.mock.method(console, "error", () => undefined);

  try {
    await waitFor(() => assert.equal(harness.actions.isBusy, false));
    let settlement!: Awaited<ReturnType<ChatActions["submit"]>>;
    await act(async () => {
      settlement = await harness.actions.submit(
        human("human-stable", "Question"),
        contextWithSelection("document-1"),
      );
    });
    assert.equal(settlement.kind, "admitted");
    assert.equal(settlement.error, null);
    assert.equal(startCalls, 1);
    assert.equal(messageReads, 1);
    assert.equal(
      harness.queryClient.getQueryState(anchorKey)?.isInvalidated,
      true,
    );
  } finally {
    harness.unmount();
    globalThis.fetch = originalFetch;
    harness.queryClient.clear();
  }
});

test("definitive pre-admission rejection is classified without reconciliation", async (t) => {
  const live = liveEventStream(snapshot("idle"));
  const originalFetch = globalThis.fetch;
  let messageReads = 0;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    if (url.pathname.endsWith("/events")) return live.response;
    if (request.method === "POST" && url.pathname.endsWith("/runs")) {
      return jsonResponse(
        { detail: "invalid request" },
        { status: 422, statusText: "Unprocessable Content" },
      );
    }
    if (request.method === "GET" && url.pathname.endsWith("/messages")) {
      messageReads += 1;
      return jsonResponse([]);
    }
    return new Response("Unexpected request", { status: 500 });
  };
  const harness = createHarness([]);
  t.mock.method(console, "error", () => undefined);

  try {
    await waitFor(() => assert.equal(harness.actions.isBusy, false));
    let settlement!: Awaited<ReturnType<ChatActions["submit"]>>;
    await act(async () => {
      settlement = await harness.actions.submit(
        human("human-rejected", "Question"),
        context,
      );
    });
    assert.equal(settlement.kind, "definitive-rejection");
    assert.equal(messageReads, 0);
  } finally {
    harness.unmount();
    globalThis.fetch = originalFetch;
    harness.queryClient.clear();
  }
});

for (const selectionMutation of [
  {
    kind: "replace",
    selection: contextWithSelection("document-new").selection!,
  },
  { kind: "clear" },
] as const) {
  test(`successful edit ${selectionMutation.kind} refreshes anchors only after canonical messages change`, async () => {
    const live = liveEventStream(snapshot("idle"));
    const originalFetch = globalThis.fetch;
    const oldAnchorKey = queryKeys.documentChatAnchors(apiUrl, "document-old");
    const newAnchorKey = queryKeys.documentChatAnchors(apiUrl, "document-new");
    let editCalls = 0;
    globalThis.fetch = async (input, init) => {
      const request =
        input instanceof Request ? input : new Request(input, init);
      const url = new URL(request.url);
      if (url.pathname.endsWith("/events")) return live.response;
      if (request.method === "POST" && url.pathname.endsWith("/edit")) {
        editCalls += 1;
        return jsonResponse(
          { humanMessageId: "human-1", threadId },
          { status: 202 },
        );
      }
      if (request.method === "GET" && url.pathname.endsWith("/messages")) {
        return jsonResponse([]);
      }
      return new Response("Unexpected request", { status: 500 });
    };
    const existingHuman: Message = {
      ...human("human-1", "Question"),
      metadata: {
        selection: contextWithSelection("document-old").selection!,
      },
    };
    const harness = createHarness([
      existingHuman,
      assistant("assistant-1", "Answer"),
    ]);
    harness.queryClient.setQueryData(oldAnchorKey, []);
    harness.queryClient.setQueryData(newAnchorKey, []);

    try {
      await waitFor(() => assert.equal(harness.actions.isBusy, false));
      await act(async () => {
        assert.equal(
          await harness.actions.edit("human-1", "Edited question", context, {
            selectionMutation,
          }),
          true,
        );
      });
      assert.equal(editCalls, 1);
      assert.equal(
        harness.queryClient.getQueryState(oldAnchorKey)?.isInvalidated,
        false,
      );
      assert.equal(
        harness.queryClient.getQueryState(newAnchorKey)?.isInvalidated,
        false,
      );

      act(() => live.emit("thread.messages.changed", snapshot("idle")));
      await waitFor(() => {
        assert.equal(
          harness.queryClient.getQueryState(oldAnchorKey)?.isInvalidated,
          true,
        );
        assert.equal(
          harness.queryClient.getQueryState(newAnchorKey)?.isInvalidated,
          true,
        );
      });
    } finally {
      harness.unmount();
      globalThis.fetch = originalFetch;
      harness.queryClient.clear();
    }
  });
}

test("fork accepts canonical assistants only", async () => {
  const live = liveEventStream(snapshot("idle"));
  const originalFetch = globalThis.fetch;
  let forkCalls = 0;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    if (url.pathname.endsWith("/events")) return live.response;
    if (request.method === "POST" && url.pathname.endsWith("/fork")) {
      forkCalls += 1;
      return jsonResponse({ ...threadFixture(), id: "thread-fork" });
    }
    return new Response("Unexpected request", { status: 500 });
  };
  const harness = createHarness([
    human("human-1", "Question"),
    assistant("assistant-1", "Answer"),
  ]);

  try {
    await waitFor(() => assert.equal(harness.actions.isBusy, false));
    assert.equal(await harness.actions.fork("assistant-live"), false);
    await act(async () => {
      assert.equal(await harness.actions.fork("assistant-1"), true);
    });
    assert.equal(forkCalls, 1);
  } finally {
    harness.unmount();
    globalThis.fetch = originalFetch;
    harness.queryClient.clear();
  }
});
