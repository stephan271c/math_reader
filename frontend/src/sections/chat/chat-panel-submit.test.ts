import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import {
  createElement,
  useState,
  type ComponentProps,
  type ComponentType,
  type ReactNode,
} from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { SearchParamsContext } from "next/dist/shared/lib/hooks-client-context.shared-runtime";
import { act, render, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import NextImage from "next/image";

import type { ChatThread } from "@/lib/chat-types";
import { queryKeys } from "@/lib/query-keys";
import { jsonResponse } from "@/lib/test-fetch";
import { installWorkspaceQueryFixture } from "@/test/workspace-query-fixture";
import { SelectionProvider } from "@/providers/selection";
import { PdfCurrentContext } from "@/sections/pdf-viewer/pdf-current-context";
import { PdfViewerHighlightContext } from "@/sections/pdf-viewer/pdf-viewer-highlight-context";
import { WorkspaceScopeProvider } from "@/sections/workspace/workspace-scope";
import { WorkspaceNavigationProvider } from "@/sections/workspace/workspace-navigation";
import { ChatPanel } from "./chat-panel";

const apiUrl = "http://api.test";
const threadId = "thread-1";
const now = "2026-07-13T12:00:00.000Z";

type NuqsProps = Omit<ComponentProps<typeof NuqsTestingAdapter>, "children"> & {
  children?: ReactNode;
};
const OptionalChildrenNuqsTestingAdapter =
  NuqsTestingAdapter as ComponentType<NuqsProps>;

function installNextImageTestDouble() {
  const imageModule = NextImage as unknown as {
    $$typeof?: symbol;
    render?: (props: Record<string, unknown>) => ReactNode;
  };
  imageModule.$$typeof = Symbol.for("react.forward_ref");
  imageModule.render = (props) => {
    const { priority: _priority, ...imageProps } = props;
    return createElement("img", imageProps);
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

function idleEvents(): Response {
  const event = {
    type: "thread.run.status",
    activity: "idle",
    activeRunId: null,
    error: null,
    regeneration: { availability: "ineligible" },
    threadId,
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
}

function createDeferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((resolvePromise) => {
    resolve = resolvePromise;
  });
  return { promise, resolve };
}

function renderPanel(initialThreadId: string | null = threadId) {
  installNextImageTestDouble();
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
  if (initialThreadId) {
    queryClient.setQueryData(
      queryKeys.chatThread(apiUrl, initialThreadId),
      thread,
    );
    queryClient.setQueryData(
      queryKeys.threadMessages(apiUrl, initialThreadId),
      [],
    );
  }
  const initialParams = new URLSearchParams({
    apiUrl,
    projectId: "project-1",
  });
  if (initialThreadId) initialParams.set("threadId", initialThreadId);

  function Harness() {
    const [params, setParams] = useState(initialParams);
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
              createElement(
                PdfCurrentContext.Provider,
                {
                  value: {
                    getCurrentPdfContext: () => ({
                      currentPdfDocumentId: null,
                      currentPdfName: null,
                      currentPdfPage: null,
                    }),
                  },
                },
                createElement(
                  PdfViewerHighlightContext.Provider,
                  {
                    value: {
                      clearDocumentHighlights: () => true,
                      highlightBackendDocumentRegions: async () => true,
                      reserveDocumentHighlightFocus: () => ({
                        isCurrent: () => true,
                      }),
                    },
                  },
                  createElement(
                    SelectionProvider,
                    null,
                    createElement(ChatPanel),
                  ),
                ),
              ),
            ),
          ),
        ),
      ),
    );
  }

  const view = render(createElement(Harness));
  return { queryClient, view };
}

test("accepted atomic submit clears the captured draft and does not restore it", async () => {
  const originalFetch = globalThis.fetch;
  let starts = 0;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    if (url.pathname.endsWith("/events")) return idleEvents();
    if (request.method === "POST" && url.pathname.endsWith("/runs")) {
      starts += 1;
      const body = (await request.clone().json()) as { message_id: string };
      return jsonResponse(
        { humanMessageId: body.message_id, threadId },
        { status: 202 },
      );
    }
    if (request.method === "GET" && url.pathname.endsWith("/messages")) {
      return jsonResponse([]);
    }
    return new Response("Unexpected request", { status: 500 });
  };
  const { queryClient, view } = renderPanel();
  const user = userEvent.setup();

  try {
    const composer = view.getByPlaceholderText("Ask about the open PDFs...");
    await waitFor(() =>
      assert.equal(
        view.getByRole("button", { name: "Send" }).hasAttribute("disabled"),
        true,
      ),
    );
    await user.type(composer, "Accepted prompt");
    await waitFor(() =>
      assert.equal(
        view.getByRole("button", { name: "Send" }).hasAttribute("disabled"),
        false,
      ),
    );
    await user.click(view.getByRole("button", { name: "Send" }));
    await waitFor(() => assert.equal(starts, 1));
    assert.equal((composer as HTMLTextAreaElement).value, "");
  } finally {
    view.unmount();
    queryClient.clear();
    globalThis.fetch = originalFetch;
  }
});

test("definitive rejection restores only the unchanged captured draft", async (t) => {
  const originalFetch = globalThis.fetch;
  const startResponse = createDeferred<Response>();
  t.mock.method(console, "error", () => undefined);
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    if (url.pathname.endsWith("/events")) return idleEvents();
    if (request.method === "POST" && url.pathname.endsWith("/runs")) {
      return startResponse.promise;
    }
    return new Response("Unexpected request", { status: 500 });
  };
  const { queryClient, view } = renderPanel();
  const user = userEvent.setup();

  try {
    const composer = view.getByPlaceholderText(
      "Ask about the open PDFs...",
    ) as HTMLTextAreaElement;
    await user.type(composer, "  Restore me  ");
    await user.click(view.getByRole("button", { name: "Send" }));
    assert.equal(composer.value, "");
    await act(async () => {
      startResponse.resolve(
        jsonResponse(
          { detail: "invalid" },
          { status: 422, statusText: "Unprocessable Content" },
        ),
      );
      await startResponse.promise;
    });
    await waitFor(() => assert.equal(composer.value, "  Restore me  "));
  } finally {
    view.unmount();
    queryClient.clear();
    globalThis.fetch = originalFetch;
  }
});

test("definitive thread-create rejection restores the captured new-chat draft", async (t) => {
  const originalFetch = globalThis.fetch;
  let ensureCalls = 0;
  t.mock.method(console, "error", () => undefined);
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    if (request.method === "PUT") {
      ensureCalls += 1;
      return jsonResponse(
        { detail: "invalid workspace" },
        { status: 422, statusText: "Unprocessable Content" },
      );
    }
    return new Response("Unexpected request", { status: 500 });
  };
  const { queryClient, view } = renderPanel(null);
  const user = userEvent.setup();

  try {
    const composer = view.getByPlaceholderText(
      "Ask about the open PDFs...",
    ) as HTMLTextAreaElement;
    await user.type(composer, "Restore new chat");
    await user.click(view.getByRole("button", { name: "Send" }));
    await waitFor(() => assert.equal(composer.value, "Restore new chat"));
    assert.equal(ensureCalls, 1);
  } finally {
    view.unmount();
    queryClient.clear();
    globalThis.fetch = originalFetch;
  }
});

test("unresolved thread-create transport failure leaves the captured draft cleared", async (t) => {
  const originalFetch = globalThis.fetch;
  let ensureCalls = 0;
  t.mock.method(console, "error", () => undefined);
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    if (request.method === "PUT") {
      ensureCalls += 1;
      throw new TypeError("offline");
    }
    return new Response("Unexpected request", { status: 500 });
  };
  const { queryClient, view } = renderPanel(null);
  const user = userEvent.setup();

  try {
    const composer = view.getByPlaceholderText(
      "Ask about the open PDFs...",
    ) as HTMLTextAreaElement;
    await user.type(composer, "Do not restore");
    await user.click(view.getByRole("button", { name: "Send" }));
    await waitFor(() => assert.equal(ensureCalls, 1));
    assert.equal(composer.value, "");
  } finally {
    view.unmount();
    queryClient.clear();
    globalThis.fetch = originalFetch;
  }
});

test("a replacement draft wins over late definitive rejection", async (t) => {
  const originalFetch = globalThis.fetch;
  const startResponse = createDeferred<Response>();
  t.mock.method(console, "error", () => undefined);
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    if (url.pathname.endsWith("/events")) return idleEvents();
    if (request.method === "POST" && url.pathname.endsWith("/runs")) {
      return startResponse.promise;
    }
    return new Response("Unexpected request", { status: 500 });
  };
  const { queryClient, view } = renderPanel();
  const user = userEvent.setup();

  try {
    const composer = view.getByPlaceholderText(
      "Ask about the open PDFs...",
    ) as HTMLTextAreaElement;
    await user.type(composer, "Old draft");
    await user.click(view.getByRole("button", { name: "Send" }));
    await user.type(composer, "Replacement draft");
    await act(async () => {
      startResponse.resolve(
        jsonResponse(
          { detail: "invalid" },
          { status: 422, statusText: "Unprocessable Content" },
        ),
      );
      await startResponse.promise;
    });
    await waitFor(() => assert.equal(composer.value, "Replacement draft"));
  } finally {
    view.unmount();
    queryClient.clear();
    globalThis.fetch = originalFetch;
  }
});

test("503 without the exact canonical human reconciles once without a second command or draft restoration", async (t) => {
  const originalFetch = globalThis.fetch;
  let starts = 0;
  let messageReads = 0;
  t.mock.method(console, "error", () => undefined);
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    if (url.pathname.endsWith("/events")) return idleEvents();
    if (request.method === "POST" && url.pathname.endsWith("/runs")) {
      starts += 1;
      return jsonResponse({ detail: "service unavailable" }, { status: 503 });
    }
    if (request.method === "GET" && url.pathname.endsWith("/messages")) {
      messageReads += 1;
      return jsonResponse([]);
    }
    return new Response("Unexpected request", { status: 500 });
  };
  const { queryClient, view } = renderPanel();
  const user = userEvent.setup();

  try {
    const composer = view.getByPlaceholderText(
      "Ask about the open PDFs...",
    ) as HTMLTextAreaElement;
    await user.type(composer, "Ambiguous prompt");
    await user.click(view.getByRole("button", { name: "Send" }));
    await waitFor(() => assert.equal(messageReads, 1));
    assert.equal(starts, 1);
    assert.equal(composer.value, "");
  } finally {
    view.unmount();
    queryClient.clear();
    globalThis.fetch = originalFetch;
  }
});

test("live assistant citation context loads its statement catalog without entering canonical messages", async () => {
  const originalFetch = globalThis.fetch;
  let catalogReads = 0;
  const liveEvents = [
    {
      type: "thread.run.status",
      activity: "idle",
      activeRunId: null,
      regeneration: { availability: "ineligible" },
      threadId,
    },
    {
      type: "thread.run.started",
      threadId,
      runId: "run-live",
      assistantId: "assistant-live",
    },
    {
      type: "thread.run.chunk",
      threadId,
      runId: "run-live",
      chunk: {
        type: "start",
        messageId: "assistant-live",
        messageMetadata: {
          backend_message_id: "assistant-live",
          citation_context: { current_pdf_document_id: "document-live" },
        },
      },
    },
    {
      type: "thread.run.chunk",
      threadId,
      runId: "run-live",
      chunk: { type: "text-start", id: "text-live" },
    },
    {
      type: "thread.run.chunk",
      threadId,
      runId: "run-live",
      chunk: { type: "text-delta", id: "text-live", delta: "Partial answer" },
    },
  ];
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    if (url.pathname.endsWith("/events")) {
      return new Response(
        new ReadableStream<Uint8Array>({
          start(controller) {
            controller.enqueue(
              new TextEncoder().encode(
                liveEvents
                  .map((event) => `data: ${JSON.stringify(event)}\n\n`)
                  .join(""),
              ),
            );
          },
        }),
        { headers: { "content-type": "text/event-stream" } },
      );
    }
    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/documents/document-live/statement-catalog"
    ) {
      catalogReads += 1;
      return jsonResponse([]);
    }
    return new Response("Unexpected request", { status: 500 });
  };
  const { queryClient, view } = renderPanel();

  try {
    await waitFor(() => assert.equal(catalogReads, 1));
    assert.deepEqual(
      queryClient.getQueryData(queryKeys.threadMessages(apiUrl, threadId)),
      [],
    );
  } finally {
    view.unmount();
    queryClient.clear();
    globalThis.fetch = originalFetch;
  }
});
