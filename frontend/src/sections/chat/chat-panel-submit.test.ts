import "@/test/dom-test-setup";

import { register } from "node:module";
import test from "node:test";
import assert from "node:assert/strict";
import { createElement, useEffect, useState, type ReactNode } from "react";
import { act, render, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClientProvider, type QueryClient } from "@tanstack/react-query";
import { SearchParamsContext } from "next/dist/shared/lib/hooks-client-context.shared-runtime";
import NextImage from "next/image";
import { NuqsTestingAdapter, type UrlUpdateEvent } from "nuqs/adapters/testing";
import { toast, type ToastT } from "sonner";

import type { DocumentChatAnchorCreate, DocumentRead } from "@/lib/backend-api";
import { createPendingSelection, type PendingSelection } from "@/lib/chat-scope";
import type { Message } from "@/lib/chat-types";
import type { InitialWorkspaceData } from "@/lib/initial-workspace-data";
import { queryKeys } from "@/lib/query-keys";
import { useWorkspaceStateStore } from "@/lib/workspace-state-store";
import { PdfViewerActionsContext } from "@/providers/PdfViewer";
import type { PdfViewerActionsContextValue } from "@/providers/pdf-viewer/types";
import { useProjectWorkspaceSync } from "@/providers/Project";
import { StreamProvider } from "@/providers/Stream";
import {
  apiUrl,
  createDeferred,
  createQueryClient,
  defaultFetchResponse,
  finishedUiStream,
  initialWorkspaceData,
  installFetchMock,
  pdfViewerActions,
  threadFixture,
} from "@/providers/chat-runtime-test-utils";

const cssLoaderSource = `
export async function load(url, context, nextLoad) {
  if (url.endsWith(".css")) {
    return {
      format: "module",
      shortCircuit: true,
      source: "export default {};"
    };
  }

  return nextLoad(url, context);
}
`;

register(
  `data:text/javascript,${encodeURIComponent(cssLoaderSource)}`,
  import.meta.url,
);

function WorkspaceSyncProbe() {
  useProjectWorkspaceSync();
  return null;
}

function ChatPanelHarness({
  children,
  initialData,
  initialSearchParams,
  onUrlUpdate = () => {},
  pdfActions = pdfViewerActions,
  queryClient,
}: {
  children: ReactNode;
  initialData: InitialWorkspaceData;
  initialSearchParams: string;
  onUrlUpdate?: (event: UrlUpdateEvent) => void;
  pdfActions?: PdfViewerActionsContextValue;
  queryClient: QueryClient;
}) {
  const [searchParams, setSearchParams] = useState(
    () => new URLSearchParams(initialSearchParams),
  );

  useEffect(
    () => () => {
      queryClient.clear();
    },
    [queryClient],
  );

  return createElement(NuqsTestingAdapter, {
    children: createElement(QueryClientProvider, {
      children: createElement(SearchParamsContext.Provider, {
        children: createElement(
          TestFragment,
          null,
          createElement(WorkspaceSyncProbe),
          createElement(PdfViewerActionsContext.Provider, {
            children: createElement(StreamProvider, { children }),
            value: pdfActions,
          }),
        ),
        value: searchParams,
      }),
      client: queryClient,
    }),
    hasMemory: true,
    onUrlUpdate: (event) => {
      setSearchParams(new URLSearchParams(event.searchParams));
      onUrlUpdate(event);
    },
    searchParams,
  });
}

function TestFragment({ children }: { children: ReactNode }) {
  return createElement("div", null, children);
}

function installNextImageTestDouble() {
  const imageModule = NextImage as unknown as {
    $$typeof?: symbol;
    render?: (
      props: {
        alt: string;
        className?: string;
        height: number;
        priority?: boolean;
        src: string;
        width: number;
      },
    ) => ReactNode;
  };
  imageModule.$$typeof = Symbol.for("react.forward_ref");
  imageModule.render = function TestImage(props: {
      alt: string;
      className?: string;
      height: number;
      priority?: boolean;
      src: string;
      width: number;
    }) {
    const { priority: _priority, ...imageProps } = props;
    return createElement("img", imageProps);
  };
}

function documentFixture(id: string): DocumentRead {
  return {
    checksum_sha256: `${id}-checksum`,
    created_at: "2026-01-01T00:00:00.000Z",
    file_size: 1,
    id,
    original_filename: `${id}.pdf`,
    project_ids: ["project-1"],
    status: "indexed",
    title: `${id}.pdf`,
    updated_at: "2026-01-01T00:00:00.000Z",
  };
}

function renderChatPanel({
  initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-1", "project-1"),
  ]),
  initialSearchParams = new URLSearchParams({
    apiUrl,
    assistantId: "assistant-1",
    projectId: "project-1",
    threadId: "thread-1",
  }).toString(),
  pdfActions = pdfViewerActions,
  pendingSelection = null,
  queryClient = createQueryClient(initialData),
}: {
  initialData?: InitialWorkspaceData;
  initialSearchParams?: string;
  pdfActions?: PdfViewerActionsContextValue;
  pendingSelection?: PendingSelection | null;
  queryClient?: QueryClient;
} = {}) {
  useWorkspaceStateStore.setState({ pendingSelection });

  return {
    queryClient,
    view: render(
      createElement(ChatPanelHarness, {
        children: createElement(LazyChatPanel),
        initialData,
        initialSearchParams,
        pdfActions,
        queryClient,
      }),
    ),
  };
}

function LazyChatPanel() {
  const [component, setComponent] = useState<ReactNode>(null);

  useEffect(() => {
    let mounted = true;
    void import("@/sections/chat/chat-panel").then(({ ChatPanel }) => {
      if (mounted) {
        setComponent(createElement(ChatPanel));
      }
    });
    return () => {
      mounted = false;
    };
  }, []);

  return component;
}

function pendingSelectionFixture(): PendingSelection {
  return createPendingSelection({
    identity: {
      type: "backend",
      backendDocumentId: "doc-1",
      viewerDocumentId: "viewer-doc-1",
    },
    document_title: "Paper One.pdf",
    pages: [
      {
        page_index: 0,
        rects: [{ x0: 0.1, y0: 0.2, x1: 0.3, y1: 0.4 }],
      },
    ],
    sentence_indices: [2, 3],
    source_offsets: { start: 10, end: 42 },
    text: "Selected theorem text",
  });
}

function lastToast(): ToastT {
  const toastEntry = toast.getToasts().at(-1);
  assert.ok(toastEntry);
  assert.equal("dismiss" in toastEntry, false);
  return toastEntry;
}

function requireDocumentChatAnchorCreate(
  anchorBody: DocumentChatAnchorCreate | null,
): DocumentChatAnchorCreate {
  assert.ok(anchorBody);
  return anchorBody;
}

test("ChatPanel does not submit a whitespace-only draft", async (t) => {
  installNextImageTestDouble();
  let streamPostCount = 0;

  installFetchMock(t, (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-1/runs/stream"
    ) {
      streamPostCount += 1;
      return finishedUiStream();
    }
    const defaultResponse = defaultFetchResponse(request);
    if (defaultResponse) {
      return defaultResponse;
    }
    return new Response("Unexpected request", { status: 500 });
  });

  const { view } = renderChatPanel();
  const user = userEvent.setup();

  const input = await view.findByPlaceholderText("Ask about the open PDFs...");
  const sendButton = view.getByRole("button", { name: "Send" });
  await user.type(input, "   ");

  assert.equal(sendButton.hasAttribute("disabled"), true);

  await user.keyboard("[Enter]");
  await new Promise((resolve) => setTimeout(resolve, 20));

  assert.equal(streamPostCount, 0);
});

test("ChatPanel blocks a second submit while the stream is loading", async (t) => {
  installNextImageTestDouble();
  const streamResponse = createDeferred<Response>();
  const postedBodies: unknown[] = [];

  installFetchMock(t, async (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-1/runs/stream"
    ) {
      postedBodies.push(await request.clone().json());
      return streamResponse.promise;
    }
    const defaultResponse = defaultFetchResponse(request);
    if (defaultResponse) {
      return defaultResponse;
    }
    return new Response("Unexpected request", { status: 500 });
  });

  const { view } = renderChatPanel();
  const user = userEvent.setup();
  const input = await view.findByPlaceholderText("Ask about the open PDFs...");

  await user.type(input, "First prompt");
  await user.click(view.getByRole("button", { name: "Send" }));

  await waitFor(() => {
    assert.equal(postedBodies.length, 1);
    assert.ok(view.getByRole("button", { name: "Cancel" }));
  });

  await user.type(input, "Second prompt");
  await user.keyboard("[Enter]");
  await new Promise((resolve) => setTimeout(resolve, 20));

  assert.equal(postedBodies.length, 1);

  await act(async () => {
    streamResponse.resolve(finishedUiStream("assistant-done"));
    await streamResponse.promise;
  });
});

test("ChatPanel shows the missing project error without submitting", async (t) => {
  installNextImageTestDouble();
  const toastCount = toast.getToasts().length;
  let streamPostCount = 0;
  const initialData: InitialWorkspaceData = {
    activeProjectId: "",
    apiUrl,
    assistantId: "assistant-1",
    hasProjectIdQuery: false,
    projectDocuments: [],
    projects: [],
    requestedProjectId: "",
    threads: [],
  };

  installFetchMock(t, (request) => {
    const url = new URL(request.url);
    if (request.method === "POST" && url.pathname.includes("/runs/stream")) {
      streamPostCount += 1;
      return finishedUiStream();
    }
    const defaultResponse = defaultFetchResponse(request);
    if (defaultResponse) {
      return defaultResponse;
    }
    return new Response("Unexpected request", { status: 500 });
  });

  const { view } = renderChatPanel({
    initialData,
    initialSearchParams: new URLSearchParams({
      apiUrl,
      assistantId: "assistant-1",
    }).toString(),
  });
  const user = userEvent.setup();

  const input = await view.findByPlaceholderText("Ask about the open PDFs...");
  await user.type(input, "Can I ask without a project?");
  await user.click(view.getByRole("button", { name: "Send" }));

  await waitFor(() => {
    assert.equal(toast.getToasts().length, toastCount + 1);
  });

  assert.equal(streamPostCount, 0);
  assert.equal(
    lastToast().title,
    "Select a project before starting a chat.",
  );
});

test("ChatPanel valid submit posts the draft text and clears the composer", async (t) => {
  installNextImageTestDouble();
  let postedBody: unknown = null;
  const queryClient = createQueryClient(
    initialWorkspaceData("project-1", [threadFixture("thread-1", "project-1")]),
  );

  installFetchMock(t, async (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-1/runs/stream"
    ) {
      postedBody = await request.clone().json();
      return finishedUiStream("assistant-valid");
    }
    const defaultResponse = defaultFetchResponse(request);
    if (defaultResponse) {
      return defaultResponse;
    }
    return new Response("Unexpected request", { status: 500 });
  });

  const { view } = renderChatPanel({ queryClient });
  const user = userEvent.setup();
  const input = await view.findByPlaceholderText("Ask about the open PDFs...");

  await user.type(input, "Explain the proof");
  await user.click(view.getByRole("button", { name: "Send" }));

  await waitFor(() => {
    assert.deepEqual(
      queryClient
        .getQueryData<Message[]>(queryKeys.threadMessages(apiUrl, "thread-1"))
        ?.map((message) => message.role),
      ["user", "assistant"],
    );
  });

  assert.equal((input as HTMLTextAreaElement).value, "");
  assert.equal(
    (postedBody as { message?: string } | null)?.message,
    "Explain the proof",
  );
  assert.equal((postedBody as { selection?: unknown } | null)?.selection, null);
  assert.equal(
    typeof (postedBody as { message_id?: unknown } | null)?.message_id,
    "string",
  );
});

test("ChatPanel submits pending selection context and clears local selection state", async (t) => {
  installNextImageTestDouble();
  const selection = pendingSelectionFixture();
  const clearHighlightTargets: unknown[] = [];
  let streamBody: unknown = null;
  let anchorBody: DocumentChatAnchorCreate | null = null;
  const initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-1", "project-1"),
  ]);
  initialData.projectDocuments = [documentFixture("doc-1")];
  const queryClient = createQueryClient(initialData);
  const pdfActions: PdfViewerActionsContextValue = {
    ...pdfViewerActions,
    clearDocumentHighlights: (target) => {
      clearHighlightTargets.push(target);
    },
  };

  installFetchMock(t, async (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-1/runs/stream"
    ) {
      streamBody = await request.clone().json();
      return finishedUiStream("assistant-selection");
    }
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/documents/doc-1/chat-anchors"
    ) {
      anchorBody = await request.clone().json();
      return Response.json({
        id: "anchor-1",
        document_id: "doc-1",
        thread_id: "thread-1",
        message_id: anchorBody?.message_id ?? null,
        pages: anchorBody?.pages ?? [],
        selected_text: anchorBody?.selected_text ?? null,
        sentence_indices: anchorBody?.sentence_indices ?? null,
        source_offsets: anchorBody?.source_offsets ?? null,
        created_at: "2026-01-01T00:00:00.000Z",
        updated_at: "2026-01-01T00:00:00.000Z",
      });
    }
    const defaultResponse = defaultFetchResponse(request);
    if (defaultResponse) {
      return defaultResponse;
    }
    return new Response("Unexpected request", { status: 500 });
  });

  const { view } = renderChatPanel({
    pdfActions,
    pendingSelection: selection,
    queryClient,
  });
  const user = userEvent.setup();

  assert.ok(await view.findByText("Pending selection"));

  const input = view.getByPlaceholderText("Ask about the open PDFs...");
  await user.type(input, "Use the highlighted theorem");
  await user.click(view.getByRole("button", { name: "Send" }));

  await waitFor(() => {
    assert.equal(useWorkspaceStateStore.getState().pendingSelection, null);
    assert.equal(view.queryByText("Pending selection"), null);
    assert.equal(anchorBody?.thread_id, "thread-1");
  });
  const createdAnchor = requireDocumentChatAnchorCreate(anchorBody);

  assert.equal((input as HTMLTextAreaElement).value, "");
  assert.deepEqual(clearHighlightTargets, [
    { type: "backend", backendDocumentId: "doc-1" },
  ]);
  assert.deepEqual((streamBody as { selection?: unknown } | null)?.selection, {
    document_id: "doc-1",
    document_title: "Paper One.pdf",
    pages: [
      {
        page_index: 0,
        rects: [{ x0: 0.1, y0: 0.2, x1: 0.3, y1: 0.4 }],
      },
    ],
    sentence_indices: [2, 3],
    source_offsets: { start: 10, end: 42 },
    text: "Selected theorem text",
  });
  assert.equal(createdAnchor.selected_text, "Selected theorem text");
  assert.equal(
    createdAnchor.message_id,
    (streamBody as { message_id?: string } | null)?.message_id,
  );
});
