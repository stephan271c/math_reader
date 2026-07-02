import "@/test/dom-test-setup";

import { register } from "node:module";
import test from "node:test";
import assert from "node:assert/strict";
import { act, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { toast, type ToastT } from "sonner";

import type { DocumentChatAnchorCreate } from "@/lib/backend-api";
import {
  createPendingSelection,
  type PendingSelection,
} from "@/lib/chat-scope";
import type { Message } from "@/lib/chat-types";
import type { InitialWorkspaceData } from "@/lib/initial-workspace-data";
import { queryKeys } from "@/lib/query-keys";
import type { PdfViewerHighlightContextValue } from "@/sections/pdf-viewer/pdf-viewer-highlight-context";
import {
  apiUrl,
  createDeferred,
  createQueryClient,
  defaultFetchResponse,
  finishedUiStream,
  initialWorkspaceData,
  installFetchMock,
  pdfHighlightContextValue,
  threadFixture,
} from "@/sections/chat/hooks/use-chat-actions-test-utils";
import {
  documentFixture,
  installNextImageTestDouble,
  renderChatPanel,
} from "./chat-panel-test-utils";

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

  assert.ok(view.getByRole("button", { name: "Cancel" }));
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
  assert.equal(lastToast().title, "Select a project before starting a chat.");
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

test("ChatPanel cancel during first-thread creation restores the submitted draft", async (t) => {
  installNextImageTestDouble();
  const createThread = createDeferred<Response>();
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  let streamPostCount = 0;

  installFetchMock(t, (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      return createThread.promise;
    }
    if (request.method === "POST" && url.pathname.includes("/runs/stream")) {
      streamPostCount += 1;
      return finishedUiStream("assistant-late");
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
      projectId: "project-1",
    }).toString(),
    queryClient,
  });
  const user = userEvent.setup();
  const input = await view.findByPlaceholderText("Ask about the open PDFs...");

  await user.type(input, "Explain the first theorem");
  await user.click(view.getByRole("button", { name: "Send" }));

  await waitFor(() => {
    assert.equal((input as HTMLTextAreaElement).value, "");
    assert.ok(view.getByRole("button", { name: "Cancel" }));
  });

  await user.click(view.getByRole("button", { name: "Cancel" }));

  await waitFor(() => {
    assert.equal(
      (input as HTMLTextAreaElement).value,
      "Explain the first theorem",
    );
    assert.ok(view.getByRole("button", { name: "Send" }));
  });

  await act(async () => {
    createThread.resolve(
      Response.json(threadFixture("thread-late", "project-1")),
    );
    await createThread.promise;
  });

  assert.equal(streamPostCount, 0);
  assert.equal(
    queryClient.getQueryData(queryKeys.threadMessages(apiUrl, "thread-late")),
    undefined,
  );
});

test("ChatPanel cancel during the first-thread stream restores the submitted draft", async (t) => {
  installNextImageTestDouble();
  const streamResponse = createDeferred<Response>();
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  let streamPostCount = 0;

  installFetchMock(t, (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      return Response.json(threadFixture("thread-first", "project-1"));
    }
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-first/runs/stream"
    ) {
      streamPostCount += 1;
      return streamResponse.promise;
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
      projectId: "project-1",
    }).toString(),
    queryClient,
  });
  const user = userEvent.setup();
  const input = await view.findByPlaceholderText("Ask about the open PDFs...");

  await user.type(input, "Explain the opening lemma");
  await user.click(view.getByRole("button", { name: "Send" }));

  await waitFor(() => {
    assert.equal(streamPostCount, 1);
    assert.ok(view.getByRole("button", { name: "Cancel" }));
  });

  await user.click(view.getByRole("button", { name: "Cancel" }));

  await waitFor(() => {
    assert.equal(
      (input as HTMLTextAreaElement).value,
      "Explain the opening lemma",
    );
    assert.ok(view.getByRole("button", { name: "Send" }));
  });

  await act(async () => {
    streamResponse.resolve(finishedUiStream("assistant-late"));
    await streamResponse.promise;
  });

  const messages =
    queryClient.getQueryData<Message[]>(
      queryKeys.threadMessages(apiUrl, "thread-first"),
    ) ?? [];
  assert.equal(messages.length, 1);
  assert.equal(messages[0]?.role, "user");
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
  const pdfHighlights: PdfViewerHighlightContextValue = {
    ...pdfHighlightContextValue,
    clearDocumentHighlights: (target) => {
      clearHighlightTargets.push(target);
      return true;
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
    pdfHighlights,
    pendingSelection: selection,
    queryClient,
  });
  const user = userEvent.setup();

  assert.ok(await view.findByText("Pending selection"));

  const input = view.getByPlaceholderText("Ask about the open PDFs...");
  await user.type(input, "Use the highlighted theorem");
  await user.click(view.getByRole("button", { name: "Send" }));

  await waitFor(() => {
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
