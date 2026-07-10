import "@/test/dom-test-setup";

import { register } from "node:module";
import test from "node:test";
import assert from "node:assert/strict";
import { act, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { toast, type ToastT } from "sonner";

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
  chatMessageReadFixture,
  createDeferred,
  createQueryClient,
  defaultFetchResponse,
  finishedUiStream,
  humanMessage,
  initialWorkspaceData,
  installFetchMock,
  pdfHighlightContextValue,
  storedSelectionFixture,
  threadFixture,
} from "@/sections/chat/run/use-chat-actions-test-utils";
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

test("ChatPanel restores a failed new-thread create and resubmits edited text", async (t) => {
  installNextImageTestDouble();
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const createBodies: Array<Record<string, unknown>> = [];
  const toastCount = toast.getToasts().length;
  let createCount = 0;
  let streamCount = 0;
  const originalConsoleError = console.error;

  t.after(() => {
    console.error = originalConsoleError;
  });
  console.error = () => {};

  installFetchMock(t, async (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      createCount += 1;
      createBodies.push(
        (await request.clone().json()) as Record<string, unknown>,
      );
      if (createCount === 1) {
        return new Response("create failed", { status: 500 });
      }
      return Response.json(threadFixture("thread-retry", "project-1"));
    }
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-retry/runs/stream"
    ) {
      streamCount += 1;
      return finishedUiStream("assistant-retry");
    }
    return (
      defaultFetchResponse(request) ??
      new Response("Unexpected request", { status: 500 })
    );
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

  await user.type(input, "Explain the failed theorem");
  await user.click(view.getByRole("button", { name: "Send" }));

  await waitFor(() => {
    assert.equal(
      (input as HTMLTextAreaElement).value,
      "Explain the failed theorem",
    );
    assert.ok(view.getByRole("button", { name: "Send" }));
    assert.equal(toast.getToasts().length, toastCount + 1);
  });
  assert.equal(
    view.queryAllByText("Explain the failed theorem", { selector: "p" }).length,
    0,
  );
  assert.equal(
    view.queryAllByRole("button", { name: "Retry response" }).length,
    0,
  );
  assert.equal(view.queryAllByRole("button", { name: "Edit" }).length, 0);
  assert.equal(lastToast().title, "An error occurred. Please try again.");

  await user.clear(input);
  await user.type(input, "Explain the edited theorem");
  await user.click(view.getByRole("button", { name: "Send" }));

  await waitFor(() => {
    assert.equal(createCount, 2);
    assert.equal(streamCount, 1);
    assert.deepEqual(
      queryClient
        .getQueryData<
          Message[]
        >(queryKeys.threadMessages(apiUrl, "thread-retry"))
        ?.map((message) => message.role),
      ["user", "assistant"],
    );
  });
  assert.equal(createBodies[1]?.title, "Explain the edited theorem");
});

test("ChatPanel keeps a durable new thread and exposes functional Retry after stream failure", async (t) => {
  installNextImageTestDouble();
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  let deleteCount = 0;
  let humanMessageId = "";
  let streamCount = 0;
  const streamBodies: unknown[] = [];
  const originalConsoleError = console.error;

  t.after(() => {
    console.error = originalConsoleError;
  });
  console.error = () => {};

  installFetchMock(t, async (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      return Response.json(threadFixture("thread-durable", "project-1"));
    }
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-durable/runs/stream"
    ) {
      streamCount += 1;
      const body = (await request.clone().json()) as {
        message_id: string;
      };
      humanMessageId = body.message_id;
      streamBodies.push(body);
      return new Response("stream failed", { status: 500 });
    }
    if (
      request.method === "POST" &&
      /^\/api\/v1\/chat\/threads\/thread-durable\/messages\/[^/]+\/edit\/stream$/.test(
        url.pathname,
      )
    ) {
      streamCount += 1;
      streamBodies.push(await request.clone().json());
      return finishedUiStream("assistant-retry");
    }
    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/chat/threads/thread-durable/messages"
    ) {
      return Response.json([
        chatMessageReadFixture({
          content: "first prompt",
          id: humanMessageId,
          role: "human",
          threadId: "thread-durable",
        }),
        ...(streamCount === 2
          ? [
              chatMessageReadFixture({
                content: "Hello stream",
                id: "assistant-retry",
                role: "ai",
                threadId: "thread-durable",
              }),
            ]
          : []),
      ]);
    }
    if (
      request.method === "DELETE" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads/thread-durable"
    ) {
      deleteCount += 1;
      return new Response(null, { status: 204 });
    }
    return (
      defaultFetchResponse(request) ??
      new Response("Unexpected request", { status: 500 })
    );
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

  await user.type(input, "first prompt");
  await user.click(view.getByRole("button", { name: "Send" }));

  await waitFor(() => {
    assert.equal(streamCount, 1);
    assert.equal((input as HTMLTextAreaElement).value, "");
    assert.ok(view.getByRole("button", { name: "Retry response" }));
    assert.deepEqual(
      queryClient
        .getQueryData<
          Message[]
        >(queryKeys.threadMessages(apiUrl, "thread-durable"))
        ?.map((message) => message.id),
      [humanMessageId],
    );
  });
  assert.equal(deleteCount, 0);
  assert.equal(view.queryAllByRole("button", { name: "Refresh" }).length, 0);

  await user.click(view.getByRole("button", { name: "Retry response" }));

  await waitFor(() => {
    assert.equal(streamCount, 2);
    assert.deepEqual(
      queryClient
        .getQueryData<
          Message[]
        >(queryKeys.threadMessages(apiUrl, "thread-durable"))
        ?.map((message) => message.id),
      [humanMessageId, "assistant-retry"],
    );
  });
  assert.equal((input as HTMLTextAreaElement).value, "");
  assert.equal(deleteCount, 0);
  assert.equal(
    (streamBodies[1] as { message?: string } | undefined)?.message,
    "first prompt",
  );
});

test("ChatPanel does not restore over a composer edited and cleared during create", async (t) => {
  installNextImageTestDouble();
  const createThread = createDeferred<Response>();
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const toastCount = toast.getToasts().length;
  const originalConsoleError = console.error;

  t.after(() => {
    console.error = originalConsoleError;
  });
  console.error = () => {};

  installFetchMock(t, (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      return createThread.promise;
    }
    return (
      defaultFetchResponse(request) ??
      new Response("Unexpected request", { status: 500 })
    );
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

  await user.type(input, "Original prompt");
  await user.click(view.getByRole("button", { name: "Send" }));
  await waitFor(() => {
    assert.equal((input as HTMLTextAreaElement).value, "");
    assert.ok(view.getByRole("button", { name: "Creating…" }));
    assert.equal(view.queryByRole("button", { name: "Cancel" }), null);
  });
  await user.type(input, "Newer draft");
  await user.click(input);
  await user.keyboard("{Control>}a{/Control}{Backspace}");
  assert.equal((input as HTMLTextAreaElement).value, "");

  await act(async () => {
    createThread.reject(new TypeError("network unavailable"));
    await createThread.promise.catch(() => {});
  });

  await waitFor(() => {
    assert.equal((input as HTMLTextAreaElement).value, "");
    assert.ok(view.getByRole("button", { name: "Send" }));
    assert.equal(toast.getToasts().length, toastCount + 1);
  });
  assert.equal(
    view.queryAllByText("Original prompt", { selector: "p" }).length,
    0,
  );
  assert.equal(
    view.queryAllByRole("button", { name: "Retry response" }).length,
    0,
  );
  assert.equal(view.queryAllByRole("button", { name: "Edit" }).length, 0);
});

test("ChatPanel thread creation is busy without presenting a Cancel control", async (t) => {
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
    assert.ok(view.getByRole("button", { name: "Creating…" }));
    assert.equal(view.queryByRole("button", { name: "Cancel" }), null);
  });

  await act(async () => {
    createThread.resolve(
      Response.json(threadFixture("thread-late", "project-1")),
    );
    await createThread.promise;
  });

  await waitFor(() => assert.equal(streamPostCount, 1));
});

test("ChatPanel cancel during the new-thread stream restores the submitted draft", async (t) => {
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
  let anchorPostCount = 0;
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
      anchorPostCount += 1;
      return new Response("Submitted anchors are backend-owned", {
        status: 500,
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
    assert.equal(view.queryAllByText("Pending selection").length, 0);
    assert.ok(streamBody);
  });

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
  assert.equal(anchorPostCount, 0);
});

test("ChatPanel text edit preserves saved selection and ignores pending selection", async (t) => {
  installNextImageTestDouble();
  const savedSelection = storedSelectionFixture({
    documentId: "doc-old",
    selectedText: "saved selection",
  });
  const initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-1", "project-1"),
  ]);
  initialData.projectDocuments = [
    documentFixture("doc-old"),
    documentFixture("doc-1"),
  ];
  const queryClient = createQueryClient(initialData);
  queryClient.setQueryData(queryKeys.threadMessages(apiUrl, "thread-1"), [
    {
      ...humanMessage("human-edit", "saved prompt"),
      metadata: {
        backend_message_id: "human-edit",
        selection: savedSelection,
      },
    },
  ]);
  let editBody: Record<string, unknown> | null = null;

  installFetchMock(t, async (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname ===
        "/api/v1/chat/threads/thread-1/messages/human-edit/edit/stream"
    ) {
      editBody = (await request.clone().json()) as Record<string, unknown>;
      return finishedUiStream("assistant-edit");
    }
    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/chat/threads/thread-1/messages"
    ) {
      return Response.json([
        chatMessageReadFixture({
          content: "edited prompt",
          id: "human-edit",
          metadataJson: { selection: savedSelection },
          role: "human",
        }),
        chatMessageReadFixture({
          content: "Hello stream",
          id: "assistant-edit",
          role: "ai",
        }),
      ]);
    }
    return (
      defaultFetchResponse(request) ??
      new Response("Unexpected request", { status: 500 })
    );
  });

  const { view } = renderChatPanel({
    initialData,
    pendingSelection: pendingSelectionFixture(),
    queryClient,
  });
  const user = userEvent.setup();
  await user.click(await view.findByRole("button", { name: "Edit" }));
  const editor = view.getByDisplayValue("saved prompt");
  await user.clear(editor);
  await user.type(editor, "edited prompt");
  await user.click(view.getByRole("button", { name: "Submit edit" }));

  await waitFor(() => assert.ok(editBody));
  assert.ok(editBody);
  assert.equal("selection" in editBody, false);
  assert.deepEqual(
    queryClient.getQueryData<Message[]>(
      queryKeys.threadMessages(apiUrl, "thread-1"),
    )?.[0]?.metadata,
    {
      backend_message_id: "human-edit",
      selection: savedSelection,
    },
  );
});

test("ChatPanel retry preserves the saved human selection by omitting selection", async (t) => {
  installNextImageTestDouble();
  const savedSelection = storedSelectionFixture({
    documentId: "doc-old",
    selectedText: "saved selection",
  });
  const initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-1", "project-1"),
  ]);
  initialData.projectDocuments = [documentFixture("doc-old")];
  const queryClient = createQueryClient(initialData);
  queryClient.setQueryData(queryKeys.threadMessages(apiUrl, "thread-1"), [
    {
      ...humanMessage("human-crash", "saved before the crash"),
      metadata: {
        backend_message_id: "human-crash",
        selection: savedSelection,
      },
    },
  ]);
  let retryBody: Record<string, unknown> | null = null;

  installFetchMock(t, async (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname ===
        "/api/v1/chat/threads/thread-1/messages/human-crash/edit/stream"
    ) {
      retryBody = (await request.clone().json()) as Record<string, unknown>;
      return finishedUiStream("assistant-retry");
    }
    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/chat/threads/thread-1/messages"
    ) {
      return Response.json([
        chatMessageReadFixture({
          content: "saved before the crash",
          id: "human-crash",
          metadataJson: { selection: savedSelection },
          role: "human",
        }),
        chatMessageReadFixture({
          content: "Hello stream",
          id: "assistant-retry",
          role: "ai",
        }),
      ]);
    }
    return (
      defaultFetchResponse(request) ??
      new Response("Unexpected request", { status: 500 })
    );
  });

  const { view } = renderChatPanel({ initialData, queryClient });
  const user = userEvent.setup();
  await user.click(await view.findByRole("button", { name: "Retry response" }));

  await waitFor(() => assert.ok(retryBody));
  assert.ok(retryBody);
  assert.equal("selection" in retryBody, false);
  assert.deepEqual(
    queryClient.getQueryData<Message[]>(
      queryKeys.threadMessages(apiUrl, "thread-1"),
    )?.[0]?.metadata?.selection,
    savedSelection,
  );
});
