import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { register } from "node:module";
import {
  createElement,
  useCallback,
  useLayoutEffect,
  useMemo,
  useState,
  type ComponentProps,
  type ComponentType,
  type ReactNode,
} from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { SearchParamsContext } from "next/dist/shared/lib/hooks-client-context.shared-runtime";
import { act, render, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import NextImage from "next/image";

import type { DocumentRead } from "@/lib/api/backend";
import {
  createPendingSelection,
  type PendingSelection,
} from "@/lib/chat/scope";
import type { ChatThread, Message } from "@/lib/chat/types";
import { queryKeys } from "@/lib/query-keys";
import { jsonResponse } from "@/test/fetch";
import { installWorkspaceQueryFixture } from "@/test/workspace-query-fixture";
import { SelectionProvider, useSelection } from "@/providers/selection";
import {
  PdfViewerSelectionContext,
  type PdfViewerSelectionContextValue,
} from "@/sections/pdf-viewer/selection/pdf-viewer-selection-context";
import { PdfCurrentContext } from "@/sections/pdf-viewer/pdf-current-context";
import { PdfViewerHighlightContext } from "@/sections/pdf-viewer/pdf-viewer-highlight-context";
import { type TransientHighlightOwnerKey } from "@/sections/pdf-viewer/highlights/transient-highlights";
import type { ClearDocumentHighlightsTarget } from "@/sections/pdf-viewer/pdf-viewer-facade-types";
import {
  useWorkspaceScope,
  WorkspaceScopeProvider,
} from "@/sections/workspace/workspace-scope";
import { WorkspaceNavigationProvider } from "@/sections/workspace/workspace-navigation";
import { useWorkspaceCaptureRef } from "@/sections/chat/run/chat-surface-context";
import { ChatPanel } from "./chat-panel";

const apiUrl = "http://api.test";
const threadId = "thread-1";
const now = "2026-07-13T12:00:00.000Z";
const capturedWorkspacePayload = {
  activeDocumentId: "document-2",
  openDocumentIds: ["document-1", "document-2"],
  pageByDocumentId: { "document-1": 3, "document-2": 7 },
};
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

function humanMessage(id: string, text: string): Message {
  return { id, role: "user", parts: [{ type: "text", text }] };
}

function assistantMessage(id: string, text: string): Message {
  return {
    id,
    role: "assistant",
    parts: [{ type: "text", text, state: "done" }],
  };
}

function documentFixture(id: string): DocumentRead {
  return {
    checksum_sha256: `${id}-checksum`,
    created_at: now,
    file_size: 1,
    id,
    original_filename: `${id}.pdf`,
    project_ids: ["project-1"],
    status: "indexed",
    title: `${id}.pdf`,
    updated_at: now,
  };
}

function selectionFixture(documentId: string, text: string): PendingSelection {
  return createPendingSelection({
    identity: {
      type: "backend",
      backendDocumentId: documentId,
      viewerDocumentId: `viewer-${documentId}`,
    },
    document_title: `${documentId}.pdf`,
    pages: [
      {
        page_index: 2,
        rects: [{ x0: 10, x1: 110, y0: 20, y1: 40 }],
      },
    ],
    raw_pdf_text: text,
    text,
  });
}

function idleEvents(eventThreadId = threadId): Response {
  const event = {
    type: "thread.run.status",
    activity: "idle",
    activeRunId: null,
    error: null,
    regeneration: { availability: "ineligible" },
    threadId: eventThreadId,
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

function renderPanel(
  initialThreadId: string | null = threadId,
  initialMessages: Message[] = [],
  clearHighlightResult = true,
  throwDuringPendingCleanup = false,
) {
  installNextImageTestDouble();
  const clearedHighlightTargets: Array<{
    ownerKey: TransientHighlightOwnerKey;
    target: ClearDocumentHighlightsTarget;
  }> = [];
  const routeControls: {
    replace?: (params: URLSearchParams) => void;
  } = {};
  const selectionControls: {
    current?: ReturnType<typeof useSelection>;
  } = {};
  const captureControls: {
    available: boolean;
    calls: number;
    scopeOverride: {
      apiUrl: string;
      projectId: string;
      threadId: string | null;
    } | null;
  } = { available: true, calls: 0, scopeOverride: null };
  const currentPdfControls = {
    value: {
      currentPdfDocumentId: null as string | null,
      currentPdfName: null as string | null,
      currentPdfPage: null as {
        document_id: string;
        page_index: number;
        page_number: number;
      } | null,
    },
  };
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
    projectDocuments: [
      documentFixture("document-1"),
      documentFixture("document-2"),
    ],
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
      initialMessages,
    );
  }
  const initialParams = new URLSearchParams({
    apiUrl,
    projectId: "project-1",
  });
  if (initialThreadId) initialParams.set("threadId", initialThreadId);

  function SelectionProbe() {
    selectionControls.current = useSelection();
    return null;
  }

  function SelectionRuntimeTestBridge({ children }: { children: ReactNode }) {
    const controls = useSelection();
    const removePendingEntries = useCallback<
      PdfViewerSelectionContextValue["removePendingEntries"]
    >(
      (entries) => {
        const removed = controls.removeCapturedPendingSelections(
          entries.map((entry) => entry.id),
        );
        removed.forEach((entry) => {
          if (throwDuringPendingCleanup) {
            throw new Error("pending owner cleanup failed");
          }
          clearedHighlightTargets.push({
            ownerKey: entry.highlightOwner,
            target: {
              type: "viewer",
              viewerDocumentId: entry.viewerDocumentId,
            },
          });
        });
      },
      [controls],
    );
    const value = useMemo<PdfViewerSelectionContextValue>(
      () => ({
        addDraftToContext: () => null,
        removePendingEntries,
        viewerSelectionDraft: null,
      }),
      [removePendingEntries],
    );
    return createElement(
      PdfViewerSelectionContext.Provider,
      { value },
      children,
    );
  }

  function WorkspaceCaptureFixture() {
    const captureWorkspaceRef = useWorkspaceCaptureRef();
    const scope = useWorkspaceScope();
    useLayoutEffect(() => {
      const capture = () => {
        captureControls.calls += 1;
        if (!captureControls.available) return null;
        return {
          scope: captureControls.scopeOverride ?? {
            apiUrl: scope.apiUrl,
            projectId: scope.activeProjectId,
            threadId: scope.threadId,
          },
          payload: capturedWorkspacePayload,
        };
      };
      captureWorkspaceRef.current = capture;
      return () => {
        if (captureWorkspaceRef.current === capture) {
          captureWorkspaceRef.current = null;
        }
      };
    }, [captureWorkspaceRef, scope]);
    return null;
  }

  function Harness() {
    const [params, setParams] = useState(initialParams);
    routeControls.replace = (nextParams) => {
      setParams(new URLSearchParams(nextParams));
    };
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
                    getCurrentPdfContext: () => currentPdfControls.value,
                  },
                },
                createElement(
                  PdfViewerHighlightContext.Provider,
                  {
                    value: {
                      clearTransientHighlightOwner: (target, ownerKey) => {
                        clearedHighlightTargets.push({ ownerKey, target });
                        return clearHighlightResult;
                      },
                      highlightBackendDocumentRegions: async () => true,
                      reserveDocumentHighlightFocus: () => ({
                        isCurrent: () => true,
                      }),
                    },
                  },
                  createElement(
                    SelectionProvider,
                    {
                      scope: { apiUrl, projectId: "project-1" },
                    },
                    createElement(
                      SelectionRuntimeTestBridge,
                      null,
                      createElement(SelectionProbe),
                      createElement(WorkspaceCaptureFixture),
                      createElement(ChatPanel),
                    ),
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
  assert.ok(selectionControls.current);
  assert.ok(routeControls.replace);
  return {
    clearedHighlightTargets,
    captureControls,
    currentPdfControls,
    get pendingSelection() {
      return (
        selectionControls.current!.pendingSelections[0]?.rawSelection ?? null
      );
    },
    get pendingEntry() {
      return selectionControls.current!.pendingSelections[0] ?? null;
    },
    get pendingEntries() {
      return selectionControls.current!.pendingSelections;
    },
    queryClient,
    replaceRoute: (params: URLSearchParams) => routeControls.replace!(params),
    completeFirstPendingSelection: () => {
      const controls = selectionControls.current!;
      const entry = controls.pendingSelections[0];
      if (entry) controls.completePendingSelectionWithRawFallback(entry.id);
    },
    setResolvingPendingSelection: (selection: PendingSelection) => {
      const controls = selectionControls.current!;
      controls.clearPendingSelectionScope();
      assert.equal(selection.identity.type, "backend");
      if (selection.identity.type !== "backend") return;
      controls.reservePendingSelection({
        backendDocumentId: selection.identity.backendDocumentId,
        highlightRegions: [],
        rawSelection: selection,
      });
    },
    setPendingSelections: (selections: PendingSelection[]) => {
      const controls = selectionControls.current!;
      controls.clearPendingSelectionScope();
      selections.forEach((selection) => {
        assert.equal(selection.identity.type, "backend");
        if (selection.identity.type !== "backend") return;
        const result = controls.reservePendingSelection({
          backendDocumentId: selection.identity.backendDocumentId,
          highlightRegions: [],
          rawSelection: selection,
        });
        if (result.ok) {
          controls.completePendingSelectionWithRawFallback(result.entry.id);
        }
      });
    },
    setPendingSelection: (selection: PendingSelection | null) => {
      const controls = selectionControls.current!;
      controls.clearPendingSelectionScope();
      if (!selection || selection.identity.type !== "backend") return;
      const result = controls.reservePendingSelection({
        backendDocumentId: selection.identity.backendDocumentId,
        highlightRegions: selection.pages.flatMap((page) =>
          page.rects.map((rect) => ({
            page_index: page.page_index,
            bbox_2d: [rect.x0, rect.y0, rect.x1, rect.y1],
          })),
        ),
        rawSelection: selection,
      });
      if (result.ok) {
        controls.completePendingSelectionWithRawFallback(result.entry.id);
      }
    },
    appendPendingSelection: (selection: PendingSelection) => {
      const controls = selectionControls.current!;
      assert.equal(selection.identity.type, "backend");
      if (selection.identity.type !== "backend") return;
      const result = controls.reservePendingSelection({
        backendDocumentId: selection.identity.backendDocumentId,
        highlightRegions: selection.pages.flatMap((page) =>
          page.rects.map((rect) => ({
            page_index: page.page_index,
            bbox_2d: [rect.x0, rect.y0, rect.x1, rect.y1],
          })),
        ),
        rawSelection: selection,
      });
      if (result.ok) {
        controls.completePendingSelectionWithRawFallback(result.entry.id);
      }
    },
    clearPendingSelectionsThroughRuntime: () => {
      const controls = selectionControls.current!;
      const removed = controls.removeCapturedPendingSelections(
        controls.pendingSelections.map((entry) => entry.id),
      );
      removed.forEach((entry) => {
        clearedHighlightTargets.push({
          ownerKey: entry.highlightOwner,
          target: {
            type: "viewer",
            viewerDocumentId: entry.viewerDocumentId,
          },
        });
      });
    },
    clearPendingEntryThroughRuntime: (id: string) => {
      const controls = selectionControls.current!;
      const removed = controls.removeCapturedPendingSelections([id]);
      removed.forEach((entry) => {
        clearedHighlightTargets.push({
          ownerKey: entry.highlightOwner,
          target: {
            type: "viewer",
            viewerDocumentId: entry.viewerDocumentId,
          },
        });
      });
    },
    view,
  };
}

test("pending selection clear is not transactional with visual cleanup", async () => {
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    if (url.pathname.endsWith("/events")) return idleEvents();
    if (request.method === "GET" && url.pathname.endsWith("/messages")) {
      return jsonResponse([]);
    }
    return new Response("Unexpected request", { status: 500 });
  };
  const selection = selectionFixture("document-1", "Selected theorem");
  const harness = renderPanel(threadId, [], false);
  const user = userEvent.setup();

  try {
    act(() => harness.setPendingSelection(selection));
    await waitFor(() => assert.equal(harness.pendingSelection, selection));
    const capturedOwner = harness.pendingEntry?.highlightOwner;
    assert.ok(capturedOwner);

    await user.click(harness.view.getByRole("button", { name: "Clear" }));

    await waitFor(() => assert.equal(harness.pendingSelection, null));
    assert.deepEqual(harness.clearedHighlightTargets, [
      {
        ownerKey: capturedOwner,
        target: { type: "viewer", viewerDocumentId: "viewer-document-1" },
      },
    ]);
  } finally {
    harness.view.unmount();
    harness.queryClient.clear();
    globalThis.fetch = originalFetch;
  }
});

test("Send stays disabled while a reserved entry resolves and enables when it settles", async () => {
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    if (url.pathname.endsWith("/events")) return idleEvents();
    if (request.method === "GET" && url.pathname.endsWith("/messages")) {
      return jsonResponse([]);
    }
    return new Response("Unexpected request", { status: 500 });
  };
  const harness = renderPanel();
  const user = userEvent.setup();
  try {
    act(() =>
      harness.setResolvingPendingSelection(
        selectionFixture("document-1", "Resolving selection"),
      ),
    );
    await user.type(
      harness.view.getByPlaceholderText("Ask about the open PDFs..."),
      "Explain",
    );
    const send = harness.view.getByRole("button", { name: "Send" });
    assert.equal(send.hasAttribute("disabled"), true);
    assert.match(
      harness.view.container.textContent ?? "",
      /Resolving selection/,
    );

    act(() => harness.completeFirstPendingSelection());
    await waitFor(() => assert.equal(send.hasAttribute("disabled"), false));
  } finally {
    harness.view.unmount();
    harness.queryClient.clear();
    globalThis.fetch = originalFetch;
  }
});

test("submit sends ready A then B entries in append order", async () => {
  const originalFetch = globalThis.fetch;
  let runBody: Record<string, unknown> | undefined;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    if (url.pathname.endsWith("/events")) return idleEvents();
    if (request.method === "GET" && url.pathname.endsWith("/messages")) {
      return jsonResponse([]);
    }
    if (request.method === "POST" && url.pathname.endsWith("/runs")) {
      runBody = (await request.clone().json()) as Record<string, unknown>;
      return jsonResponse(
        { humanMessageId: runBody.message_id, threadId },
        { status: 202 },
      );
    }
    return new Response("Unexpected request", { status: 500 });
  };
  const harness = renderPanel();
  const user = userEvent.setup();
  try {
    act(() =>
      harness.setPendingSelections([
        selectionFixture("document-1", "Selection A"),
        selectionFixture("document-2", "Selection B"),
      ]),
    );
    await user.type(
      harness.view.getByPlaceholderText("Ask about the open PDFs..."),
      "Compare",
    );
    await user.click(harness.view.getByRole("button", { name: "Send" }));

    await waitFor(() => assert.ok(runBody));
    assert.deepEqual(
      (runBody?.selections as Array<{ document_id: string; text: string }>).map(
        ({ document_id, text }) => ({ document_id, text }),
      ),
      [
        { document_id: "document-1", text: "Selection A" },
        { document_id: "document-2", text: "Selection B" },
      ],
    );
  } finally {
    harness.view.unmount();
    harness.queryClient.clear();
    globalThis.fetch = originalFetch;
  }
});

test("accepted atomic submit clears the captured draft and does not restore it", async () => {
  const originalFetch = globalThis.fetch;
  let starts = 0;
  const captured: { runBody?: Record<string, unknown> } = {};
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    if (url.pathname.endsWith("/events")) return idleEvents();
    if (request.method === "POST" && url.pathname.endsWith("/runs")) {
      starts += 1;
      const body = (await request.clone().json()) as Record<string, unknown> & {
        message_id: string;
      };
      captured.runBody = body;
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
  const { captureControls, queryClient, view } = renderPanel();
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
    assert.equal(captureControls.calls, 1);
    assert.deepEqual(captured.runBody?.workspaceState, {
      activeDocumentId: "document-2",
      openDocumentIds: ["document-1", "document-2"],
      pageByDocumentId: { "document-1": 3, "document-2": 7 },
    });
  } finally {
    view.unmount();
    queryClient.clear();
    globalThis.fetch = originalFetch;
  }
});

test("new-thread create and admission use one identical captured workspace", async () => {
  const originalFetch = globalThis.fetch;
  const bodies: {
    create?: Record<string, unknown>;
    run?: Record<string, unknown>;
  } = {};
  let createdThreadId = "";
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    if (url.pathname.endsWith("/events")) {
      return idleEvents(url.pathname.split("/").at(-2) ?? threadId);
    }
    if (request.method === "PUT") {
      createdThreadId = url.pathname.split("/").at(-1) ?? "";
      bodies.create = (await request.clone().json()) as Record<string, unknown>;
      const workspaceState = bodies.create.workspaceState as Record<
        string,
        unknown
      >;
      return jsonResponse({
        ...threadFixture(),
        id: createdThreadId,
        workspaceState: { ...workspaceState, schemaVersion: 1 },
      });
    }
    if (request.method === "POST" && url.pathname.endsWith("/runs")) {
      bodies.run = (await request.clone().json()) as Record<string, unknown>;
      return jsonResponse(
        {
          humanMessageId: bodies.run.message_id,
          threadId: createdThreadId,
        },
        { status: 202 },
      );
    }
    if (request.method === "GET") return jsonResponse([]);
    return new Response("Unexpected request", { status: 500 });
  };
  const { captureControls, queryClient, view } = renderPanel(null);
  const user = userEvent.setup();

  try {
    await user.type(
      view.getByPlaceholderText("Ask about the open PDFs..."),
      "Create with workspace",
    );
    await user.click(view.getByRole("button", { name: "Send" }));
    await waitFor(() => assert.ok(bodies.run));
    assert.equal(captureControls.calls, 1);
    assert.deepEqual(bodies.create?.workspaceState, bodies.run?.workspaceState);
  } finally {
    view.unmount();
    queryClient.clear();
    globalThis.fetch = originalFetch;
  }
});

test("new-thread admission uses the immutable A/B and PDF snapshot while later C remains pending", async () => {
  const originalFetch = globalThis.fetch;
  const ensureResponse = createDeferred<Response>();
  let markEnsureStarted!: () => void;
  const ensureStarted = new Promise<void>((resolve) => {
    markEnsureStarted = resolve;
  });
  let createdThreadId = "";
  let ensureWorkspaceState: Record<string, unknown> | undefined;
  let runBody: Record<string, unknown> | undefined;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    if (url.pathname.endsWith("/events")) return idleEvents(createdThreadId);
    if (request.method === "PUT") {
      createdThreadId = url.pathname.split("/").at(-1) ?? "";
      ensureWorkspaceState = (
        (await request.clone().json()) as {
          workspaceState: Record<string, unknown>;
        }
      ).workspaceState;
      markEnsureStarted();
      return ensureResponse.promise;
    }
    if (request.method === "POST" && url.pathname.endsWith("/runs")) {
      runBody = (await request.clone().json()) as Record<string, unknown>;
      return jsonResponse(
        { humanMessageId: runBody.message_id, threadId: createdThreadId },
        { status: 202 },
      );
    }
    if (request.method === "GET") return jsonResponse([]);
    return new Response("Unexpected request", { status: 500 });
  };
  const harness = renderPanel(null);
  const user = userEvent.setup();
  const selectionA = selectionFixture("document-1", "Selection A");
  const selectionB = selectionFixture("document-2", "Selection B");
  const selectionC = selectionFixture("document-1", "Later C");

  try {
    harness.currentPdfControls.value = {
      currentPdfDocumentId: "document-1",
      currentPdfName: "document-1.pdf",
      currentPdfPage: {
        document_id: "document-1",
        page_index: 2,
        page_number: 3,
      },
    };
    act(() => harness.setPendingSelections([selectionA, selectionB]));
    await user.type(
      harness.view.getByPlaceholderText("Ask about the open PDFs..."),
      "Compare A and B",
    );
    await user.click(harness.view.getByRole("button", { name: "Send" }));
    await ensureStarted;

    harness.currentPdfControls.value = {
      currentPdfDocumentId: "document-2",
      currentPdfName: "document-2.pdf",
      currentPdfPage: {
        document_id: "document-2",
        page_index: 7,
        page_number: 8,
      },
    };
    act(() => harness.appendPendingSelection(selectionC));
    await waitFor(() => assert.equal(harness.pendingEntries.length, 3));

    ensureResponse.resolve(
      jsonResponse({
        ...threadFixture(),
        id: createdThreadId,
        workspaceState: { ...ensureWorkspaceState, schemaVersion: 1 },
      }),
    );
    await waitFor(() => assert.ok(runBody));
    await waitFor(() => assert.equal(harness.pendingEntries.length, 1));

    assert.deepEqual(
      (runBody?.selections as Array<{ document_id: string; text: string }>).map(
        ({ document_id, text }) => ({ document_id, text }),
      ),
      [
        { document_id: "document-1", text: "Selection A" },
        { document_id: "document-2", text: "Selection B" },
      ],
    );
    assert.equal(runBody?.currentPdfDocumentId, "document-1");
    assert.equal(harness.pendingEntries[0]?.selection.text, "Later C");
  } finally {
    harness.view.unmount();
    harness.queryClient.clear();
    globalThis.fetch = originalFetch;
  }
});

for (const captureFailure of ["unavailable", "mismatched"] as const) {
  test(`${captureFailure} workspace capture leaves the draft intact and sends no command`, async (t) => {
    const originalFetch = globalThis.fetch;
    let requests = 0;
    t.mock.method(console, "error", () => undefined);
    globalThis.fetch = async (input, init) => {
      const request =
        input instanceof Request ? input : new Request(input, init);
      const url = new URL(request.url);
      if (url.pathname.endsWith("/events")) return idleEvents();
      if (request.method === "GET") return jsonResponse([]);
      requests += 1;
      return new Response("Unexpected mutation", { status: 500 });
    };
    const { captureControls, queryClient, view } = renderPanel();
    if (captureFailure === "unavailable") {
      captureControls.available = false;
    } else {
      captureControls.scopeOverride = {
        apiUrl,
        projectId: "project-1",
        threadId: "replacement-thread",
      };
    }
    const user = userEvent.setup();

    try {
      const composer = view.getByPlaceholderText(
        "Ask about the open PDFs...",
      ) as HTMLTextAreaElement;
      await user.type(composer, "Keep this draft");
      await user.click(view.getByRole("button", { name: "Send" }));
      await waitFor(() => assert.equal(captureControls.calls, 1));
      assert.equal(requests, 0);
      assert.equal(composer.value, "Keep this draft");
    } finally {
      view.unmount();
      queryClient.clear();
      globalThis.fetch = originalFetch;
    }
  });
}

test("admitted submit clears its captured pending selection and document highlights", async () => {
  const originalFetch = globalThis.fetch;
  const selection = selectionFixture("document-1", "Selected theorem");
  const runBodies: Array<Record<string, unknown>> = [];
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    if (url.pathname.endsWith("/events")) return idleEvents();
    if (request.method === "POST" && url.pathname.endsWith("/runs")) {
      const runBody = (await request.clone().json()) as Record<string, unknown>;
      runBodies.push(runBody);
      return jsonResponse(
        {
          humanMessageId: runBody.message_id,
          threadId,
        },
        { status: 202 },
      );
    }
    if (request.method === "GET" && url.pathname.endsWith("/messages")) {
      return jsonResponse([]);
    }
    return new Response("Unexpected request", { status: 500 });
  };
  const harness = renderPanel();
  const user = userEvent.setup();

  try {
    act(() => harness.setPendingSelection(selection));
    await waitFor(() => assert.equal(harness.pendingSelection, selection));
    const capturedOwner = harness.pendingEntry?.highlightOwner;
    assert.ok(capturedOwner);

    const composer = harness.view.getByPlaceholderText(
      "Ask about the open PDFs...",
    );
    await user.type(composer, "Explain the selection");
    await user.click(harness.view.getByRole("button", { name: "Send" }));

    await waitFor(() => assert.equal(harness.pendingSelection, null));
    assert.deepEqual(harness.clearedHighlightTargets, [
      {
        ownerKey: capturedOwner,
        target: { type: "viewer", viewerDocumentId: "viewer-document-1" },
      },
    ]);
    assert.equal(runBodies.length, 1);
    assert.deepEqual(runBodies[0]?.selections, [
      {
        document_id: "document-1",
        document_title: "document-1.pdf",
        pages: [
          {
            page_index: 2,
            rects: [{ x0: 10, x1: 110, y0: 20, y1: 40 }],
          },
        ],
        raw_pdf_text: "Selected theorem",
        text: "Selected theorem",
      },
    ]);
  } finally {
    harness.view.unmount();
    harness.queryClient.clear();
    globalThis.fetch = originalFetch;
  }
});

test("definitive backend rejection retains captured A/B, highlights, and draft", async (t) => {
  const originalFetch = globalThis.fetch;
  const selections = [
    selectionFixture("document-1", "Selection A"),
    selectionFixture("document-2", "Selection B"),
  ];
  t.mock.method(console, "error", () => undefined);
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    if (url.pathname.endsWith("/events")) return idleEvents();
    if (request.method === "POST" && url.pathname.endsWith("/runs")) {
      return jsonResponse(
        { detail: "invalid" },
        { status: 422, statusText: "Unprocessable Content" },
      );
    }
    if (request.method === "GET" && url.pathname.endsWith("/messages")) {
      return jsonResponse([]);
    }
    return new Response("Unexpected request", { status: 500 });
  };
  const harness = renderPanel();
  const user = userEvent.setup();

  try {
    act(() => harness.setPendingSelections(selections));
    await waitFor(() => assert.equal(harness.pendingEntries.length, 2));

    const composer = harness.view.getByPlaceholderText(
      "Ask about the open PDFs...",
    ) as HTMLTextAreaElement;
    await user.type(composer, "Rejected selection");
    await user.click(harness.view.getByRole("button", { name: "Send" }));

    await waitFor(() => assert.equal(composer.value, "Rejected selection"));
    assert.deepEqual(
      harness.pendingEntries.map(({ selection }) => selection.text),
      ["Selection A", "Selection B"],
    );
    assert.deepEqual(harness.clearedHighlightTargets, []);
  } finally {
    harness.view.unmount();
    harness.queryClient.clear();
    globalThis.fetch = originalFetch;
  }
});

test("a later pending selection survives an older admitted submit", async () => {
  const originalFetch = globalThis.fetch;
  const startResponse = createDeferred<Response>();
  const capturedSelection = selectionFixture("document-1", "Older selection");
  const newerSelection = selectionFixture("document-2", "Newer selection");
  let messageReads = 0;
  let starts = 0;
  let submittedMessageId: unknown;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    if (url.pathname.endsWith("/events")) return idleEvents();
    if (request.method === "POST" && url.pathname.endsWith("/runs")) {
      const body = (await request.clone().json()) as Record<string, unknown>;
      submittedMessageId = body.message_id;
      starts += 1;
      return startResponse.promise;
    }
    if (request.method === "GET" && url.pathname.endsWith("/messages")) {
      messageReads += 1;
      return jsonResponse([]);
    }
    return new Response("Unexpected request", { status: 500 });
  };
  const harness = renderPanel();
  const user = userEvent.setup();

  try {
    await waitFor(() => assert.equal(messageReads, 1));
    const messageReadsBeforeSubmit = messageReads;
    act(() => harness.setPendingSelection(capturedSelection));
    await waitFor(() =>
      assert.equal(harness.pendingSelection, capturedSelection),
    );
    const capturedOwner = harness.pendingEntry?.highlightOwner;
    assert.ok(capturedOwner);

    const composer = harness.view.getByPlaceholderText(
      "Ask about the open PDFs...",
    );
    await user.type(composer, "Submit the old selection");
    await user.click(harness.view.getByRole("button", { name: "Send" }));
    await waitFor(() => assert.equal(starts, 1));

    act(() => harness.appendPendingSelection(newerSelection));
    await waitFor(() => assert.equal(harness.pendingEntries.length, 2));

    await act(async () => {
      const admittedMessageId = submittedMessageId;
      assert.ok(
        typeof admittedMessageId === "string" && admittedMessageId.length > 0,
      );
      startResponse.resolve(
        jsonResponse(
          { humanMessageId: admittedMessageId, threadId },
          { status: 202 },
        ),
      );
      await startResponse.promise;
    });
    await waitFor(() =>
      assert.equal(messageReads, messageReadsBeforeSubmit + 1),
    );
    assert.equal(harness.pendingEntries.length, 1);
    assert.equal(harness.pendingEntries[0]?.rawSelection, newerSelection);
    assert.deepEqual(harness.clearedHighlightTargets, [
      {
        ownerKey: capturedOwner,
        target: { type: "viewer", viewerDocumentId: "viewer-document-1" },
      },
    ]);
  } finally {
    harness.view.unmount();
    harness.queryClient.clear();
    globalThis.fetch = originalFetch;
  }
});

test("clearing A during an A/B submit is idempotent and does not block B cleanup", async () => {
  const originalFetch = globalThis.fetch;
  const startResponse = createDeferred<Response>();
  let submittedMessageId = "";
  let starts = 0;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    if (url.pathname.endsWith("/events")) return idleEvents();
    if (request.method === "POST" && url.pathname.endsWith("/runs")) {
      starts += 1;
      submittedMessageId = (
        (await request.clone().json()) as { message_id: string }
      ).message_id;
      return startResponse.promise;
    }
    if (request.method === "GET") return jsonResponse([]);
    return new Response("Unexpected request", { status: 500 });
  };
  const harness = renderPanel();
  const user = userEvent.setup();

  try {
    act(() =>
      harness.setPendingSelections([
        selectionFixture("document-1", "Selection A"),
        selectionFixture("document-2", "Selection B"),
      ]),
    );
    const [entryA, entryB] = harness.pendingEntries;
    assert.ok(entryA);
    assert.ok(entryB);
    await user.type(
      harness.view.getByPlaceholderText("Ask about the open PDFs..."),
      "Compare",
    );
    await user.click(harness.view.getByRole("button", { name: "Send" }));
    await waitFor(() => assert.equal(starts, 1));

    act(() => harness.clearPendingEntryThroughRuntime(entryA.id));
    assert.deepEqual(
      harness.pendingEntries.map(({ id }) => id),
      [entryB.id],
    );
    startResponse.resolve(
      jsonResponse(
        { humanMessageId: submittedMessageId, threadId },
        { status: 202 },
      ),
    );
    await waitFor(() => assert.equal(harness.pendingEntries.length, 0));

    assert.equal(starts, 1);
    assert.deepEqual(
      harness.clearedHighlightTargets.map(({ ownerKey }) => ownerKey),
      [entryA.highlightOwner, entryB.highlightOwner],
    );
  } finally {
    harness.view.unmount();
    harness.queryClient.clear();
    globalThis.fetch = originalFetch;
  }
});

test("route replacement prevents an old admitted submit from clearing the replacement route selection", async () => {
  const originalFetch = globalThis.fetch;
  const startResponse = createDeferred<Response>();
  const capturedSelection = selectionFixture("document-1", "Route selection");
  let starts = 0;
  let submittedMessageId: unknown;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    if (url.pathname.endsWith("/events")) return idleEvents();
    if (request.method === "POST" && url.pathname.endsWith("/runs")) {
      const body = (await request.clone().json()) as Record<string, unknown>;
      submittedMessageId = body.message_id;
      starts += 1;
      return startResponse.promise;
    }
    if (request.method === "GET" && url.pathname.endsWith("/messages")) {
      return jsonResponse([]);
    }
    return new Response("Unexpected request", { status: 500 });
  };
  const harness = renderPanel();
  const user = userEvent.setup();
  const oldMessageKey = queryKeys.threadMessages(apiUrl, threadId);

  try {
    await waitFor(() =>
      assert.equal(
        harness.queryClient.getQueryState(oldMessageKey)?.isInvalidated,
        false,
      ),
    );
    act(() => harness.setPendingSelection(capturedSelection));
    await waitFor(() =>
      assert.equal(harness.pendingSelection, capturedSelection),
    );
    const capturedOwner = harness.pendingEntry?.highlightOwner;
    assert.ok(capturedOwner);

    const composer = harness.view.getByPlaceholderText(
      "Ask about the open PDFs...",
    );
    await user.type(composer, "Submit before route replacement");
    await user.click(harness.view.getByRole("button", { name: "Send" }));
    await waitFor(() => assert.equal(starts, 1));

    act(() => {
      harness.replaceRoute(
        new URLSearchParams({ apiUrl, projectId: "project-1" }),
      );
    });
    act(() => harness.clearPendingSelectionsThroughRuntime());
    await waitFor(() => assert.equal(harness.pendingSelection, null));
    act(() => harness.setPendingSelection(capturedSelection));
    await waitFor(() =>
      assert.equal(harness.pendingSelection, capturedSelection),
    );

    await act(async () => {
      const admittedMessageId = submittedMessageId;
      assert.ok(
        typeof admittedMessageId === "string" && admittedMessageId.length > 0,
      );
      startResponse.resolve(
        jsonResponse(
          { humanMessageId: admittedMessageId, threadId },
          { status: 202 },
        ),
      );
      await startResponse.promise;
    });
    await waitFor(() =>
      assert.equal(
        harness.queryClient.getQueryState(oldMessageKey)?.isInvalidated,
        true,
      ),
    );
    assert.equal(harness.pendingSelection, capturedSelection);
    assert.deepEqual(harness.clearedHighlightTargets, [
      {
        ownerKey: capturedOwner,
        target: { type: "viewer", viewerDocumentId: "viewer-document-1" },
      },
    ]);
  } finally {
    harness.view.unmount();
    harness.queryClient.clear();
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
  const harness = renderPanel();
  const user = userEvent.setup();

  try {
    const composer = harness.view.getByPlaceholderText(
      "Ask about the open PDFs...",
    ) as HTMLTextAreaElement;
    await user.type(composer, "  Restore me  ");
    await user.click(harness.view.getByRole("button", { name: "Send" }));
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
    harness.view.unmount();
    harness.queryClient.clear();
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
  const harness = renderPanel();
  const user = userEvent.setup();

  try {
    const composer = harness.view.getByPlaceholderText(
      "Ask about the open PDFs...",
    ) as HTMLTextAreaElement;
    await user.type(composer, "Old draft");
    await user.click(harness.view.getByRole("button", { name: "Send" }));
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
    harness.view.unmount();
    harness.queryClient.clear();
    globalThis.fetch = originalFetch;
  }
});

test("503 without the exact canonical human performs one post-error reconciliation without a second command or draft restoration", async (t) => {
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
  const harness = renderPanel();
  const user = userEvent.setup();

  try {
    // The initial thread status intentionally refreshes canonical messages.
    // Establish that connection recovery boundary before counting the one
    // ambiguity-specific lookup caused by the failed command.
    await waitFor(() => assert.equal(messageReads, 1));
    const messageReadsBeforeSubmit = messageReads;
    act(() =>
      harness.setPendingSelections([
        selectionFixture("document-1", "Selection A"),
        selectionFixture("document-2", "Selection B"),
      ]),
    );
    const composer = harness.view.getByPlaceholderText(
      "Ask about the open PDFs...",
    ) as HTMLTextAreaElement;
    await user.type(composer, "Ambiguous prompt");
    await user.click(harness.view.getByRole("button", { name: "Send" }));
    await waitFor(() =>
      assert.equal(messageReads, messageReadsBeforeSubmit + 1),
    );
    assert.equal(starts, 1);
    assert.equal(composer.value, "");
    assert.deepEqual(
      harness.pendingEntries.map(({ selection }) => selection.text),
      ["Selection A", "Selection B"],
    );
  } finally {
    harness.view.unmount();
    harness.queryClient.clear();
    globalThis.fetch = originalFetch;
  }
});

test("503 reconciled by exact human ID removes the captured A/B collection once", async (t) => {
  const originalFetch = globalThis.fetch;
  let starts = 0;
  let submittedBody: Record<string, unknown> | undefined;
  t.mock.method(console, "error", () => undefined);
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    if (url.pathname.endsWith("/events")) return idleEvents();
    if (request.method === "POST" && url.pathname.endsWith("/runs")) {
      starts += 1;
      submittedBody = (await request.clone().json()) as Record<string, unknown>;
      return jsonResponse({ detail: "service unavailable" }, { status: 503 });
    }
    if (request.method === "GET" && url.pathname.endsWith("/messages")) {
      if (!submittedBody) return jsonResponse([]);
      return jsonResponse([
        {
          content: "Ambiguous prompt",
          created_at: now,
          id: submittedBody.message_id,
          metadata_json: { selections: submittedBody.selections },
          role: "human",
          thread_id: threadId,
          updated_at: now,
        },
      ]);
    }
    return new Response("Unexpected request", { status: 500 });
  };
  const harness = renderPanel();
  const user = userEvent.setup();

  try {
    act(() =>
      harness.setPendingSelections([
        selectionFixture("document-1", "Selection A"),
        selectionFixture("document-2", "Selection B"),
      ]),
    );
    const capturedOwners = harness.pendingEntries.map(
      ({ highlightOwner }) => highlightOwner,
    );
    await user.type(
      harness.view.getByPlaceholderText("Ask about the open PDFs..."),
      "Ambiguous prompt",
    );
    await user.click(harness.view.getByRole("button", { name: "Send" }));
    await waitFor(() => assert.equal(harness.pendingEntries.length, 0));

    assert.equal(starts, 1);
    assert.deepEqual(
      harness.clearedHighlightTargets.map(({ ownerKey }) => ownerKey),
      capturedOwners,
    );
  } finally {
    harness.view.unmount();
    harness.queryClient.clear();
    globalThis.fetch = originalFetch;
  }
});

test("unexpected admitted cleanup failure is logged without replaying the command", async (t) => {
  const originalFetch = globalThis.fetch;
  let starts = 0;
  const errorLogs: unknown[][] = [];
  t.mock.method(console, "error", (...args: unknown[]) => {
    errorLogs.push(args);
  });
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
    if (request.method === "GET") return jsonResponse([]);
    return new Response("Unexpected request", { status: 500 });
  };
  const harness = renderPanel(threadId, [], true, true);
  const user = userEvent.setup();

  try {
    act(() =>
      harness.setPendingSelection(
        selectionFixture("document-1", "Selection A"),
      ),
    );
    await user.type(
      harness.view.getByPlaceholderText("Ask about the open PDFs..."),
      "Explain",
    );
    await user.click(harness.view.getByRole("button", { name: "Send" }));
    await waitFor(() => assert.equal(harness.pendingEntries.length, 0));

    assert.equal(starts, 1);
    assert.equal(
      errorLogs.some(
        ([message]) =>
          message === "Failed to clean up 1 admitted chat selections",
      ),
      true,
    );
  } finally {
    harness.view.unmount();
    harness.queryClient.clear();
    globalThis.fetch = originalFetch;
  }
});

test("edit captures the visible workspace once and sends that immutable snapshot", async () => {
  const originalFetch = globalThis.fetch;
  const captured: { editBody?: Record<string, unknown> } = {};
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    if (url.pathname.endsWith("/events")) return idleEvents();
    if (request.method === "POST" && url.pathname.endsWith("/edit")) {
      captured.editBody = (await request.clone().json()) as Record<
        string,
        unknown
      >;
      return jsonResponse(
        { humanMessageId: "human-1", threadId },
        { status: 202 },
      );
    }
    if (request.method === "GET" && url.pathname.endsWith("/messages")) {
      return jsonResponse([
        {
          content: "Question",
          created_at: now,
          id: "human-1",
          metadata_json: null,
          role: "human",
          thread_id: threadId,
          updated_at: now,
        },
        {
          content: "Answer",
          created_at: now,
          id: "assistant-1",
          metadata_json: null,
          role: "ai",
          thread_id: threadId,
          updated_at: now,
        },
      ]);
    }
    return new Response("Unexpected request", { status: 500 });
  };
  const { captureControls, queryClient, view } = renderPanel(threadId, [
    humanMessage("human-1", "Question"),
    assistantMessage("assistant-1", "Answer"),
  ]);
  const user = userEvent.setup();

  try {
    const editButton = await view.findByRole("button", { name: "Edit" });
    const humanRow = view.getByText("Question").closest(".group");
    assert.ok(humanRow instanceof HTMLElement);
    await user.click(editButton);
    const editTextbox = within(humanRow).getByRole("textbox");
    await user.clear(editTextbox);
    await user.type(editTextbox, "Updated question");
    await user.click(
      within(humanRow).getByRole("button", { name: "Submit edit" }),
    );

    await waitFor(() => assert.ok(captured.editBody));
    assert.equal(captureControls.calls, 1);
    assert.deepEqual(
      captured.editBody?.workspaceState,
      capturedWorkspacePayload,
    );
  } finally {
    view.unmount();
    queryClient.clear();
    globalThis.fetch = originalFetch;
  }
});

test("stale edit capture leaves the inline draft intact and sends no command", async (t) => {
  const originalFetch = globalThis.fetch;
  let commandCalls = 0;
  t.mock.method(console, "error", () => undefined);
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    if (url.pathname.endsWith("/events")) return idleEvents();
    if (request.method === "GET" && url.pathname.endsWith("/messages")) {
      return jsonResponse([
        {
          content: "Question",
          created_at: now,
          id: "human-1",
          metadata_json: null,
          role: "human",
          thread_id: threadId,
          updated_at: now,
        },
        {
          content: "Answer",
          created_at: now,
          id: "assistant-1",
          metadata_json: null,
          role: "ai",
          thread_id: threadId,
          updated_at: now,
        },
      ]);
    }
    if (request.method !== "GET") commandCalls += 1;
    return new Response("Unexpected request", { status: 500 });
  };
  const { captureControls, queryClient, view } = renderPanel(threadId, [
    humanMessage("human-1", "Question"),
    assistantMessage("assistant-1", "Answer"),
  ]);
  const user = userEvent.setup();

  try {
    const editButton = await view.findByRole("button", { name: "Edit" });
    const humanRow = view.getByText("Question").closest(".group");
    assert.ok(humanRow instanceof HTMLElement);
    await user.click(editButton);
    const editTextbox = within(humanRow).getByRole("textbox");
    await user.clear(editTextbox);
    await user.type(editTextbox, "Keep this edited question");
    captureControls.scopeOverride = {
      apiUrl,
      projectId: "project-1",
      threadId: "replacement-thread",
    };
    await user.click(
      within(humanRow).getByRole("button", { name: "Submit edit" }),
    );

    await waitFor(() => assert.equal(captureControls.calls, 1));
    assert.equal(commandCalls, 0);
    assert.equal(
      (within(humanRow).getByRole("textbox") as HTMLTextAreaElement).value,
      "Keep this edited question",
    );
  } finally {
    view.unmount();
    queryClient.clear();
    globalThis.fetch = originalFetch;
  }
});

test("fork captures current viewer state once instead of reading message metadata", async () => {
  const originalFetch = globalThis.fetch;
  let forkBody: Record<string, unknown> | null = null;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    if (url.pathname.endsWith("/events")) {
      return idleEvents(
        url.pathname.includes("thread-fork") ? "thread-fork" : threadId,
      );
    }
    if (request.method === "POST" && url.pathname.endsWith("/fork")) {
      forkBody = (await request.clone().json()) as Record<string, unknown>;
      return jsonResponse({
        ...threadFixture(),
        id: "thread-fork",
        workspaceState: {
          ...capturedWorkspacePayload,
          schemaVersion: 1,
        },
      });
    }
    if (request.method === "GET" && url.pathname.endsWith("/messages")) {
      if (url.pathname.includes("thread-fork")) return jsonResponse([]);
      return jsonResponse([
        {
          content: "Question",
          created_at: now,
          id: "human-1",
          metadata_json: null,
          role: "human",
          thread_id: threadId,
          updated_at: now,
        },
        {
          content: "Answer",
          created_at: now,
          id: "assistant-1",
          metadata_json: { unrelated_message_workspace: "stale" },
          role: "ai",
          thread_id: threadId,
          updated_at: now,
        },
      ]);
    }
    if (request.method === "GET") return jsonResponse([]);
    return new Response("Unexpected request", { status: 500 });
  };
  const { captureControls, queryClient, view } = renderPanel(threadId, [
    humanMessage("human-1", "Question"),
    assistantMessage("assistant-1", "Answer"),
  ]);
  const user = userEvent.setup();

  try {
    await user.click(
      await view.findByRole("button", { name: "Fork conversation" }),
    );
    await waitFor(() => assert.ok(forkBody));
    assert.equal(captureControls.calls, 1);
    assert.deepEqual(forkBody, {
      workspaceState: capturedWorkspacePayload,
    });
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
