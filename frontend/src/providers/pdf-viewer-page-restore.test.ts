import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test, type TestContext } from "node:test";
import { createElement, useEffect, useRef } from "react";
import type { ScrollCapability } from "@embedpdf/plugin-scroll";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, render, waitFor } from "@testing-library/react";
import { SearchParamsContext } from "next/dist/shared/lib/hooks-client-context.shared-runtime";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";

import type { DocumentRead } from "@/lib/backend-api";
import {
  createLocalUploadViewerDocumentSnapshot,
  createProjectViewerDocumentSnapshot,
} from "@/lib/pdf-viewer-state";
import { queryKeys } from "@/lib/query-keys";
import {
  useWorkspaceStateStore,
  type PersistedProjectWorkspaceState,
} from "@/lib/workspace-state-store";
import {
  PdfViewerProvider,
  usePdfViewerActions,
  usePdfViewerState,
} from "./PdfViewer";
import type {
  DocumentManagerCapability,
  EmbedPdfDocumentState,
  PluginRegistry,
} from "@/sections/pdf-viewer/adapter/embedpdf-capabilities";
import { createWorkspacePreferencesFromViewerState } from "@/sections/pdf-viewer/workspace/use-workspace-persistence";
import { documentFixture } from "@/sections/pdf-viewer/test-utils";
import { SelectionProvider } from "./selection";

type PageEvent = { documentId: string; pageNumber: number };

function plugin(capability: unknown): { provides: () => unknown } {
  return {
    provides: () => capability,
  };
}

function createRegistry(
  plugins: Record<string, { provides?: () => unknown } | null>,
): PluginRegistry {
  return {
    getPlugin: (name) => plugins[name],
  };
}

function createDocumentManager(): DocumentManagerCapability {
  const openDocuments = new Map<string, EmbedPdfDocumentState>();
  let activeDocumentId: string | null = null;
  const openedListeners: Array<(document: EmbedPdfDocumentState) => void> = [];
  const closedListeners: Array<(documentId: string) => void> = [];

  return {
    closeDocument: (documentId) => ({
      toPromise: async () => {
        openDocuments.delete(documentId);
        if (activeDocumentId === documentId) {
          activeDocumentId = openDocuments.keys().next().value ?? null;
        }
        closedListeners.forEach((listener) => listener(documentId));
      },
    }),
    getActiveDocumentId: () => activeDocumentId,
    getDocumentOrder: () => [...openDocuments.keys()],
    getOpenDocuments: () => [...openDocuments.values()],
    isDocumentOpen: (documentId) => openDocuments.has(documentId),
    onActiveDocumentChanged: () => () => {},
    onDocumentClosed: (listener) => {
      closedListeners.push(listener);
      return () => {};
    },
    onDocumentError: () => () => {},
    onDocumentOpened: (listener) => {
      openedListeners.push(listener);
      return () => {};
    },
    onDocumentOrderChanged: () => () => {},
    openDocumentBuffer: ({ autoActivate, documentId, name }) => ({
      toPromise: async () => {
        const id = documentId ?? "generated-document";
        const document = {
          id,
          name,
          status: "loaded",
          error: null,
        } satisfies EmbedPdfDocumentState;
        openDocuments.set(id, document);
        if (autoActivate) {
          activeDocumentId = id;
        }
        await Promise.resolve();
        openedListeners.forEach((listener) => listener(document));
      },
    }),
    setActiveDocument: (documentId) => {
      if (openDocuments.has(documentId)) {
        activeDocumentId = documentId;
      }
    },
  };
}

function createScrollHarness(): {
  scroll: ScrollCapability;
  scrollCalls: Array<{ documentId: string; pageNumber: number }>;
  triggerLayoutReady: (event: PageEvent) => void;
  triggerPageChange: (event: PageEvent) => void;
} {
  const currentPages: Record<string, number> = {};
  const layoutReadyListeners: Array<(event: PageEvent) => void> = [];
  const pageChangeListeners: Array<(event: PageEvent) => void> = [];
  const scrollCalls: Array<{ documentId: string; pageNumber: number }> = [];
  const scroll = {
    forDocument: (documentId: string) => ({
      getCurrentPage: () => currentPages[documentId] ?? 1,
      scrollToPage: ({ pageNumber }: { pageNumber: number }) => {
        currentPages[documentId] = pageNumber;
        scrollCalls.push({ documentId, pageNumber });
      },
    }),
    onLayoutReady: (listener: (event: PageEvent) => void) => {
      layoutReadyListeners.push(listener);
      return () => {};
    },
    onPageChange: (listener: (event: PageEvent) => void) => {
      pageChangeListeners.push(listener);
      return () => {};
    },
  } as unknown as ScrollCapability;

  return {
    scroll,
    scrollCalls,
    triggerLayoutReady: (event) => {
      act(() => {
        layoutReadyListeners.forEach((listener) => listener(event));
      });
    },
    triggerPageChange: (event) => {
      act(() => {
        currentPages[event.documentId] = event.pageNumber;
        pageChangeListeners.forEach((listener) => listener(event));
      });
    },
  };
}

function renderPageRestoreHarness({
  docManager,
  persistedWorkspace,
  projectDocuments,
  scroll,
}: {
  docManager: DocumentManagerCapability;
  persistedWorkspace: PersistedProjectWorkspaceState | undefined;
  projectDocuments: DocumentRead[];
  scroll: ScrollCapability;
}) {
  const projectId = "project-1";
  const apiUrl = "http://api.test";
  const queryClient = new QueryClient({
    defaultOptions: {
      mutations: { gcTime: Infinity, retry: false },
      queries: { gcTime: Infinity, retry: false, staleTime: Infinity },
    },
  });
  queryClient.setQueryData(queryKeys.projects(apiUrl), [
    { id: projectId, name: "Project 1" },
  ]);
  queryClient.setQueryData(
    queryKeys.projectDocuments(apiUrl, projectId),
    projectDocuments,
  );
  if (persistedWorkspace) {
    useWorkspaceStateStore.setState({
      activeProjectId: projectId,
      projects: {
        [projectId]: persistedWorkspace,
      },
    });
  }
  const initialSearchParams = new URLSearchParams({
    apiUrl,
    assistantId: "assistant",
    projectId,
  });
  const registry = createRegistry({
    "document-manager": plugin(docManager),
    scroll: plugin(scroll),
  });
  let controls!: {
    activateDocument: (documentId: string) => void;
    closeDocument: (documentId: string) => Promise<void>;
  };
  let state!: {
    activeViewerDocumentId: string | null;
    openDocuments: ReturnType<typeof usePdfViewerState>["viewerState"]["documents"];
    openViewerDocumentIds: string[];
    pageByViewerDocumentId: Record<string, number>;
  };

  function PdfViewerProbe() {
    const actions = usePdfViewerActions();
    const pdfState = usePdfViewerState();
    const readyRef = useRef(false);
    state = {
      activeViewerDocumentId: pdfState.viewerState.activeDocumentId,
      openDocuments: pdfState.viewerState.documents,
      openViewerDocumentIds: pdfState.viewerState.openDocumentIds,
      pageByViewerDocumentId: pdfState.currentPageByDocument,
    };
    controls = {
      activateDocument: actions.activateDocument,
      closeDocument: actions.closeDocument,
    };
    useEffect(() => {
      let cancelled = false;
      queueMicrotask(() => {
        if (cancelled || readyRef.current) {
          return;
        }
        readyRef.current = true;
        actions.onViewerReady(registry);
      });
      return () => {
        cancelled = true;
      };
    }, [actions]);
    return null;
  }

  function PageRestoreRoot({ searchParams }: { searchParams: URLSearchParams }) {
    return createElement(NuqsTestingAdapter, {
      children: createElement(QueryClientProvider, {
        children: createElement(SearchParamsContext.Provider, {
          children: createElement(
            "div",
            { hidden: true },
            createElement(
              SelectionProvider,
              null,
              createElement(
                PdfViewerProvider,
                null,
                createElement(PdfViewerProbe),
              ),
            ),
          ),
          value: searchParams,
        }),
        client: queryClient,
      }),
      hasMemory: true,
      resetUrlUpdateQueueOnMount: false,
      searchParams,
    });
  }

  render(createElement(PageRestoreRoot, { searchParams: initialSearchParams }));

  return {
    activateDocument: (documentId: string) => {
      act(() => {
        controls.activateDocument(documentId);
      });
    },
    closeDocument: async (documentId: string) => {
      await act(async () => {
        await controls.closeDocument(documentId);
      });
    },
    getState: () => state,
  };
}

function installPdfFetch(t: TestContext) {
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async () =>
    new Response(new Uint8Array([1, 2, 3]), { status: 200 });
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
}

test("restored backend page ignores immediate stale page-one reports and persists later page changes", async (t) => {
  installPdfFetch(t);
  useWorkspaceStateStore.setState({
    activeProjectId: "project-1",
    projects: {
      "project-1": {
        activeDocumentId: "backend-doc",
        openDocumentIds: ["backend-doc"],
        pageByDocumentId: { "backend-doc": 4 },
        updatedAt: "2026-01-01T00:00:00.000Z",
      },
    },
  });
  const docManager = createDocumentManager();
  const scroll = createScrollHarness();
  const harness = renderPageRestoreHarness({
    docManager,
    persistedWorkspace: useWorkspaceStateStore.getState().projects["project-1"],
    projectDocuments: [documentFixture("backend-doc")],
    scroll: scroll.scroll,
  });

  await waitFor(() => {
    assert.deepEqual(harness.getState().openViewerDocumentIds, ["backend-doc"]);
    assert.equal(harness.getState().activeViewerDocumentId, "backend-doc");
    assert.equal(harness.getState().pageByViewerDocumentId["backend-doc"], 4);
  });
  assert.deepEqual(scroll.scrollCalls, [
    { documentId: "backend-doc", pageNumber: 4 },
  ]);

  scroll.triggerPageChange({ documentId: "backend-doc", pageNumber: 1 });

  await waitFor(() => {
    assert.equal(harness.getState().pageByViewerDocumentId["backend-doc"], 4);
    assert.equal(
      useWorkspaceStateStore.getState().projects["project-1"]?.pageByDocumentId[
        "backend-doc"
      ],
      4,
    );
  });

  scroll.triggerPageChange({ documentId: "backend-doc", pageNumber: 2 });

  await waitFor(() => {
    assert.equal(harness.getState().pageByViewerDocumentId["backend-doc"], 2);
    assert.equal(
      useWorkspaceStateStore.getState().projects["project-1"]?.pageByDocumentId[
        "backend-doc"
      ],
      2,
    );
  });
});

test("layout-ready restore keeps the persisted target page as public viewer state", async (t) => {
  installPdfFetch(t);
  useWorkspaceStateStore.setState({
    activeProjectId: "project-1",
    projects: {
      "project-1": {
        activeDocumentId: "backend-doc",
        openDocumentIds: ["backend-doc"],
        pageByDocumentId: { "backend-doc": 5 },
        updatedAt: "2026-01-01T00:00:00.000Z",
      },
    },
  });
  const docManager = createDocumentManager();
  const scroll = createScrollHarness();
  const harness = renderPageRestoreHarness({
    docManager,
    persistedWorkspace: useWorkspaceStateStore.getState().projects["project-1"],
    projectDocuments: [documentFixture("backend-doc")],
    scroll: scroll.scroll,
  });

  await waitFor(() => {
    assert.deepEqual(harness.getState().openViewerDocumentIds, ["backend-doc"]);
  });

  scroll.triggerLayoutReady({ documentId: "backend-doc", pageNumber: 1 });

  await waitFor(() => {
    assert.equal(harness.getState().pageByViewerDocumentId["backend-doc"], 5);
    assert.equal(
      useWorkspaceStateStore.getState().projects["project-1"]?.pageByDocumentId[
        "backend-doc"
      ],
      5,
    );
  });
  assert.equal(
    scroll.scrollCalls.some(
      (call) => call.documentId === "backend-doc" && call.pageNumber === 5,
    ),
    true,
  );
});

test("closed backend documents ignore late public page reports", async (t) => {
  installPdfFetch(t);
  useWorkspaceStateStore.setState({
    activeProjectId: "project-1",
    projects: {
      "project-1": {
        activeDocumentId: "backend-doc",
        openDocumentIds: ["backend-doc"],
        pageByDocumentId: { "backend-doc": 4 },
        updatedAt: "2026-01-01T00:00:00.000Z",
      },
    },
  });
  const docManager = createDocumentManager();
  const scroll = createScrollHarness();
  const harness = renderPageRestoreHarness({
    docManager,
    persistedWorkspace: useWorkspaceStateStore.getState().projects["project-1"],
    projectDocuments: [documentFixture("backend-doc")],
    scroll: scroll.scroll,
  });

  await waitFor(() => {
    assert.deepEqual(harness.getState().openViewerDocumentIds, ["backend-doc"]);
    assert.equal(harness.getState().activeViewerDocumentId, "backend-doc");
    assert.equal(harness.getState().pageByViewerDocumentId["backend-doc"], 4);
  });

  await harness.closeDocument("backend-doc");
  scroll.triggerPageChange({ documentId: "backend-doc", pageNumber: 9 });

  await waitFor(() => {
    assert.deepEqual(harness.getState().openViewerDocumentIds, []);
    assert.equal(harness.getState().openDocuments["backend-doc"], undefined);
    assert.equal(
      harness.getState().pageByViewerDocumentId["backend-doc"],
      undefined,
    );
    assert.deepEqual(
      useWorkspaceStateStore.getState().projects["project-1"]
        ?.pageByDocumentId ?? {},
      {},
    );
  });
});

test("workspace preferences record pages only for backend project documents", () => {
  const preferences = createWorkspacePreferencesFromViewerState({
    currentPageByDocument: {
      "backend-doc": 3,
      "failed-local-preview": 7,
      "local-viewer-doc": 6,
    },
    localUploadBackendDocumentIds: {
      "local-viewer-doc": "uploaded-backend-doc",
    },
    projectDocuments: [
      documentFixture("backend-doc"),
      documentFixture("uploaded-backend-doc"),
    ],
    viewerState: {
      activeDocumentId: "failed-local-preview",
      openDocumentIds: [
        "failed-local-preview",
        "backend-doc",
        "local-viewer-doc",
      ],
      documents: {
        "backend-doc": createProjectViewerDocumentSnapshot({
          id: "backend-doc",
          name: "Backend.pdf",
          status: "loaded",
          error: null,
        }),
        "failed-local-preview": createLocalUploadViewerDocumentSnapshot({
          viewerId: "failed-local-preview",
          name: "Failed Local.pdf",
          status: "error",
          error: "Upload failed",
        }),
        "local-viewer-doc": createLocalUploadViewerDocumentSnapshot({
          viewerId: "local-viewer-doc",
          name: "Uploaded Local.pdf",
          status: "loaded",
          error: null,
        }),
      },
    },
  });

  assert.deepEqual(preferences.openDocumentIds, [
    "backend-doc",
    "uploaded-backend-doc",
  ]);
  assert.equal(preferences.activeDocumentId, "backend-doc");
  assert.deepEqual(preferences.pageByDocumentId, {
    "backend-doc": 3,
    "uploaded-backend-doc": 6,
  });
});
