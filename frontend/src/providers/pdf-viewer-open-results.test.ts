import assert from "node:assert/strict";
import { test } from "node:test";
import {
  createElement,
  type Dispatch,
  type RefObject,
  type SetStateAction,
} from "react";
import type { ScrollCapability } from "@embedpdf/plugin-scroll";
import type { ViewportCapability } from "@embedpdf/plugin-viewport";
import { renderToString } from "react-dom/server";
import { toast, type ToastT } from "sonner";

import type {
  ExtractionPipelineSettings,
  ProjectRead,
} from "@/lib/backend-api";
import {
  applyViewerActiveDocument,
  createLocalUploadViewerDocumentSnapshot,
  createProjectViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import { useWorkspaceStateStore } from "@/lib/workspace-state-store";
import { ensureBackendDocumentOpen } from "./pdf-viewer/backend-document-open";
import type {
  AnnotationAutosaveCapabilities,
  AnnotationCapability,
  DocumentManagerCapability,
  ExportCapability,
  PluginRegistry,
} from "./pdf-viewer/embedpdf-capabilities";
import type { BackendDocumentOpenResult } from "./pdf-viewer/backend-document-open";
import type { ClearDocumentHighlightsTarget } from "./pdf-viewer/types";
import { useBackendDocumentOpen } from "./pdf-viewer/use-backend-document-open";
import { useDocumentHighlightActions } from "./pdf-viewer/use-document-highlight-actions";
import { useLocalUploadActions } from "./pdf-viewer/use-local-upload-actions";
import { useViewerDocumentControls } from "./pdf-viewer/use-viewer-document-controls";
import { useViewerRegistry } from "./pdf-viewer/use-viewer-registry";
import {
  createUploadTestQueryClient,
  renderWithQueryClient,
} from "./pdf-viewer-local-upload-test-harness";
import {
  createDeferred,
  createRef,
  documentFixture,
  waitFor,
} from "./pdf-viewer-test-utils";

function extractionSettingsFixture(): ExtractionPipelineSettings {
  return {
    apiKey: "",
    baseUrl: "",
    model: "",
    provider: "",
  };
}

function lastToast(): ToastT {
  const toastEntry = toast.getToasts().at(-1);
  assert.ok(toastEntry);
  assert.equal("dismiss" in toastEntry, false);
  return toastEntry;
}

function createDocumentManager(
  overrides: Partial<DocumentManagerCapability> = {},
): DocumentManagerCapability {
  return {
    closeDocument: () => ({ toPromise: async () => undefined }),
    getActiveDocumentId: () => null,
    getDocumentOrder: () => [],
    getOpenDocuments: () => [],
    isDocumentOpen: () => false,
    onActiveDocumentChanged: () => () => {},
    onDocumentClosed: () => () => {},
    onDocumentError: () => () => {},
    onDocumentOpened: () => () => {},
    onDocumentOrderChanged: () => () => {},
    openDocumentBuffer: () => ({ toPromise: async () => undefined }),
    setActiveDocument: () => {},
    ...overrides,
  };
}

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

type OpenActionsControls = ReturnType<typeof useBackendDocumentOpen> &
  ReturnType<typeof useLocalUploadActions> &
  ReturnType<typeof useViewerDocumentControls>;

function createOpenActionsHarness(options: {
  bufferCacheRef?: RefObject<Map<string, ArrayBuffer>>;
  clearAnnotationAutosaveState?: (documentId: string) => void;
  clearDocumentHighlights?: (target: ClearDocumentHighlightsTarget) => void;
  clearDocumentPageRestoreRuntime?: (documentId: string) => void;
  docManager: DocumentManagerCapability;
  initialViewerState?: ViewerState;
  isProjectCurrent?: () => boolean;
  openingPromisesRef?: RefObject<
    Map<string, Promise<BackendDocumentOpenResult>>
  >;
  selectedDocumentIds?: string[][];
  syncFromManager?: () => void;
}): {
  bufferCacheRef: RefObject<Map<string, ArrayBuffer>>;
  controls: OpenActionsControls;
  getViewerState: () => ViewerState;
  openingPromisesRef: RefObject<
    Map<string, Promise<BackendDocumentOpenResult>>
  >;
  selectedDocumentIds: string[][];
  syncViewerStoreRefs: () => void;
} {
  let viewerState: ViewerState = options.initialViewerState ?? {
    activeDocumentId: null,
    openDocumentIds: [],
    documents: {},
  };
  const viewerDocumentsRef = createRef(viewerState.documents);
  const viewerStateRef = createRef(viewerState);
  const syncViewerStoreRefs = () => {
    viewerState = useWorkspaceStateStore.getState().viewerState;
    viewerStateRef.current = viewerState;
    viewerDocumentsRef.current = viewerState.documents;
  };
  const bufferCacheRef =
    options.bufferCacheRef ?? createRef(new Map<string, ArrayBuffer>());
  const closedViewerDocumentCleanupVersionsRef = createRef(
    new Map<string, number>(),
  );
  const openingPromisesRef =
    options.openingPromisesRef ??
    createRef(new Map<string, Promise<BackendDocumentOpenResult>>());
  const selectedDocumentIds = options.selectedDocumentIds ?? [];
  let controls!: OpenActionsControls;
  useWorkspaceStateStore.setState({
    viewerState,
    localUploadsById: {},
  });
  syncViewerStoreRefs();

  function Harness() {
    const docManagerRef = createRef(options.docManager);
    const isAdapterGenerationCurrent = () =>
      options.isProjectCurrent ? options.isProjectCurrent() : true;
    const syncFromManager = options.syncFromManager ?? (() => {});
    const backendControls = useBackendDocumentOpen({
      apiUrl: "http://api.test",
      docManagerRef,
      getAdapterGeneration: () => 1,
      isAdapterGenerationCurrent,
      openingPromisesRef,
      setSelectedDocumentIds: (documentIds) => {
        selectedDocumentIds.push(documentIds);
      },
      syncFromManager,
      syncViewerStoreRefs,
      viewerDocumentsRef,
    });
    const localControls = useLocalUploadActions({
      apiUrl: "http://api.test",
      activateProject: () => {},
      bufferCacheRef,
      createProject: async () => ({ id: "project-1" }) as ProjectRead,
      docManagerRef,
      extractionSettings: extractionSettingsFixture(),
      getAdapterGeneration: () => 1,
      getCurrentProjectId: () => "project-1",
      isAdapterGenerationCurrent,
      projectId: "project-1",
      setSelectedDocumentIds: (documentIds) => {
        selectedDocumentIds.push(documentIds);
      },
      syncFromManager,
      syncViewerStoreRefs,
      viewerDocumentsRef,
      waitForDocumentManager: async () => options.docManager,
    });
    const documentControls = useViewerDocumentControls({
      bufferCacheRef,
      clearAnnotationAutosaveState:
        options.clearAnnotationAutosaveState ?? (() => {}),
      clearDocumentHighlights: options.clearDocumentHighlights ?? (() => {}),
      clearDocumentPageRestoreRuntime:
        options.clearDocumentPageRestoreRuntime ?? (() => {}),
      closedViewerDocumentCleanupVersionsRef,
      docManagerRef,
      projectId: "project-1",
      syncFromManager,
      syncViewerStoreRefs,
      viewerDocumentsRef,
      viewerStateRef,
    });
    controls = { ...backendControls, ...localControls, ...documentControls };
    return null;
  }

  renderWithQueryClient(createUploadTestQueryClient(), createElement(Harness));

  return {
    bufferCacheRef,
    controls,
    getViewerState: () => viewerState,
    openingPromisesRef,
    selectedDocumentIds,
    syncViewerStoreRefs,
  };
}

test("ensureBackendDocumentOpen propagates pdf fetch failures without viewer-missing inference", async () => {
  const result = await ensureBackendDocumentOpen({
    backendDocumentId: "backend-doc",
    docManager: createDocumentManager(),
    getViewerDocuments: () => ({}),
    openBackendDocument: async () => ({
      ok: false,
      reason: "pdf-fetch-failed",
      message: "PDF unavailable",
    }),
    projectDocuments: [documentFixture("backend-doc")],
  });

  assert.deepEqual(result, {
    ok: false,
    reason: "pdf-fetch-failed",
    message: "PDF unavailable",
  });
});

test("ensureBackendDocumentOpen propagates viewer open failures without viewer-missing inference", async () => {
  const result = await ensureBackendDocumentOpen({
    backendDocumentId: "backend-doc",
    docManager: createDocumentManager(),
    getViewerDocuments: () => ({}),
    openBackendDocument: async () => ({
      ok: false,
      reason: "viewer-open-failed",
      message: "Viewer rejected PDF",
    }),
    projectDocuments: [documentFixture("backend-doc")],
  });

  assert.deepEqual(result, {
    ok: false,
    reason: "viewer-open-failed",
    message: "Viewer rejected PDF",
  });
});

test("ensureBackendDocumentOpen propagates open-in-progress without viewer-missing inference", async () => {
  const result = await ensureBackendDocumentOpen({
    backendDocumentId: "backend-doc",
    docManager: createDocumentManager(),
    getViewerDocuments: () => ({}),
    openBackendDocument: async () => ({
      ok: false,
      reason: "open-in-progress",
      message: "Document is already opening.",
    }),
    projectDocuments: [documentFixture("backend-doc")],
  });

  assert.deepEqual(result, {
    ok: false,
    reason: "open-in-progress",
    message: "Document is already opening.",
  });
});

test("ensureBackendDocumentOpen reserves viewer-document-missing for successful opens without a mapping", async () => {
  const result = await ensureBackendDocumentOpen({
    backendDocumentId: "backend-doc",
    docManager: createDocumentManager({
      getDocumentOrder: () => ["backend-doc"],
    }),
    getViewerDocuments: () => ({}),
    openBackendDocument: async () => ({
      ok: true,
      status: "opened",
      viewerDocumentId: "backend-doc",
    }),
    projectDocuments: [documentFixture("backend-doc")],
  });

  assert.deepEqual(result, {
    ok: false,
    reason: "viewer-document-missing",
    message: "Document is not available in the PDF viewer.",
  });
});

test("citation highlighting stops after explicit backend open failure", async () => {
  const toastCount = toast.getToasts().length;
  const activeDocumentIds: string[] = [];
  const clearedTargets: ClearDocumentHighlightsTarget[] = [];
  const scrolledDocumentIds: string[] = [];
  const annotationRefs: string[] = [];
  const highlightRefDocumentIds: string[] = [];
  let viewerState: ViewerState = {
    activeDocumentId: null,
    openDocumentIds: [],
    documents: {},
  };
  const viewerDocumentsRef = createRef(viewerState.documents);
  const setViewerState: Dispatch<SetStateAction<ViewerState>> = (action) => {
    viewerState = typeof action === "function" ? action(viewerState) : action;
    viewerDocumentsRef.current = viewerState.documents;
  };
  const docManager = createDocumentManager({
    setActiveDocument: (documentId) => {
      activeDocumentIds.push(documentId);
    },
  });
  const annotation = {
    forDocument: () => ({
      createAnnotation: () => {
        annotationRefs.push("created");
      },
    }),
  } as unknown as AnnotationCapability;
  const scroll = {
    forDocument: (documentId: string) => ({
      scrollToPage: () => {
        scrolledDocumentIds.push(documentId);
      },
    }),
  } as unknown as ScrollCapability;
  let controls!: ReturnType<typeof useDocumentHighlightActions>;

  function Harness() {
    controls = useDocumentHighlightActions({
      annotationRef: createRef<AnnotationCapability | null>(annotation),
      clearDocumentHighlights: (target) => {
        clearedTargets.push(target);
      },
      docManagerRef: createRef(docManager),
      openBackendDocument: async () => ({
        ok: false,
        reason: "pdf-fetch-failed",
        message: "PDF unavailable",
      }),
      projectDocumentsRef: createRef([documentFixture("backend-doc")]),
      scrollRef: createRef(scroll),
      setActiveViewerDocument: (documentId) => {
        setViewerState((current) =>
          applyViewerActiveDocument(current, documentId),
        );
      },
      setDocumentHighlightRefs: (documentId) => {
        highlightRefDocumentIds.push(documentId);
      },
      viewerDocumentsRef,
    });
    return null;
  }

  renderToString(createElement(Harness));

  await controls.highlightBackendDocumentRegions("backend-doc", [
    { page_index: 0, bbox_2d: [1, 2, 3, 4] },
  ]);

  assert.deepEqual(activeDocumentIds, []);
  assert.deepEqual(clearedTargets, []);
  assert.deepEqual(scrolledDocumentIds, []);
  assert.deepEqual(annotationRefs, []);
  assert.deepEqual(highlightRefDocumentIds, []);
  assert.equal(viewerState.activeDocumentId, null);
  assert.equal(toast.getToasts().length, toastCount + 1);
  const toastEntry = lastToast();
  assert.equal(toastEntry.title, "Failed to open PDF");
  assert.equal(toastEntry.description, "PDF unavailable");
});

test("openBackendDocument returns pdf-fetch-failed before viewer open is attempted", async (t) => {
  const originalFetch = globalThis.fetch;
  const consoleError = t.mock.method(console, "error", () => {});
  globalThis.fetch = async () => {
    throw new Error("PDF unavailable");
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  let openBufferCalls = 0;
  const { controls, getViewerState, openingPromisesRef } =
    createOpenActionsHarness({
      docManager: createDocumentManager({
        openDocumentBuffer: () => {
          openBufferCalls += 1;
          return { toPromise: async () => undefined };
        },
      }),
    });

  const result = await controls.openBackendDocument(
    documentFixture("backend-doc"),
  );

  assert.deepEqual(result, {
    ok: false,
    reason: "pdf-fetch-failed",
    message: "PDF unavailable",
  });
  assert.equal(openBufferCalls, 0);
  assert.equal(openingPromisesRef.current.has("backend-doc"), false);
  assert.equal(getViewerState().documents["backend-doc"]?.status, "error");
  assert.equal(
    getViewerState().documents["backend-doc"]?.error,
    "PDF unavailable",
  );
  assert.equal(consoleError.mock.callCount(), 1);
});

test("openBackendDocument returns viewer-open-failed after successful PDF fetch", async (t) => {
  const originalFetch = globalThis.fetch;
  const consoleError = t.mock.method(console, "error", () => {});
  let fetchCalls = 0;
  globalThis.fetch = async () => {
    fetchCalls += 1;
    return new Response(new Uint8Array([1, 2, 3]), { status: 200 });
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  let openBufferCalls = 0;
  const { controls, getViewerState, openingPromisesRef } =
    createOpenActionsHarness({
      docManager: createDocumentManager({
        openDocumentBuffer: () => {
          openBufferCalls += 1;
          return {
            toPromise: async () => {
              throw new Error("Viewer rejected PDF");
            },
          };
        },
      }),
    });

  const result = await controls.openBackendDocument(
    documentFixture("backend-doc"),
  );

  assert.deepEqual(result, {
    ok: false,
    reason: "viewer-open-failed",
    message: "Viewer rejected PDF",
  });
  assert.equal(fetchCalls, 1);
  assert.equal(openBufferCalls, 1);
  assert.equal(openingPromisesRef.current.has("backend-doc"), false);
  assert.equal(getViewerState().documents["backend-doc"]?.status, "error");
  assert.equal(
    getViewerState().documents["backend-doc"]?.error,
    "Viewer rejected PDF",
  );
  assert.equal(consoleError.mock.callCount(), 1);
});

test("openBackendDocument keeps successful open result when post-open sync throws", async (t) => {
  const originalFetch = globalThis.fetch;
  const consoleError = t.mock.method(console, "error", () => {});
  globalThis.fetch = async () =>
    new Response(new Uint8Array([1, 2, 3]), { status: 200 });
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  let openBufferCalls = 0;
  const { controls, getViewerState, openingPromisesRef } =
    createOpenActionsHarness({
      docManager: createDocumentManager({
        openDocumentBuffer: () => {
          openBufferCalls += 1;
          return { toPromise: async () => undefined };
        },
      }),
      syncFromManager: () => {
        throw new Error("Manager sync failed");
      },
    });

  const result = await controls.openBackendDocument(
    documentFixture("backend-doc"),
  );

  assert.deepEqual(result, {
    ok: true,
    status: "opened",
    viewerDocumentId: "backend-doc",
  });
  assert.equal(openBufferCalls, 1);
  assert.equal(openingPromisesRef.current.has("backend-doc"), false);
  assert.notEqual(getViewerState().documents["backend-doc"]?.status, "error");
  assert.equal(getViewerState().documents["backend-doc"]?.error, null);
  assert.equal(consoleError.mock.callCount(), 1);
});

test("openBackendDocument dedupes concurrent opens with a shared promise", async (t) => {
  const originalFetch = globalThis.fetch;
  let fetchCalls = 0;
  const pdfResponse = createDeferred<Response>();
  globalThis.fetch = async () => {
    fetchCalls += 1;
    return pdfResponse.promise;
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  let openBufferCalls = 0;
  let opened = false;
  const { controls, getViewerState, openingPromisesRef } =
    createOpenActionsHarness({
      docManager: createDocumentManager({
        isDocumentOpen: (documentId) => opened && documentId === "backend-doc",
        openDocumentBuffer: () => {
          openBufferCalls += 1;
          return {
            toPromise: async () => {
              opened = true;
            },
          };
        },
      }),
    });

  const firstOpen = controls.openBackendDocument(
    documentFixture("backend-doc"),
  );
  await waitFor(() => assert.equal(fetchCalls, 1));
  const secondOpen = controls.openBackendDocument(
    documentFixture("backend-doc"),
  );
  assert.equal(openingPromisesRef.current.has("backend-doc"), true);
  pdfResponse.resolve(new Response(new Uint8Array([1, 2, 3]), { status: 200 }));

  assert.deepEqual(await Promise.all([firstOpen, secondOpen]), [
    {
      ok: true,
      status: "opened",
      viewerDocumentId: "backend-doc",
    },
    {
      ok: true,
      status: "opened",
      viewerDocumentId: "backend-doc",
    },
  ]);
  assert.equal(fetchCalls, 1);
  assert.equal(openBufferCalls, 1);
  assert.equal(openingPromisesRef.current.has("backend-doc"), false);
  assert.notEqual(getViewerState().documents["backend-doc"], undefined);
});

test("openDocument keeps UI-safe fetch failure behavior", async (t) => {
  const originalFetch = globalThis.fetch;
  t.mock.method(console, "error", () => {});
  const toastCount = toast.getToasts().length;
  globalThis.fetch = async () => {
    throw new Error("PDF unavailable");
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  const { controls, getViewerState } = createOpenActionsHarness({
    docManager: createDocumentManager(),
  });

  await assert.doesNotReject(() =>
    controls.openDocument(documentFixture("backend-doc")),
  );

  assert.equal(getViewerState().documents["backend-doc"]?.status, "error");
  assert.equal(
    getViewerState().documents["backend-doc"]?.error,
    "PDF unavailable",
  );
  assert.equal(toast.getToasts().length, toastCount + 1);
  const toastEntry = lastToast();
  assert.equal(toastEntry.title, "Failed to open PDF");
  assert.equal(toastEntry.description, "PDF unavailable");
});

test("openDocument remains UI-safe when sync throws in already-open handling", async (t) => {
  const consoleError = t.mock.method(console, "error", () => {});
  const { controls } = createOpenActionsHarness({
    docManager: createDocumentManager({
      isDocumentOpen: () => true,
    }),
    syncFromManager: () => {
      throw new Error("Manager sync failed");
    },
  });

  await assert.doesNotReject(() =>
    controls.openDocument(documentFixture("backend-doc")),
  );
  assert.equal(consoleError.mock.callCount(), 1);
});

test("openDocument remains UI-safe when sync throws during fetch-failure handling", async (t) => {
  const originalFetch = globalThis.fetch;
  const consoleError = t.mock.method(console, "error", () => {});
  globalThis.fetch = async () => {
    throw new Error("PDF unavailable");
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  const { controls } = createOpenActionsHarness({
    docManager: createDocumentManager(),
    syncFromManager: () => {
      throw new Error("Manager sync failed");
    },
  });

  await assert.doesNotReject(() =>
    controls.openDocument(documentFixture("backend-doc")),
  );
  assert.equal(consoleError.mock.callCount(), 2);
});

test("openDocument remains UI-safe when sync throws during viewer-open failure handling", async (t) => {
  const originalFetch = globalThis.fetch;
  const consoleError = t.mock.method(console, "error", () => {});
  globalThis.fetch = async () =>
    new Response(new Uint8Array([1, 2, 3]), { status: 200 });
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  const { controls } = createOpenActionsHarness({
    docManager: createDocumentManager({
      openDocumentBuffer: () => ({
        toPromise: async () => {
          throw new Error("Viewer rejected PDF");
        },
      }),
    }),
    syncFromManager: () => {
      throw new Error("Manager sync failed");
    },
  });

  await assert.doesNotReject(() =>
    controls.openDocument(documentFixture("backend-doc")),
  );
  assert.equal(consoleError.mock.callCount(), 2);
});

test("openLocalDocument marks viewer document errored when local viewer open fails", async () => {
  const toastCount = toast.getToasts().length;
  const { controls, getViewerState } = createOpenActionsHarness({
    docManager: createDocumentManager({
      openDocumentBuffer: () => ({
        toPromise: async () => {
          throw new Error("Viewer rejected local PDF");
        },
      }),
    }),
  });

  await assert.doesNotReject(() =>
    controls.openLocalDocument(
      new File(["pdf"], "Broken Local.pdf", { type: "application/pdf" }),
    ),
  );

  const documents = Object.values(getViewerState().documents);
  assert.equal(documents.length, 1);
  const [document] = documents;
  assert.ok(document);
  if (document.source !== "local-upload") {
    throw new Error(`Expected local upload document, got ${document.source}`);
  }
  assert.equal(document.status, "error");
  assert.equal(document.error, "Viewer rejected local PDF");
  if (document.upload.status !== "error") {
    throw new Error(`Expected upload error, got ${document.upload.status}`);
  }
  assert.equal(document.upload.message, "Viewer rejected local PDF");
  assert.equal(toast.getToasts().length, toastCount + 1);
  const toastEntry = lastToast();
  assert.equal(toastEntry.title, "Failed to open PDF");
  assert.equal(toastEntry.description, "Viewer rejected local PDF");
});

test("closeDocument remains UI-safe when sync throws after manager close", async (t) => {
  const consoleError = t.mock.method(console, "error", () => {});
  const bufferCacheRef = createRef(
    new Map<string, ArrayBuffer>([["backend-doc", new ArrayBuffer(3)]]),
  );
  let closeCalls = 0;
  const { controls } = createOpenActionsHarness({
    bufferCacheRef,
    docManager: createDocumentManager({
      closeDocument: (documentId) => ({
        toPromise: async () => {
          closeCalls += 1;
          assert.equal(documentId, "backend-doc");
        },
      }),
      isDocumentOpen: (documentId) => documentId === "backend-doc",
    }),
    initialViewerState: {
      activeDocumentId: "backend-doc",
      openDocumentIds: ["backend-doc"],
      documents: {
        "backend-doc": createProjectViewerDocumentSnapshot({
          id: "backend-doc",
          name: "backend-doc.pdf",
          status: "loaded",
          error: null,
        }),
      },
    },
    syncFromManager: () => {
      throw new Error("Manager sync failed");
    },
  });

  await assert.doesNotReject(() => controls.closeDocument("backend-doc"));

  assert.equal(closeCalls, 1);
  assert.equal(bufferCacheRef.current.has("backend-doc"), false);
  assert.equal(consoleError.mock.callCount(), 1);
});

test("closeDocument skips fallback cleanup when manager close emits adapter close event", async () => {
  const documentId = "backend-doc";
  const bufferCacheRef = createRef(
    new Map<string, ArrayBuffer>([[documentId, new ArrayBuffer(3)]]),
  );
  const closedViewerDocumentCleanupVersionsRef = createRef(
    new Map<string, number>(),
  );
  const clearedHighlights: ClearDocumentHighlightsTarget[] = [];
  const clearedAutosave: string[] = [];
  const clearedPageRuntime: string[] = [];
  let open = true;
  let closeCalls = 0;
  let manualFallbackSyncCalls = 0;
  let syncViewerStoreRefCalls = 0;
  let closedListener: ((closedDocumentId: string) => void) | null = null;
  const initialViewerState: ViewerState = {
    activeDocumentId: documentId,
    openDocumentIds: [documentId],
    documents: {
      [documentId]: createProjectViewerDocumentSnapshot({
        id: documentId,
        name: "backend-doc.pdf",
        status: "loaded",
        error: null,
      }),
    },
  };
  const viewerStateRef = createRef(initialViewerState);
  const viewerDocumentsRef = createRef(initialViewerState.documents);
  const syncViewerStoreRefs = () => {
    syncViewerStoreRefCalls += 1;
    const viewerState = useWorkspaceStateStore.getState().viewerState;
    viewerStateRef.current = viewerState;
    viewerDocumentsRef.current = viewerState.documents;
  };
  const docManager = createDocumentManager({
    closeDocument: (closedDocumentId) => ({
      toPromise: async () => {
        closeCalls += 1;
        assert.equal(closedDocumentId, documentId);
        open = false;
        const notifyClosed = closedListener;
        assert.ok(notifyClosed);
        notifyClosed(closedDocumentId);
      },
    }),
    getActiveDocumentId: () => (open ? documentId : null),
    getDocumentOrder: () => (open ? [documentId] : []),
    getOpenDocuments: () =>
      open
        ? [
            {
              id: documentId,
              name: "backend-doc.pdf",
              status: "loaded",
              error: null,
            },
          ]
        : [],
    isDocumentOpen: (candidateId) => open && candidateId === documentId,
    onDocumentClosed: (listener) => {
      closedListener = listener;
      return () => {};
    },
  });
  const registry = createRegistry({
    "document-manager": plugin(docManager),
  });
  let registryControls!: ReturnType<typeof useViewerRegistry>;
  let documentControls!: ReturnType<typeof useViewerDocumentControls>;
  useWorkspaceStateStore.setState({
    viewerState: initialViewerState,
    currentPageByDocument: { [documentId]: 7 },
    projects: {
      "project-1": {
        openDocumentIds: [documentId],
        activeDocumentId: documentId,
        pageByDocumentId: { [documentId]: 7 },
        updatedAt: "2026-01-01T00:00:00.000Z",
      },
    },
  });

  function Harness() {
    const docManagerRef = createRef<DocumentManagerCapability | null>(null);
    registryControls = useViewerRegistry({
      annotationAutosaveRef: createRef<AnnotationAutosaveCapabilities | null>(
        null,
      ),
      annotationRef: createRef<AnnotationCapability | null>(null),
      clearAnnotationAutosaveState: (closedDocumentId) => {
        clearedAutosave.push(closedDocumentId);
      },
      clearDocumentPageRestoreRuntime: (closedDocumentId) => {
        clearedPageRuntime.push(closedDocumentId);
      },
      clearDocumentHighlights: (target) => {
        clearedHighlights.push(target);
      },
      closedViewerDocumentCleanupVersionsRef,
      docManagerRef,
      exportRef: createRef<ExportCapability | null>(null),
      handleDocumentPageChange: () => {},
      hydratedProjectRef: createRef<string | null>(null),
      projectId: "project-1",
      restorePendingDocumentPage: () => false,
      scheduleAnnotationAutosave: () => {},
      scrollRef: createRef<ScrollCapability | null>(null),
      seedDocumentCurrentPage: () => {},
      selectedDocumentIdsLengthRef: createRef(0),
      setIsReady: () => {},
      setSelectedDocumentIds: () => {},
      syncPendingSelection: async () => {},
      syncViewerStoreRefs,
      viewerDocumentsRef,
      viewportRef: createRef<ViewportCapability | null>(null),
    });
    documentControls = useViewerDocumentControls({
      bufferCacheRef,
      clearAnnotationAutosaveState: (closedDocumentId) => {
        clearedAutosave.push(closedDocumentId);
      },
      clearDocumentHighlights: (target) => {
        clearedHighlights.push(target);
      },
      clearDocumentPageRestoreRuntime: (closedDocumentId) => {
        clearedPageRuntime.push(closedDocumentId);
      },
      closedViewerDocumentCleanupVersionsRef,
      docManagerRef,
      projectId: "project-1",
      syncFromManager: () => {
        manualFallbackSyncCalls += 1;
        registryControls.syncFromManager();
      },
      syncViewerStoreRefs,
      viewerDocumentsRef,
      viewerStateRef,
    });
    return null;
  }

  renderToString(createElement(Harness));
  registryControls.onViewerReady(registry);
  syncViewerStoreRefCalls = 0;

  await documentControls.closeDocument(documentId);

  const state = useWorkspaceStateStore.getState();
  assert.equal(closeCalls, 1);
  assert.equal(manualFallbackSyncCalls, 0);
  assert.equal(syncViewerStoreRefCalls, 2);
  assert.equal(bufferCacheRef.current.has(documentId), false);
  assert.deepEqual(clearedHighlights, [
    { type: "viewer", viewerDocumentId: documentId },
  ]);
  assert.deepEqual(clearedAutosave, [documentId]);
  assert.deepEqual(clearedPageRuntime, [documentId]);
  assert.deepEqual(state.viewerState.openDocumentIds, []);
  assert.equal(state.viewerState.documents[documentId], undefined);
  assert.equal(state.currentPageByDocument[documentId], undefined);
  assert.equal(state.projects["project-1"], undefined);
});

test("closeDocument fallback performs full cleanup when adapter close event is missing", async () => {
  const bufferCacheRef = createRef(
    new Map<string, ArrayBuffer>([["backend-doc", new ArrayBuffer(3)]]),
  );
  const clearedHighlights: ClearDocumentHighlightsTarget[] = [];
  const clearedAutosave: string[] = [];
  const clearedPageRuntime: string[] = [];
  let closeCalls = 0;
  let syncCalls = 0;
  const initialViewerState: ViewerState = {
    activeDocumentId: "backend-doc",
    openDocumentIds: ["backend-doc"],
    documents: {
      "backend-doc": createProjectViewerDocumentSnapshot({
        id: "backend-doc",
        name: "backend-doc.pdf",
        status: "loaded",
        error: null,
      }),
    },
  };
  const { controls } = createOpenActionsHarness({
    bufferCacheRef,
    clearAnnotationAutosaveState: (documentId) => {
      clearedAutosave.push(documentId);
    },
    clearDocumentHighlights: (target) => {
      clearedHighlights.push(target);
    },
    clearDocumentPageRestoreRuntime: (documentId) => {
      clearedPageRuntime.push(documentId);
    },
    docManager: createDocumentManager({
      closeDocument: (documentId) => ({
        toPromise: async () => {
          closeCalls += 1;
          assert.equal(documentId, "backend-doc");
        },
      }),
      isDocumentOpen: (documentId) => documentId === "backend-doc",
    }),
    initialViewerState,
    syncFromManager: () => {
      syncCalls += 1;
    },
  });
  useWorkspaceStateStore.setState({
    currentPageByDocument: { "backend-doc": 5 },
    projects: {
      "project-1": {
        openDocumentIds: ["backend-doc"],
        activeDocumentId: "backend-doc",
        pageByDocumentId: { "backend-doc": 5 },
        updatedAt: "2026-01-01T00:00:00.000Z",
      },
    },
  });

  await controls.closeDocument("backend-doc");

  const state = useWorkspaceStateStore.getState();
  assert.equal(closeCalls, 1);
  assert.equal(syncCalls, 1);
  assert.equal(bufferCacheRef.current.has("backend-doc"), false);
  assert.deepEqual(clearedHighlights, [
    { type: "viewer", viewerDocumentId: "backend-doc" },
  ]);
  assert.deepEqual(clearedAutosave, ["backend-doc"]);
  assert.deepEqual(clearedPageRuntime, ["backend-doc"]);
  assert.deepEqual(state.viewerState.openDocumentIds, []);
  assert.equal(state.viewerState.documents["backend-doc"], undefined);
  assert.equal(state.currentPageByDocument["backend-doc"], undefined);
  assert.equal(state.projects["project-1"], undefined);
});

test("closeDocument fallback uses pre-close identity when close sync removes viewer snapshot", async () => {
  const viewerDocumentId = "local-viewer-doc";
  const backendDocumentId = "backend-doc";
  const bufferCacheRef = createRef(
    new Map<string, ArrayBuffer>([[viewerDocumentId, new ArrayBuffer(3)]]),
  );
  const clearedHighlights: ClearDocumentHighlightsTarget[] = [];
  const clearedAutosave: string[] = [];
  const clearedPageRuntime: string[] = [];
  let closeCalls = 0;
  let syncViewerStoreRefsAfterAdapterSync: () => void = () => {
    throw new Error("Harness refs are not ready.");
  };
  const initialViewerState: ViewerState = {
    activeDocumentId: viewerDocumentId,
    openDocumentIds: [viewerDocumentId],
    documents: {
      [viewerDocumentId]: createLocalUploadViewerDocumentSnapshot({
        viewerId: viewerDocumentId,
        name: "local.pdf",
        status: "loaded",
        error: null,
        upload: {
          status: "synced",
          backendDocumentId,
        },
      }),
    },
  };
  const harness = createOpenActionsHarness({
    bufferCacheRef,
    clearAnnotationAutosaveState: (documentId) => {
      clearedAutosave.push(documentId);
    },
    clearDocumentHighlights: (target) => {
      clearedHighlights.push(target);
    },
    clearDocumentPageRestoreRuntime: (documentId) => {
      clearedPageRuntime.push(documentId);
    },
    docManager: createDocumentManager({
      closeDocument: (documentId) => ({
        toPromise: async () => {
          closeCalls += 1;
          assert.equal(documentId, viewerDocumentId);
          useWorkspaceStateStore.getState().replaceViewerSnapshotFromAdapter({
            activeDocumentId: null,
            openDocumentIds: [],
            documents: {},
          });
          syncViewerStoreRefsAfterAdapterSync();
        },
      }),
      isDocumentOpen: (documentId) => documentId === viewerDocumentId,
    }),
    initialViewerState,
  });
  syncViewerStoreRefsAfterAdapterSync = harness.syncViewerStoreRefs;
  useWorkspaceStateStore.setState({
    currentPageByDocument: { [viewerDocumentId]: 8 },
    projects: {
      "project-1": {
        openDocumentIds: [backendDocumentId],
        activeDocumentId: backendDocumentId,
        pageByDocumentId: { [backendDocumentId]: 8 },
        updatedAt: "2026-01-01T00:00:00.000Z",
      },
    },
  });

  await harness.controls.closeDocument(viewerDocumentId);

  const state = useWorkspaceStateStore.getState();
  assert.equal(closeCalls, 1);
  assert.equal(bufferCacheRef.current.has(viewerDocumentId), false);
  assert.deepEqual(clearedHighlights, [{ type: "viewer", viewerDocumentId }]);
  assert.deepEqual(clearedAutosave, [viewerDocumentId]);
  assert.deepEqual(clearedPageRuntime, [viewerDocumentId]);
  assert.deepEqual(state.viewerState.openDocumentIds, []);
  assert.deepEqual(state.viewerState.documents, {});
  assert.equal(state.currentPageByDocument[viewerDocumentId], undefined);
  assert.equal(state.projects["project-1"], undefined);
});

test("stale project completion avoids post-stale open side effects", async (t) => {
  const originalFetch = globalThis.fetch;
  const toastCount = toast.getToasts().length;
  const pdfResponse = createDeferred<Response>();
  let fetchCalls = 0;
  globalThis.fetch = async () => {
    fetchCalls += 1;
    return pdfResponse.promise;
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  let isProjectCurrent = true;
  let openBufferCalls = 0;
  const syncEvents: string[] = [];
  const openingPromisesRef = createRef(
    new Map<string, Promise<BackendDocumentOpenResult>>(),
  );
  const bufferCacheRef = createRef(new Map<string, ArrayBuffer>());
  const selectedDocumentIds: string[][] = [];
  const {
    controls,
    getViewerState,
    selectedDocumentIds: recordedSelectedDocumentIds,
  } = createOpenActionsHarness({
    bufferCacheRef,
    docManager: createDocumentManager({
      openDocumentBuffer: () => {
        openBufferCalls += 1;
        return { toPromise: async () => undefined };
      },
    }),
    isProjectCurrent: () => isProjectCurrent,
    openingPromisesRef,
    selectedDocumentIds,
    syncFromManager: () => {
      syncEvents.push("sync");
    },
  });

  const openResult = controls.openBackendDocument(
    documentFixture("backend-doc"),
  );
  await waitFor(() => assert.equal(fetchCalls, 1));
  assert.deepEqual(recordedSelectedDocumentIds, [["backend-doc"]]);
  assert.equal(openingPromisesRef.current.has("backend-doc"), true);

  isProjectCurrent = false;
  pdfResponse.resolve(new Response(new Uint8Array([1, 2, 3]), { status: 200 }));

  assert.deepEqual(await openResult, {
    ok: false,
    reason: "stale-project",
    message: "Document open was cancelled because the project changed.",
  });
  assert.equal(openBufferCalls, 0);
  assert.deepEqual(recordedSelectedDocumentIds, [["backend-doc"]]);
  assert.equal(openingPromisesRef.current.has("backend-doc"), false);
  assert.equal(bufferCacheRef.current.size, 0);
  assert.deepEqual(syncEvents, []);
  assert.equal(getViewerState().documents["backend-doc"]?.status, "loading");
  assert.equal(toast.getToasts().length, toastCount);
});
