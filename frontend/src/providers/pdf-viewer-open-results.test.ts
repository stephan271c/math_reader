import assert from "node:assert/strict";
import { test } from "node:test";
import {
  createElement,
  type Dispatch,
  type RefObject,
  type SetStateAction,
} from "react";
import type { ScrollCapability } from "@embedpdf/plugin-scroll";
import { renderToString } from "react-dom/server";
import { toast, type ToastT } from "sonner";

import type { ExtractionPipelineSettings } from "@/lib/backend-api";
import {
  createLocalUploadViewerDocumentSnapshot,
  createProjectViewerDocumentSnapshot,
  createViewerDocumentFromLoadSnapshot,
  projectSelectionBackendOrLocalViewerDocumentIdForViewerId,
  upsertViewerDocument,
  type ViewerDocumentSession,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import { ensureBackendDocumentOpen } from "./pdf-viewer/backend-document-open";
import type {
  AnnotationCapability,
  DocumentManagerCapability,
  PluginRegistry,
} from "./pdf-viewer/embedpdf-capabilities";
import { taskToPromise } from "./pdf-viewer/embedpdf-capabilities";
import type { ClearDocumentHighlightsTarget } from "./pdf-viewer/types";
import {
  applyViewerActiveDocument,
  applyViewerClosedDocument,
  applyViewerDocumentOrder,
} from "./pdf-viewer/viewer-runtime-state";
import { useBackendDocumentOpen } from "./pdf-viewer/use-backend-document-open";
import { useDocumentHighlightActions } from "./pdf-viewer/use-document-highlight-actions";
import { useLocalUploadActions } from "./pdf-viewer/use-local-upload-actions";
import { useViewerDocumentControls } from "./pdf-viewer/use-viewer-document-controls";
import type { LocalUploadAdapterPort } from "@/sections/pdf-viewer/upload/use-local-upload-actions";
import {
  createLocalUploadDraftStore,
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
  closeViewerDocument?: (documentId: string) => Promise<boolean>;
  docManager: DocumentManagerCapability;
  getAdapterGeneration?: () => number;
  initialViewerState?: ViewerState;
  isAdapterGenerationCurrent?: (generation: number) => boolean;
  isProjectCurrent?: () => boolean;
  localPreviewOpenError?: Error;
  localPreviewOpenResult?: boolean;
  selectedDocumentIds?: string[][];
  syncFromManager?: () => void;
}): {
  bufferCacheRef: RefObject<Map<string, ArrayBuffer>>;
  controls: OpenActionsControls;
  getViewerState: () => ViewerState;
  selectedDocumentIds: string[][];
  syncViewerRefs: () => void;
} {
  let viewerState: ViewerState = options.initialViewerState ?? {
    activeDocumentId: null,
    openDocumentIds: [],
    documents: {},
  };
  const viewerDocumentsRef = createRef(viewerState.documents);
  const viewerStateRef = createRef(viewerState);
  const syncViewerRefs = () => {
    viewerStateRef.current = viewerState;
    viewerDocumentsRef.current = viewerState.documents;
  };
  const commitViewerState = (next: ViewerState) => {
    viewerState = next;
    syncViewerRefs();
  };
  const openAdapterDocumentSnapshot = (
    document: ViewerDocumentSession,
    documentIds: string[],
  ) => {
    const openDocumentIds = [...new Set(documentIds)];
    if (!openDocumentIds.includes(document.id)) {
      openDocumentIds.push(document.id);
    }
    commitViewerState(
      applyViewerDocumentOrder(
        upsertViewerDocument(viewerState, document),
        openDocumentIds,
      ),
    );
  };
  const upsertAdapterLoadSnapshot = (document: {
    id: string;
    name?: string;
    status: "loading" | "loaded" | "error";
    error: string | null;
  }) => {
    commitViewerState(
      upsertViewerDocument(
        viewerState,
        createViewerDocumentFromLoadSnapshot(
          document,
          viewerState.documents[document.id],
        ),
      ),
    );
  };
  const openLocalPreviewDocument = ({
    fileName,
    openDocumentIds,
    viewerDocumentId,
  }: {
    viewerDocumentId: string;
    fileName: string;
    openDocumentIds: string[];
  }) => {
    openAdapterDocumentSnapshot(
      createLocalUploadViewerDocumentSnapshot({
        viewerId: viewerDocumentId,
        name: fileName,
        status: "loading",
        error: null,
      }),
      openDocumentIds,
    );
    commitViewerState(applyViewerActiveDocument(viewerState, viewerDocumentId));
  };
  const bufferCacheRef =
    options.bufferCacheRef ?? createRef(new Map<string, ArrayBuffer>());
  const selectedDocumentIds = options.selectedDocumentIds ?? [];
  let controls!: OpenActionsControls;
  const localUploadDraftStore = createLocalUploadDraftStore();
  const localUploadAdapter: LocalUploadAdapterPort = {
    currentDocumentOrder: () => options.docManager.getDocumentOrder(),
    hasPreview: (documentId) => Boolean(viewerState.documents[documentId]),
    openPreview: async ({ fileName, openDocumentIds, tempId }) => {
      if (options.localPreviewOpenError) {
        throw options.localPreviewOpenError;
      }
      openLocalPreviewDocument({
        fileName,
        openDocumentIds,
        viewerDocumentId: tempId,
      });
      return options.localPreviewOpenResult ?? true;
    },
    removePreview: (documentId) => {
      bufferCacheRef.current.delete(documentId);
      commitViewerState(applyViewerClosedDocument(viewerState, documentId));
      syncViewerRefs();
    },
    resolveSelectedDocumentIds: ({
      backendDocumentIdOverrides = {},
      documentOrder,
      localUploadBackendDocumentIds,
    }) =>
      (documentOrder ?? options.docManager.getDocumentOrder()).map(
        (viewerDocumentId) =>
          backendDocumentIdOverrides[viewerDocumentId] ??
          projectSelectionBackendOrLocalViewerDocumentIdForViewerId(
            { documents: viewerDocumentsRef.current },
            viewerDocumentId,
            { localUploadBackendDocumentIds },
          ),
      ),
  };
  syncViewerRefs();

  function Harness() {
    const docManagerRef = createRef(options.docManager);
    const getAdapterGeneration = options.getAdapterGeneration ?? (() => 1);
    const isAdapterGenerationCurrent =
      options.isAdapterGenerationCurrent ??
      ((generation: number) =>
        options.isProjectCurrent
          ? options.isProjectCurrent()
          : generation === getAdapterGeneration());
    const syncFromManager = options.syncFromManager ?? (() => {});
    const backendControls = useBackendDocumentOpen({
      apiUrl: "http://api.test",
      docManagerRef,
      getAdapterGeneration,
      isAdapterGenerationCurrent,
      syncFromManager,
    });
    const localControls = useLocalUploadActions({
      adapter: localUploadAdapter,
      apiUrl: "http://api.test",
      extractionSettings: extractionSettingsFixture(),
      forgetLocalUploadDraft: localUploadDraftStore.forgetLocalUploadDraft,
      getUploadProjectId: async () => "project-1",
      localUploadDraftsRef: localUploadDraftStore.localUploadDraftsRef,
      rememberLocalUploadDraft: localUploadDraftStore.rememberLocalUploadDraft,
      setSelectedDocumentIds: (documentIds) => {
        selectedDocumentIds.push(documentIds);
      },
      updateLocalUploadDraft: localUploadDraftStore.updateLocalUploadDraft,
    });
    const documentControls = useViewerDocumentControls({
      bufferCacheRef,
      closeViewerDocument:
        options.closeViewerDocument ??
        (async (documentId) => {
          if (!options.docManager.isDocumentOpen(documentId)) {
            return false;
          }
          await taskToPromise(options.docManager.closeDocument(documentId));
          return true;
        }),
      docManagerRef,
      setAdapterActiveDocument: (documentId) => {
        commitViewerState(applyViewerActiveDocument(viewerState, documentId));
      },
      syncFromManager,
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
    selectedDocumentIds,
    syncViewerRefs,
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
      setAdapterActiveDocument: (documentId) => {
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
  const { controls, getViewerState } = createOpenActionsHarness({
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
  assert.equal(getViewerState().documents["backend-doc"], undefined);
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
  const { controls, getViewerState } = createOpenActionsHarness({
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
  assert.equal(getViewerState().documents["backend-doc"], undefined);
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
  const { controls, getViewerState } = createOpenActionsHarness({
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
  assert.equal(getViewerState().documents["backend-doc"], undefined);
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
  const { controls, getViewerState } = createOpenActionsHarness({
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
  assert.equal(getViewerState().documents["backend-doc"], undefined);
});

test("openBackendDocument does not let stale generation cleanup delete newer opens", async (t) => {
  const originalFetch = globalThis.fetch;
  let adapterGeneration = 1;
  const pdfResponses: Array<ReturnType<typeof createDeferred<Response>>> = [];
  globalThis.fetch = async () => {
    const response = createDeferred<Response>();
    pdfResponses.push(response);
    return response.promise;
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  let openBufferCalls = 0;
  let opened = false;
  const { controls } = createOpenActionsHarness({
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
    getAdapterGeneration: () => adapterGeneration,
    isAdapterGenerationCurrent: (generation) =>
      generation === adapterGeneration,
  });

  const staleOpen = controls.openBackendDocument(
    documentFixture("backend-doc"),
  );
  await waitFor(() => assert.equal(pdfResponses.length, 1));
  adapterGeneration = 2;
  const currentOpen = controls.openBackendDocument(
    documentFixture("backend-doc"),
  );
  await waitFor(() => assert.equal(pdfResponses.length, 2));

  pdfResponses[0].resolve(
    new Response(new Uint8Array([1, 2, 3]), { status: 200 }),
  );
  assert.deepEqual(await staleOpen, {
    ok: false,
    reason: "stale-project",
    message: "Document open was cancelled because the project changed.",
  });

  const dedupedCurrentOpen = controls.openBackendDocument(
    documentFixture("backend-doc"),
  );
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(pdfResponses.length, 2);
  pdfResponses[1].resolve(
    new Response(new Uint8Array([1, 2, 3]), { status: 200 }),
  );

  assert.deepEqual(await Promise.all([currentOpen, dedupedCurrentOpen]), [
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
  assert.equal(openBufferCalls, 1);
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

  assert.equal(getViewerState().documents["backend-doc"], undefined);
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
  assert.equal(consoleError.mock.callCount(), 1);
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
  assert.equal(consoleError.mock.callCount(), 1);
});

test("openLocalDocument cleans up local preview when local viewer open fails", async () => {
  const toastCount = toast.getToasts().length;
  const { controls, getViewerState } = createOpenActionsHarness({
    docManager: createDocumentManager(),
    localPreviewOpenError: new Error("Viewer rejected local PDF"),
  });

  await assert.doesNotReject(() =>
    controls.openLocalDocument(
      new File(["pdf"], "Broken Local.pdf", { type: "application/pdf" }),
    ),
  );

  assert.deepEqual(getViewerState().openDocumentIds, []);
  assert.deepEqual(getViewerState().documents, {});
  assert.equal(toast.getToasts().length, toastCount + 1);
  const toastEntry = lastToast();
  assert.equal(toastEntry.title, "Failed to open PDF");
  assert.equal(toastEntry.description, "Viewer rejected local PDF");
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
    selectedDocumentIds,
    syncFromManager: () => {
      syncEvents.push("sync");
    },
  });

  const openResult = controls.openBackendDocument(
    documentFixture("backend-doc"),
  );
  await waitFor(() => assert.equal(fetchCalls, 1));
  assert.deepEqual(recordedSelectedDocumentIds, []);

  isProjectCurrent = false;
  pdfResponse.resolve(new Response(new Uint8Array([1, 2, 3]), { status: 200 }));

  assert.deepEqual(await openResult, {
    ok: false,
    reason: "stale-project",
    message: "Document open was cancelled because the project changed.",
  });
  assert.equal(openBufferCalls, 0);
  assert.deepEqual(recordedSelectedDocumentIds, []);
  assert.equal(bufferCacheRef.current.size, 0);
  assert.deepEqual(syncEvents, []);
  assert.equal(getViewerState().documents["backend-doc"], undefined);
  assert.equal(toast.getToasts().length, toastCount);
});
