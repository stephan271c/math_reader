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

import type {
  ExtractionPipelineSettings,
  ProjectRead,
} from "@/lib/backend-api";
import type { ViewerState } from "@/lib/pdf-viewer-state";
import { ensureBackendDocumentOpen } from "./pdf-viewer/backend-document-open";
import type {
  AnnotationCapability,
  DocumentManagerCapability,
} from "./pdf-viewer/embedpdf-capabilities";
import type { ClearDocumentHighlightsTarget } from "./pdf-viewer/types";
import { useDocumentHighlightActions } from "./pdf-viewer/use-document-highlight-actions";
import { useDocumentOpenActions } from "./pdf-viewer/use-document-open-actions";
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

function createOpenActionsHarness(options: {
  bufferCacheRef?: RefObject<Map<string, ArrayBuffer>>;
  docManager: DocumentManagerCapability;
  fileCacheRef?: RefObject<Map<string, File>>;
  initialViewerState?: ViewerState;
  isProjectCurrent?: () => boolean;
  openingRef?: RefObject<Set<string>>;
  refreshBackendDocumentChatAnchors?: (documentId: string) => Promise<void>;
  selectedDocumentIds?: string[][];
  syncFromManager?: () => void;
}): {
  bufferCacheRef: RefObject<Map<string, ArrayBuffer>>;
  controls: ReturnType<typeof useDocumentOpenActions>;
  fileCacheRef: RefObject<Map<string, File>>;
  getViewerState: () => ViewerState;
  openingRef: RefObject<Set<string>>;
  selectedDocumentIds: string[][];
} {
  let viewerState: ViewerState = options.initialViewerState ?? {
    activeDocumentId: null,
    openDocumentIds: [],
    documents: {},
  };
  const viewerDocumentsRef = createRef(viewerState.documents);
  const viewerStateRef = createRef(viewerState);
  const setViewerState: Dispatch<SetStateAction<ViewerState>> = (action) => {
    viewerState = typeof action === "function" ? action(viewerState) : action;
    viewerStateRef.current = viewerState;
    viewerDocumentsRef.current = viewerState.documents;
  };
  const bufferCacheRef =
    options.bufferCacheRef ?? createRef(new Map<string, ArrayBuffer>());
  const fileCacheRef = options.fileCacheRef ?? createRef(new Map<string, File>());
  const openingRef = options.openingRef ?? createRef(new Set<string>());
  const selectedDocumentIds = options.selectedDocumentIds ?? [];
  let controls!: ReturnType<typeof useDocumentOpenActions>;

  function Harness() {
    controls = useDocumentOpenActions({
      apiUrl: "http://api.test",
      activateProject: () => {},
      bufferCacheRef,
      createProject: async () => ({ id: "project-1" }) as ProjectRead,
      docManagerRef: createRef(options.docManager),
      extractionSettings: extractionSettingsFixture(),
      fileCacheRef,
      getProjectOwnershipToken: () => ({ projectId: "project-1", revision: 1 }),
      isProjectOwnershipTokenCurrent: () =>
        options.isProjectCurrent ? options.isProjectCurrent() : true,
      openingRef,
      refreshBackendDocumentChatAnchors:
        options.refreshBackendDocumentChatAnchors ?? (async () => {}),
      refreshProjectDocuments: () => {},
      setSelectedDocumentIds: (documentIds) => {
        selectedDocumentIds.push(documentIds);
      },
      setViewerState,
      syncFromManager: options.syncFromManager ?? (() => {}),
      viewerDocumentsRef,
      viewerStateRef,
      waitForDocumentManager: async () => options.docManager,
    });
    return null;
  }

  renderToString(createElement(Harness));

  return {
    bufferCacheRef,
    controls,
    fileCacheRef,
    getViewerState: () => viewerState,
    openingRef,
    selectedDocumentIds,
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
      setDocumentHighlightRefs: (documentId) => {
        highlightRefDocumentIds.push(documentId);
      },
      setViewerState,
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
  const { controls, getViewerState, openingRef } = createOpenActionsHarness({
    docManager: createDocumentManager({
      openDocumentBuffer: () => {
        openBufferCalls += 1;
        return { toPromise: async () => undefined };
      },
    }),
  });

  const result = await controls.openBackendDocument(documentFixture("backend-doc"));

  assert.deepEqual(result, {
    ok: false,
    reason: "pdf-fetch-failed",
    message: "PDF unavailable",
  });
  assert.equal(openBufferCalls, 0);
  assert.equal(openingRef.current.has("backend-doc"), false);
  assert.equal(getViewerState().documents["backend-doc"]?.status, "error");
  assert.equal(getViewerState().documents["backend-doc"]?.error, "PDF unavailable");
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
  const { controls, getViewerState, openingRef } = createOpenActionsHarness({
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

  const result = await controls.openBackendDocument(documentFixture("backend-doc"));

  assert.deepEqual(result, {
    ok: false,
    reason: "viewer-open-failed",
    message: "Viewer rejected PDF",
  });
  assert.equal(fetchCalls, 1);
  assert.equal(openBufferCalls, 1);
  assert.equal(openingRef.current.has("backend-doc"), false);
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
  let refreshedBackendDocumentIds: string[] = [];
  const { controls, getViewerState, openingRef } = createOpenActionsHarness({
    docManager: createDocumentManager({
      openDocumentBuffer: () => {
        openBufferCalls += 1;
        return { toPromise: async () => undefined };
      },
    }),
    refreshBackendDocumentChatAnchors: async (documentId) => {
      refreshedBackendDocumentIds.push(documentId);
    },
    syncFromManager: () => {
      throw new Error("Manager sync failed");
    },
  });

  const result = await controls.openBackendDocument(documentFixture("backend-doc"));

  assert.deepEqual(result, {
    ok: true,
    status: "opened",
    viewerDocumentId: "backend-doc",
  });
  assert.equal(openBufferCalls, 1);
  assert.equal(openingRef.current.has("backend-doc"), false);
  assert.deepEqual(refreshedBackendDocumentIds, ["backend-doc"]);
  assert.notEqual(getViewerState().documents["backend-doc"]?.status, "error");
  assert.equal(getViewerState().documents["backend-doc"]?.error, null);
  assert.equal(consoleError.mock.callCount(), 1);
});

test("openBackendDocument keeps successful open result when chat-anchor refresh throws", async (t) => {
  const originalFetch = globalThis.fetch;
  const consoleError = t.mock.method(console, "error", () => {});
  globalThis.fetch = async () =>
    new Response(new Uint8Array([1, 2, 3]), { status: 200 });
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  let openBufferCalls = 0;
  let syncCalls = 0;
  const { controls, getViewerState, openingRef } = createOpenActionsHarness({
    docManager: createDocumentManager({
      openDocumentBuffer: () => {
        openBufferCalls += 1;
        return { toPromise: async () => undefined };
      },
    }),
    refreshBackendDocumentChatAnchors: async () => {
      throw new Error("Chat anchor refresh failed");
    },
    syncFromManager: () => {
      syncCalls += 1;
    },
  });

  const result = await controls.openBackendDocument(documentFixture("backend-doc"));

  assert.deepEqual(result, {
    ok: true,
    status: "opened",
    viewerDocumentId: "backend-doc",
  });
  assert.equal(openBufferCalls, 1);
  assert.equal(syncCalls, 1);
  assert.equal(openingRef.current.has("backend-doc"), false);
  assert.notEqual(getViewerState().documents["backend-doc"]?.status, "error");
  assert.equal(getViewerState().documents["backend-doc"]?.error, null);
  assert.equal(consoleError.mock.callCount(), 1);
});

test("openBackendDocument returns open-in-progress when the backend id is already opening", async (t) => {
  const originalFetch = globalThis.fetch;
  let fetchCalls = 0;
  globalThis.fetch = async () => {
    fetchCalls += 1;
    throw new Error("fetch should not run");
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  let openBufferCalls = 0;
  const openingRef = createRef(new Set(["backend-doc"]));
  const { controls, getViewerState } = createOpenActionsHarness({
    docManager: createDocumentManager({
      openDocumentBuffer: () => {
        openBufferCalls += 1;
        return { toPromise: async () => undefined };
      },
    }),
    openingRef,
  });

  const result = await controls.openBackendDocument(documentFixture("backend-doc"));

  assert.deepEqual(result, {
    ok: false,
    reason: "open-in-progress",
    message: "Document is already opening.",
  });
  assert.equal(fetchCalls, 0);
  assert.equal(openBufferCalls, 0);
  assert.equal(openingRef.current.has("backend-doc"), true);
  assert.equal(getViewerState().documents["backend-doc"], undefined);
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
  assert.equal(getViewerState().documents["backend-doc"]?.error, "PDF unavailable");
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

test("closeDocument remains UI-safe when sync throws after manager close", async (t) => {
  const consoleError = t.mock.method(console, "error", () => {});
  const bufferCacheRef = createRef(
    new Map<string, ArrayBuffer>([["backend-doc", new ArrayBuffer(3)]]),
  );
  const fileCacheRef = createRef(
    new Map<string, File>([
      [
        "backend-doc",
        new File(["pdf"], "Backend.pdf", { type: "application/pdf" }),
      ],
    ]),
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
    fileCacheRef,
    syncFromManager: () => {
      throw new Error("Manager sync failed");
    },
  });

  await assert.doesNotReject(() => controls.closeDocument("backend-doc"));

  assert.equal(closeCalls, 1);
  assert.equal(bufferCacheRef.current.has("backend-doc"), false);
  assert.equal(fileCacheRef.current.has("backend-doc"), false);
  assert.equal(consoleError.mock.callCount(), 1);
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
  const refreshedBackendDocumentIds: string[] = [];
  const openingRef = createRef(new Set<string>());
  const bufferCacheRef = createRef(new Map<string, ArrayBuffer>());
  const fileCacheRef = createRef(new Map<string, File>());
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
    fileCacheRef,
    isProjectCurrent: () => isProjectCurrent,
    openingRef,
    refreshBackendDocumentChatAnchors: async (documentId) => {
      refreshedBackendDocumentIds.push(documentId);
    },
    selectedDocumentIds,
    syncFromManager: () => {
      syncEvents.push("sync");
    },
  });

  const openResult = controls.openBackendDocument(documentFixture("backend-doc"));
  await waitFor(() => assert.equal(fetchCalls, 1));
  assert.deepEqual(recordedSelectedDocumentIds, [["backend-doc"]]);
  assert.equal(openingRef.current.has("backend-doc"), true);

  isProjectCurrent = false;
  pdfResponse.resolve(new Response(new Uint8Array([1, 2, 3]), { status: 200 }));

  assert.deepEqual(await openResult, {
    ok: false,
    reason: "stale-project",
    message: "Document open was cancelled because the project changed.",
  });
  assert.equal(openBufferCalls, 0);
  assert.deepEqual(recordedSelectedDocumentIds, [["backend-doc"]]);
  assert.equal(openingRef.current.has("backend-doc"), false);
  assert.equal(bufferCacheRef.current.size, 0);
  assert.equal(fileCacheRef.current.size, 0);
  assert.deepEqual(syncEvents, []);
  assert.deepEqual(refreshedBackendDocumentIds, []);
  assert.equal(getViewerState().documents["backend-doc"]?.status, "loading");
  assert.equal(toast.getToasts().length, toastCount);
});
