import assert from "node:assert/strict";
import { test } from "node:test";
import {
  createElement,
  type Dispatch,
  type SetStateAction,
} from "react";
import type { ScrollCapability } from "@embedpdf/plugin-scroll";
import type { ViewportCapability } from "@embedpdf/plugin-viewport";
import { renderToString } from "react-dom/server";
import { toast, type ToastT } from "sonner";

import type { ExtractionPipelineSettings, ProjectRead } from "@/lib/backend-api";
import {
  backendDocumentIdForViewerId,
  createLocalUploadViewerDocumentSnapshot,
  createProjectViewerDocumentSnapshot,
  localUploadCanRetry,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import {
  captureFetchRequest,
  jsonResponse,
  withMockFetch,
  type RecordedFetchRequest,
} from "@/lib/test-fetch";
import {
  type AnnotationAutosaveCapabilities,
  type AnnotationCapability,
  type DocumentManagerCapability,
  type ExportCapability,
  type PluginRegistry,
} from "./pdf-viewer/embedpdf-capabilities";
import type { ClearDocumentHighlightsTarget } from "./pdf-viewer/types";
import { useDocumentHighlightActions } from "./pdf-viewer/use-document-highlight-actions";
import {
  uploadFinishedToastForDocument,
  useDocumentOpenActions,
} from "./pdf-viewer/use-document-open-actions";
import {
  createDeferred,
  createRef,
  documentFixture,
  waitFor,
} from "./pdf-viewer-test-utils";
import { useViewerRegistry } from "./pdf-viewer/use-viewer-registry";

const RETRY_MISSING_FILE_MESSAGE =
  "The original file is no longer available. Re-upload the PDF.";
const RETRY_MISSING_PROJECT_MESSAGE =
  "No active project is available. Select a project, then retry upload.";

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

function projectFixture(id: string, name = id): ProjectRead {
  return { id, name };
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

test("viewer registry does not register annotation autosave without export capability", () => {
  const annotationListeners: Array<
    Parameters<NonNullable<AnnotationCapability["onAnnotationEvent"]>>[0]
  > = [];
  const annotation: AnnotationCapability = {
    forDocument: () => ({
      createAnnotation: () => ({}),
    }),
    onAnnotationEvent: (listener) => {
      annotationListeners.push(listener);
      return () => {};
    },
  };
  const docManager = createDocumentManager({
    getActiveDocumentId: () => "doc-1",
  });
  const registry = createRegistry({
    annotation: plugin(annotation),
    "document-manager": plugin(docManager),
  });
  const annotationAutosaveRef =
    createRef<AnnotationAutosaveCapabilities | null>(null);
  const annotationRef = createRef<AnnotationCapability | null>(null);
  const exportRef = createRef<ExportCapability | null>(null);
  let scheduledDocumentId: string | null = null;
  let isReady = false;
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
  let controls!: ReturnType<typeof useViewerRegistry>;

  function Harness() {
    controls = useViewerRegistry({
      annotationAutosaveRef,
      annotationRef,
      clearAnnotationAutosaveState: () => {},
      clearChatAnchorsForDocument: () => {},
      clearDocumentCurrentPage: () => {},
      clearDocumentHighlights: () => {},
      clearPendingSelectionForDocument: () => {},
      docManagerRef: createRef<DocumentManagerCapability | null>(null),
      exportRef,
      handleDocumentPageChange: () => {},
      hydratedProjectRef: createRef<string | null>(null),
      projectId: "project-1",
      restorePendingDocumentPage: () => false,
      scheduleAnnotationAutosave: (documentId) => {
        scheduledDocumentId = documentId;
      },
      scrollRef: createRef<ScrollCapability | null>(null),
      seedDocumentCurrentPage: () => {},
      selectedDocumentIdsLength: 0,
      setIsReady: (action) => {
        isReady = typeof action === "function" ? action(isReady) : action;
      },
      setSelectedDocumentIds: () => {},
      setViewerState,
      syncPendingSelection: async () => {},
      viewerDocumentsRef,
      viewportRef: createRef<ViewportCapability | null>(null),
    });
    return null;
  }

  renderToString(createElement(Harness));
  controls.onViewerReady(registry);

  assert.equal(isReady, true);
  assert.equal(annotationRef.current, annotation);
  assert.equal(exportRef.current, null);
  assert.equal(annotationAutosaveRef.current, null);
  assert.equal(annotationListeners.length, 0);
  assert.equal(scheduledDocumentId, null);
});

function retryableLocalUploadState(): ViewerState {
  return {
    activeDocumentId: "viewer-temp",
    openDocumentIds: ["viewer-temp"],
    documents: {
      "viewer-temp": createLocalUploadViewerDocumentSnapshot({
        viewerId: "viewer-temp",
        name: "Local.pdf",
        status: "loaded",
        error: null,
        upload: { status: "error", message: "Upload failed." },
      }),
    },
  };
}

function renderRetryUploadHarness(options: {
  fileCache?: Map<string, File>;
  getProjectOwnershipToken?: () => { projectId: string; revision: number };
  initialViewerState: ViewerState;
}): {
  controls: ReturnType<typeof useDocumentOpenActions>;
  getViewerState: () => ViewerState;
  refreshedBackendDocumentIds: string[];
  refreshedProjects: string[];
  selectedDocumentIds: string[][];
} {
  let viewerState = options.initialViewerState;
  const viewerDocumentsRef = createRef(viewerState.documents);
  const setViewerState: Dispatch<SetStateAction<ViewerState>> = (action) => {
    viewerState = typeof action === "function" ? action(viewerState) : action;
    viewerDocumentsRef.current = viewerState.documents;
  };
  const selectedDocumentIds: string[][] = [];
  const refreshedBackendDocumentIds: string[] = [];
  const refreshedProjects: string[] = [];
  const extractionSettings: ExtractionPipelineSettings = {
    apiKey: "",
    baseUrl: "",
    model: "",
    provider: "",
  };
  let controls!: ReturnType<typeof useDocumentOpenActions>;

  function Harness() {
    const docManager = createDocumentManager({
      getActiveDocumentId: () => viewerState.activeDocumentId,
      getDocumentOrder: () => viewerState.openDocumentIds,
      isDocumentOpen: (documentId) =>
        viewerState.openDocumentIds.includes(documentId),
    });
    controls = useDocumentOpenActions({
      apiUrl: "http://api.test",
      activateProject: () => {},
      bufferCacheRef: createRef(new Map<string, ArrayBuffer>()),
      createProject: async () => ({ id: "project-1" }) as ProjectRead,
      docManagerRef: createRef(docManager),
      extractionSettings,
      fileCacheRef: createRef(options.fileCache ?? new Map<string, File>()),
      getProjectOwnershipToken:
        options.getProjectOwnershipToken ??
        (() => ({ projectId: "project-1", revision: 1 })),
      isProjectOwnershipTokenCurrent: () => true,
      openingRef: createRef(new Set<string>()),
      refreshBackendDocumentChatAnchors: async (documentId) => {
        refreshedBackendDocumentIds.push(documentId);
      },
      refreshProjectDocuments: (projectIdOverride) => {
        refreshedProjects.push(projectIdOverride ?? "current");
      },
      setSelectedDocumentIds: (documentIds) => {
        selectedDocumentIds.push(documentIds);
      },
      setViewerState,
      syncFromManager: () => {},
      viewerDocumentsRef,
      viewerOpenDocumentIds: viewerState.openDocumentIds,
      waitForDocumentManager: async () => docManager,
    });
    return null;
  }

  renderToString(createElement(Harness));
  return {
    controls,
    getViewerState: () => viewerState,
    refreshedBackendDocumentIds,
    refreshedProjects,
    selectedDocumentIds,
  };
}

type LocalOpenBufferCall = {
  autoActivate?: boolean;
  documentId: string;
  manager: "fresh" | "initial";
  name: string;
};

function renderOpenLocalDocumentHarness(options: {
  createdProjectId?: string;
  initialProjectId: string;
  initialViewerReady?: boolean;
  switchProjectBeforeReadyTo?: string;
}): {
  activatedProjectIds: string[];
  bufferCacheRef: ReturnType<typeof createRef<Map<string, ArrayBuffer>>>;
  controls: ReturnType<typeof useDocumentOpenActions>;
  createdProjectNames: string[];
  fileCacheRef: ReturnType<typeof createRef<Map<string, File>>>;
  getViewerState: () => ViewerState;
  openBufferCalls: LocalOpenBufferCall[];
  refreshedBackendDocumentIds: string[];
  refreshedProjects: string[];
  selectedDocumentIds: string[][];
  waitForDocumentManagerCalls: () => number;
} {
  let viewerState: ViewerState = {
    activeDocumentId: null,
    openDocumentIds: [],
    documents: {},
  };
  let projectToken = { projectId: options.initialProjectId, revision: 1 };
  let documentOrder: string[] = [];
  let activeDocumentId: string | null = null;
  let waitCalls = 0;
  const activatedProjectIds: string[] = [];
  const createdProjectNames: string[] = [];
  const openBufferCalls: LocalOpenBufferCall[] = [];
  const selectedDocumentIds: string[][] = [];
  const refreshedBackendDocumentIds: string[] = [];
  const refreshedProjects: string[] = [];
  const bufferCacheRef = createRef(new Map<string, ArrayBuffer>());
  const fileCacheRef = createRef(new Map<string, File>());
  const viewerDocumentsRef = createRef(viewerState.documents);
  const setViewerState: Dispatch<SetStateAction<ViewerState>> = (action) => {
    viewerState = typeof action === "function" ? action(viewerState) : action;
    viewerDocumentsRef.current = viewerState.documents;
  };
  const syncFromManager = () => {
    setViewerState((current) => {
      const documents = { ...current.documents };
      for (const viewerDocumentId of documentOrder) {
        const document = documents[viewerDocumentId];
        if (!document) continue;
        documents[viewerDocumentId] = {
          ...document,
          status: "loaded",
          error: null,
        };
      }
      return {
        ...current,
        activeDocumentId,
        openDocumentIds: [...documentOrder],
        documents,
      };
    });
  };
  const setProjectToken = (projectId: string) => {
    projectToken = { projectId, revision: projectToken.revision + 1 };
  };
  const createTrackedDocumentManager = (
    manager: LocalOpenBufferCall["manager"],
  ): DocumentManagerCapability =>
    createDocumentManager({
      getActiveDocumentId: () => activeDocumentId,
      getDocumentOrder: () => documentOrder,
      getOpenDocuments: () =>
        documentOrder.map((documentId) => ({
          id: documentId,
          name: viewerState.documents[documentId]?.name,
          status: "loaded",
          error: null,
        })),
      isDocumentOpen: (documentId) => documentOrder.includes(documentId),
      openDocumentBuffer: (openOptions) => ({
        toPromise: async () => {
          const documentId =
            openOptions.documentId ?? `viewer-${openBufferCalls.length + 1}`;
          openBufferCalls.push({
            autoActivate: openOptions.autoActivate,
            documentId,
            manager,
            name: openOptions.name,
          });
          if (!documentOrder.includes(documentId)) {
            documentOrder = [...documentOrder, documentId];
          }
          if (openOptions.autoActivate !== false) {
            activeDocumentId = documentId;
          }
        },
      }),
      setActiveDocument: (documentId) => {
        activeDocumentId = documentId;
      },
    });
  const initialDocManager = createTrackedDocumentManager("initial");
  const freshDocManager = createTrackedDocumentManager("fresh");
  const docManagerRef = createRef<DocumentManagerCapability | null>(
    options.initialViewerReady === false ? null : initialDocManager,
  );
  const extractionSettings: ExtractionPipelineSettings = {
    apiKey: "",
    baseUrl: "",
    model: "",
    provider: "",
  };
  let controls!: ReturnType<typeof useDocumentOpenActions>;

  function Harness() {
    controls = useDocumentOpenActions({
      apiUrl: "http://api.test",
      activateProject: (project) => {
        activatedProjectIds.push(project.id);
        setProjectToken(project.id);
        docManagerRef.current = null;
      },
      bufferCacheRef,
      createProject: async (name) => {
        createdProjectNames.push(name);
        const project = projectFixture(
          options.createdProjectId ?? "project-created",
          name,
        );
        setProjectToken(project.id);
        docManagerRef.current = null;
        return project;
      },
      docManagerRef,
      extractionSettings,
      fileCacheRef,
      getProjectOwnershipToken: () => ({ ...projectToken }),
      isProjectOwnershipTokenCurrent: (token) =>
        token.projectId === projectToken.projectId &&
        token.revision === projectToken.revision,
      openingRef: createRef(new Set<string>()),
      refreshBackendDocumentChatAnchors: async (documentId) => {
        refreshedBackendDocumentIds.push(documentId);
      },
      refreshProjectDocuments: (projectIdOverride) => {
        refreshedProjects.push(projectIdOverride ?? "current");
      },
      setSelectedDocumentIds: (documentIds) => {
        selectedDocumentIds.push(documentIds);
      },
      setViewerState,
      syncFromManager,
      viewerDocumentsRef,
      viewerOpenDocumentIds: viewerState.openDocumentIds,
      waitForDocumentManager: async () => {
        waitCalls += 1;
        if (options.switchProjectBeforeReadyTo) {
          setProjectToken(options.switchProjectBeforeReadyTo);
        }
        docManagerRef.current = freshDocManager;
        return freshDocManager;
      },
    });
    return null;
  }

  renderToString(createElement(Harness));

  return {
    activatedProjectIds,
    bufferCacheRef,
    controls,
    createdProjectNames,
    fileCacheRef,
    getViewerState: () => viewerState,
    openBufferCalls,
    refreshedBackendDocumentIds,
    refreshedProjects,
    selectedDocumentIds,
    waitForDocumentManagerCalls: () => waitCalls,
  };
}

test("citation highlights map backend ids to open synced local viewer ids", async () => {
  const activeDocumentIds: string[] = [];
  const clearedTargets: ClearDocumentHighlightsTarget[] = [];
  const openedDocumentIds: string[] = [];
  const scrolledDocumentIds: string[] = [];
  let viewerState: ViewerState = {
    activeDocumentId: null,
    openDocumentIds: ["viewer-temp"],
    documents: {
      "viewer-temp": createLocalUploadViewerDocumentSnapshot({
        viewerId: "viewer-temp",
        name: "Local.pdf",
        status: "loaded",
        error: null,
        upload: { status: "synced", backendDocumentId: "backend-doc" },
      }),
    },
  };
  const viewerDocumentsRef = createRef(viewerState.documents);
  const setViewerState: Dispatch<SetStateAction<ViewerState>> = (action) => {
    viewerState = typeof action === "function" ? action(viewerState) : action;
    viewerDocumentsRef.current = viewerState.documents;
  };
  const docManager: DocumentManagerCapability = {
    closeDocument: () => ({ toPromise: async () => undefined }),
    getActiveDocumentId: () => activeDocumentIds.at(-1) ?? null,
    getDocumentOrder: () => ["viewer-temp"],
    getOpenDocuments: () => [
      {
        id: "viewer-temp",
        name: "Local.pdf",
        status: "loaded",
        error: null,
      },
    ],
    isDocumentOpen: (documentId) => documentId === "viewer-temp",
    onActiveDocumentChanged: () => () => {},
    onDocumentClosed: () => () => {},
    onDocumentError: () => () => {},
    onDocumentOpened: () => () => {},
    onDocumentOrderChanged: () => () => {},
    openDocumentBuffer: () => ({ toPromise: async () => undefined }),
    setActiveDocument: (documentId) => {
      activeDocumentIds.push(documentId);
    },
  };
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
      annotationRef: createRef<AnnotationCapability | null>(null),
      clearDocumentHighlights: (target) => {
        clearedTargets.push(target);
      },
      docManagerRef: createRef(docManager),
      openBackendDocument: async (document) => {
        openedDocumentIds.push(document.id);
        return {
          ok: true,
          status: "opened",
          viewerDocumentId: document.id,
        };
      },
      projectDocuments: [documentFixture("backend-doc")],
      scrollRef: createRef(scroll),
      setDocumentHighlightRefs: () => {},
      setViewerState,
      viewerDocumentsRef,
    });
    return null;
  }

  renderToString(createElement(Harness));

  await controls.highlightBackendDocumentRegions("backend-doc", [], {
    pageIndices: [2],
  });

  assert.deepEqual(openedDocumentIds, []);
  assert.deepEqual(activeDocumentIds, ["viewer-temp"]);
  assert.deepEqual(clearedTargets, [
    { type: "viewer", viewerDocumentId: "viewer-temp" },
  ]);
  assert.equal(viewerState.activeDocumentId, "viewer-temp");
  assert.deepEqual(scrolledDocumentIds, ["viewer-temp"]);
});

test("closed backend document highlights open to a viewer id before highlight behavior", async () => {
  const events: string[] = [];
  let documentOrder: string[] = [];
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
  const docManager: DocumentManagerCapability = {
    closeDocument: () => ({ toPromise: async () => undefined }),
    getActiveDocumentId: () => null,
    getDocumentOrder: () => documentOrder,
    getOpenDocuments: () => [],
    isDocumentOpen: (documentId) => documentOrder.includes(documentId),
    onActiveDocumentChanged: () => () => {},
    onDocumentClosed: () => () => {},
    onDocumentError: () => () => {},
    onDocumentOpened: () => () => {},
    onDocumentOrderChanged: () => () => {},
    openDocumentBuffer: () => ({ toPromise: async () => undefined }),
    setActiveDocument: (documentId) => {
      events.push(`active:${documentId}`);
    },
  };
  const scroll = {
    forDocument: (documentId: string) => ({
      scrollToPage: () => {
        events.push(`scroll:${documentId}`);
      },
    }),
  } as unknown as ScrollCapability;
  let controls!: ReturnType<typeof useDocumentHighlightActions>;

  function Harness() {
    controls = useDocumentHighlightActions({
      annotationRef: createRef<AnnotationCapability | null>(null),
      clearDocumentHighlights: (target) => {
        events.push(
          target.type === "viewer"
            ? `clear:${target.viewerDocumentId}`
            : `clear:${target.type}`,
        );
      },
      docManagerRef: createRef(docManager),
      openBackendDocument: async (document) => {
        events.push(`open:${document.id}`);
        documentOrder = [document.id];
        setViewerState((current) => ({
          ...current,
          openDocumentIds: [document.id],
          documents: {
            ...current.documents,
            [document.id]: createProjectViewerDocumentSnapshot({
              id: document.id,
              name: document.title,
              status: "loaded",
              error: null,
            }),
          },
        }));
        return {
          ok: true,
          status: "opened",
          viewerDocumentId: document.id,
        };
      },
      projectDocuments: [documentFixture("backend-doc")],
      scrollRef: createRef(scroll),
      setDocumentHighlightRefs: () => {},
      setViewerState,
      viewerDocumentsRef,
    });
    return null;
  }

  renderToString(createElement(Harness));

  await controls.highlightBackendDocumentRegions("backend-doc", [], {
    pageIndices: [1],
  });

  assert.deepEqual(events, [
    "open:backend-doc",
    "active:backend-doc",
    "clear:backend-doc",
    "scroll:backend-doc",
  ]);
  assert.equal(viewerState.activeDocumentId, "backend-doc");
});

test("upload finished toast reports explicit status warnings and neutral boundary fallbacks", () => {
  assert.deepEqual(
    uploadFinishedToastForDocument("Ocr.pdf", {
      status: "failed",
    }),
    {
      level: "warning",
      title: "PDF saved, OCR could not be queued",
      description:
        "Ocr.pdf is synced to the project. Retry OCR from the document list.",
    },
  );

  assert.deepEqual(
    uploadFinishedToastForDocument("Statements.pdf", {
      status: "statement_failed",
    }),
    {
      level: "warning",
      title: "PDF saved, statement extraction failed",
      description:
        "Statements.pdf is synced to the project. Resume or restart extraction from the document list.",
    },
  );

  const indexingFailureToast = uploadFinishedToastForDocument("Index.pdf", {
    status: "indexing_failed",
  });
  assert.equal(indexingFailureToast.level, "warning");
  assert.equal(indexingFailureToast.title, "PDF saved, indexing failed");
  assert.equal(
    indexingFailureToast.description,
    "Index.pdf is synced to the project, but indexing did not finish.",
  );
  assert.equal(
    indexingFailureToast.description.includes("document list"),
    false,
  );

  assert.deepEqual(
    uploadFinishedToastForDocument("Pending.pdf", {
      status: "ocr_pending",
    }),
    {
      level: "success",
      title: "Upload complete",
      description: "Pending.pdf is now synced to the project.",
    },
  );

  assert.deepEqual(
    uploadFinishedToastForDocument("Future.pdf", {
      status: "future_backend_status",
    }),
    {
      level: "success",
      title: "Upload complete",
      description: "Future.pdf is now synced to the project.",
    },
  );

  assert.deepEqual(uploadFinishedToastForDocument("Missing.pdf", {}), {
    level: "success",
    title: "Upload complete",
    description: "Missing.pdf is now synced to the project.",
  });
});

test("openLocalDocument creates a project then opens a local viewer document before upload", async () => {
  const requests: RecordedFetchRequest[] = [];
  const uploadRequests: RecordedFetchRequest[] = [];
  const harness = renderOpenLocalDocumentHarness({
    createdProjectId: "project-created",
    initialProjectId: "",
  });
  const file = new File(["pdf"], "New Upload.pdf", {
    type: "application/pdf",
  });

  await withMockFetch(
    async (input, init) => {
      const request = await captureFetchRequest(input, init);
      requests.push(request);
      const path = new URL(request.url).pathname;
      if (request.method === "GET" && path === "/api/v1/projects") {
        return jsonResponse([]);
      }
      if (
        request.method === "POST" &&
        path === "/api/v1/projects/project-created/documents/upload"
      ) {
        uploadRequests.push(request);
        return jsonResponse(documentFixture("backend-created"));
      }
      throw new Error(`Unexpected request: ${request.method} ${request.url}`);
    },
    async () => {
      const result = await harness.controls.openLocalDocument(file);
      assert.equal(result, undefined);
      await waitFor(() => {
        const openedDocumentId = harness.openBufferCalls[0]?.documentId;
        assert.ok(openedDocumentId);
        assert.equal(
          backendDocumentIdForViewerId(
            harness.getViewerState(),
            openedDocumentId,
          ),
          "backend-created",
        );
      });
    },
  );

  const opened = harness.openBufferCalls[0];
  assert.equal(opened.manager, "fresh");
  assert.equal(opened.name, "New Upload.pdf");
  assert.equal(opened.autoActivate, true);
  assert.deepEqual(harness.createdProjectNames, ["New Upload"]);
  assert.deepEqual(harness.activatedProjectIds, []);
  assert.equal(harness.waitForDocumentManagerCalls(), 1);
  assert.equal(harness.fileCacheRef.current.get(opened.documentId), file);
  assert.equal(harness.bufferCacheRef.current.has(opened.documentId), true);
  assert.equal(uploadRequests.length, 1);
  assert.equal(uploadRequests[0].formData?.get("title"), "New Upload.pdf");
  assert.deepEqual(harness.selectedDocumentIds.at(-1), ["backend-created"]);
  assert.deepEqual(harness.refreshedProjects, ["project-created"]);
  assert.deepEqual(harness.refreshedBackendDocumentIds, ["backend-created"]);
  assert.equal(
    requests.some(
      (request) =>
        request.method === "POST" &&
        new URL(request.url).pathname === "/api/v1/projects",
    ),
    false,
  );
});

test("openLocalDocument activates an existing named project before local viewer upload", async () => {
  const existingProject = projectFixture("project-existing", "Existing Upload");
  const uploadRequests: RecordedFetchRequest[] = [];
  const harness = renderOpenLocalDocumentHarness({
    initialProjectId: "",
  });
  const file = new File(["pdf"], "Existing Upload.pdf", {
    type: "application/pdf",
  });

  await withMockFetch(
    async (input, init) => {
      const request = await captureFetchRequest(input, init);
      const path = new URL(request.url).pathname;
      if (request.method === "GET" && path === "/api/v1/projects") {
        return jsonResponse([existingProject]);
      }
      if (
        request.method === "POST" &&
        path === "/api/v1/projects/project-existing/documents/upload"
      ) {
        uploadRequests.push(request);
        return jsonResponse(documentFixture("backend-existing"));
      }
      throw new Error(`Unexpected request: ${request.method} ${request.url}`);
    },
    async () => {
      await harness.controls.openLocalDocument(file);
      await waitFor(() => {
        const openedDocumentId = harness.openBufferCalls[0]?.documentId;
        assert.ok(openedDocumentId);
        assert.equal(
          backendDocumentIdForViewerId(
            harness.getViewerState(),
            openedDocumentId,
          ),
          "backend-existing",
        );
      });
    },
  );

  assert.deepEqual(harness.createdProjectNames, []);
  assert.deepEqual(harness.activatedProjectIds, ["project-existing"]);
  assert.equal(harness.waitForDocumentManagerCalls(), 1);
  assert.equal(harness.openBufferCalls[0].manager, "fresh");
  assert.equal(uploadRequests.length, 1);
  assert.deepEqual(harness.selectedDocumentIds.at(-1), ["backend-existing"]);
  assert.deepEqual(harness.refreshedProjects, ["project-existing"]);
  assert.deepEqual(harness.refreshedBackendDocumentIds, ["backend-existing"]);
});

test("openLocalDocument with an active project opens locally and syncs through local upload", async () => {
  const requests: RecordedFetchRequest[] = [];
  const harness = renderOpenLocalDocumentHarness({
    initialProjectId: "project-active",
  });
  const file = new File(["pdf"], "Active Upload.pdf", {
    type: "application/pdf",
  });

  await withMockFetch(
    async (input, init) => {
      const request = await captureFetchRequest(input, init);
      requests.push(request);
      const path = new URL(request.url).pathname;
      if (
        request.method === "POST" &&
        path === "/api/v1/projects/project-active/documents/upload"
      ) {
        return jsonResponse(documentFixture("backend-active"));
      }
      throw new Error(`Unexpected request: ${request.method} ${request.url}`);
    },
    async () => {
      await harness.controls.openLocalDocument(file);
      await waitFor(() => {
        const openedDocumentId = harness.openBufferCalls[0]?.documentId;
        assert.ok(openedDocumentId);
        assert.equal(
          backendDocumentIdForViewerId(
            harness.getViewerState(),
            openedDocumentId,
          ),
          "backend-active",
        );
      });
    },
  );

  assert.deepEqual(harness.createdProjectNames, []);
  assert.deepEqual(harness.activatedProjectIds, []);
  assert.equal(harness.waitForDocumentManagerCalls(), 0);
  assert.equal(harness.openBufferCalls[0].manager, "initial");
  assert.deepEqual(
    requests.map((request) => new URL(request.url).pathname),
    ["/api/v1/projects/project-active/documents/upload"],
  );
  assert.deepEqual(harness.selectedDocumentIds.at(-1), ["backend-active"]);
  assert.deepEqual(harness.refreshedBackendDocumentIds, ["backend-active"]);
});

test("openLocalDocument leaves a retryable local upload error when backend sync fails", async (t) => {
  const originalConsoleError = console.error;
  console.error = () => {};
  t.after(() => {
    console.error = originalConsoleError;
  });
  const harness = renderOpenLocalDocumentHarness({
    initialProjectId: "project-active",
  });
  const file = new File(["pdf"], "Failed Upload.pdf", {
    type: "application/pdf",
  });

  await withMockFetch(
    async (input, init) => {
      const request = await captureFetchRequest(input, init);
      const path = new URL(request.url).pathname;
      if (
        request.method === "POST" &&
        path === "/api/v1/projects/project-active/documents/upload"
      ) {
        return new Response(
          JSON.stringify({
            error: { message: "Backend upload rejected the PDF." },
          }),
          { status: 500, headers: { "content-type": "application/json" } },
        );
      }
      throw new Error(`Unexpected request: ${request.method} ${request.url}`);
    },
    async () => {
      await harness.controls.openLocalDocument(file);
      await waitFor(() => {
        const openedDocumentId = harness.openBufferCalls[0]?.documentId;
        assert.ok(openedDocumentId);
        const document = harness.getViewerState().documents[openedDocumentId];
        assert.equal(document?.upload.status, "error");
      });
    },
  );

  const openedDocumentId = harness.openBufferCalls[0].documentId;
  const document = harness.getViewerState().documents[openedDocumentId];
  assert.equal(localUploadCanRetry(document), true);
  assert.equal(harness.fileCacheRef.current.get(openedDocumentId), file);
  assert.equal(
    backendDocumentIdForViewerId(harness.getViewerState(), openedDocumentId),
    null,
  );
  assert.deepEqual(harness.refreshedProjects, ["project-active"]);
  assert.deepEqual(harness.refreshedBackendDocumentIds, []);
});

test("openLocalDocument stops before project work when the viewer is unavailable", async () => {
  let fetchCalls = 0;
  const toastCount = toast.getToasts().length;
  const harness = renderOpenLocalDocumentHarness({
    initialProjectId: "",
    initialViewerReady: false,
  });
  const file = new File(["pdf"], "No Viewer.pdf", {
    type: "application/pdf",
  });

  await withMockFetch(
    async () => {
      fetchCalls += 1;
      throw new Error("fetch should not run");
    },
    async () => {
      await harness.controls.openLocalDocument(file);
    },
  );

  assert.equal(fetchCalls, 0);
  assert.deepEqual(harness.createdProjectNames, []);
  assert.deepEqual(harness.activatedProjectIds, []);
  assert.deepEqual(harness.openBufferCalls, []);
  assert.equal(harness.fileCacheRef.current.size, 0);
  assert.equal(harness.bufferCacheRef.current.size, 0);
  assert.equal(toast.getToasts().length, toastCount + 1);
  assert.equal(lastToast().title, "PDF viewer is still initializing.");
});

test("openLocalDocument ignores stale project switch after activation before local side effects", async () => {
  const requests: RecordedFetchRequest[] = [];
  const existingProject = projectFixture("project-existing", "Stale Upload");
  const harness = renderOpenLocalDocumentHarness({
    initialProjectId: "",
    switchProjectBeforeReadyTo: "project-other",
  });
  const file = new File(["pdf"], "Stale Upload.pdf", {
    type: "application/pdf",
  });

  await withMockFetch(
    async (input, init) => {
      const request = await captureFetchRequest(input, init);
      requests.push(request);
      const path = new URL(request.url).pathname;
      if (request.method === "GET" && path === "/api/v1/projects") {
        return jsonResponse([existingProject]);
      }
      throw new Error(`Unexpected request: ${request.method} ${request.url}`);
    },
    async () => {
      await harness.controls.openLocalDocument(file);
    },
  );

  assert.deepEqual(harness.activatedProjectIds, ["project-existing"]);
  assert.equal(harness.waitForDocumentManagerCalls(), 1);
  assert.deepEqual(harness.openBufferCalls, []);
  assert.equal(harness.fileCacheRef.current.size, 0);
  assert.equal(harness.bufferCacheRef.current.size, 0);
  assert.deepEqual(harness.selectedDocumentIds, []);
  assert.deepEqual(harness.refreshedProjects, []);
  assert.deepEqual(harness.refreshedBackendDocumentIds, []);
  assert.deepEqual(
    requests.map((request) => `${request.method} ${new URL(request.url).pathname}`),
    ["GET /api/v1/projects"],
  );
});

test("retry upload reports missing cached file and prefers it over missing project", async (t) => {
  const originalFetch = globalThis.fetch;
  let fetchCalls = 0;
  globalThis.fetch = async () => {
    fetchCalls += 1;
    throw new Error("fetch should not run");
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  const toastCount = toast.getToasts().length;
  const harness = renderRetryUploadHarness({
    getProjectOwnershipToken: () => ({ projectId: "", revision: 1 }),
    initialViewerState: retryableLocalUploadState(),
  });

  harness.controls.retryUpload("viewer-temp");
  await new Promise((resolve) => setTimeout(resolve, 0));

  const document = harness.getViewerState().documents["viewer-temp"];
  assert.equal(fetchCalls, 0);
  assert.equal(document.status, "loaded");
  assert.equal(document.upload.status, "error");
  assert.equal(document.upload.message, RETRY_MISSING_FILE_MESSAGE);
  assert.deepEqual(harness.refreshedProjects, []);
  assert.deepEqual(harness.selectedDocumentIds, []);
  assert.deepEqual(harness.refreshedBackendDocumentIds, []);
  assert.equal(toast.getToasts().length, toastCount + 1);
  const toastEntry = lastToast();
  assert.equal(toastEntry.title, "Upload retry unavailable");
  assert.equal(toastEntry.description, RETRY_MISSING_FILE_MESSAGE);
});

test("retry upload reports missing project ownership token without starting upload", async (t) => {
  const originalFetch = globalThis.fetch;
  let fetchCalls = 0;
  globalThis.fetch = async () => {
    fetchCalls += 1;
    throw new Error("fetch should not run");
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  const file = new File(["pdf"], "Local.pdf", { type: "application/pdf" });
  const toastCount = toast.getToasts().length;
  const harness = renderRetryUploadHarness({
    fileCache: new Map([["viewer-temp", file]]),
    getProjectOwnershipToken: () => ({ projectId: "", revision: 1 }),
    initialViewerState: retryableLocalUploadState(),
  });

  harness.controls.retryUpload("viewer-temp");
  await new Promise((resolve) => setTimeout(resolve, 0));

  const document = harness.getViewerState().documents["viewer-temp"];
  assert.equal(fetchCalls, 0);
  assert.equal(document.status, "loaded");
  assert.equal(document.upload.status, "error");
  assert.equal(document.upload.message, RETRY_MISSING_PROJECT_MESSAGE);
  assert.deepEqual(harness.refreshedProjects, []);
  assert.deepEqual(harness.selectedDocumentIds, []);
  assert.deepEqual(harness.refreshedBackendDocumentIds, []);
  assert.equal(toast.getToasts().length, toastCount + 1);
  const toastEntry = lastToast();
  assert.equal(toastEntry.title, "Upload retry unavailable");
  assert.equal(toastEntry.description, RETRY_MISSING_PROJECT_MESSAGE);
});

test("retry upload ignores stale nonretryable viewer documents", async (t) => {
  const originalFetch = globalThis.fetch;
  let fetchCalls = 0;
  globalThis.fetch = async () => {
    fetchCalls += 1;
    throw new Error("fetch should not run");
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  const file = new File(["pdf"], "Local.pdf", { type: "application/pdf" });
  const cases: Array<{
    name: string;
    state: ViewerState;
    viewerDocumentId: string;
  }> = [
    {
      name: "missing document",
      state: {
        activeDocumentId: null,
        openDocumentIds: [],
        documents: {},
      },
      viewerDocumentId: "viewer-temp",
    },
    {
      name: "project-backed document",
      state: {
        activeDocumentId: "backend-doc",
        openDocumentIds: ["backend-doc"],
        documents: {
          "backend-doc": createProjectViewerDocumentSnapshot({
            id: "backend-doc",
            name: "Project.pdf",
            status: "loaded",
            error: null,
          }),
        },
      },
      viewerDocumentId: "backend-doc",
    },
    {
      name: "uploading local document",
      state: {
        activeDocumentId: "viewer-temp",
        openDocumentIds: ["viewer-temp"],
        documents: {
          "viewer-temp": createLocalUploadViewerDocumentSnapshot({
            viewerId: "viewer-temp",
            name: "Local.pdf",
            status: "loaded",
            error: null,
            upload: { status: "uploading", attemptId: "upload-attempt-1" },
          }),
        },
      },
      viewerDocumentId: "viewer-temp",
    },
    {
      name: "synced local document",
      state: {
        activeDocumentId: "viewer-temp",
        openDocumentIds: ["viewer-temp"],
        documents: {
          "viewer-temp": createLocalUploadViewerDocumentSnapshot({
            viewerId: "viewer-temp",
            name: "Local.pdf",
            status: "loaded",
            error: null,
            upload: { status: "synced", backendDocumentId: "backend-doc" },
          }),
        },
      },
      viewerDocumentId: "viewer-temp",
    },
  ];

  for (const testCase of cases) {
    const toastCount = toast.getToasts().length;
    const harness = renderRetryUploadHarness({
      fileCache: new Map([[testCase.viewerDocumentId, file]]),
      initialViewerState: testCase.state,
    });

    harness.controls.retryUpload(testCase.viewerDocumentId);
    await new Promise((resolve) => setTimeout(resolve, 0));

    assert.equal(fetchCalls, 0, testCase.name);
    assert.deepEqual(harness.getViewerState(), testCase.state, testCase.name);
    assert.deepEqual(harness.refreshedProjects, [], testCase.name);
    assert.deepEqual(harness.selectedDocumentIds, [], testCase.name);
    assert.deepEqual(harness.refreshedBackendDocumentIds, [], testCase.name);
    assert.equal(toast.getToasts().length, toastCount, testCase.name);
  }
});

test("local upload retry ignores later clicks while an upload is active", async (t) => {
  const originalFetch = globalThis.fetch;
  const uploadResponses: ReturnType<typeof createDeferred<Response>>[] = [];
  globalThis.fetch = async () => {
    const response = createDeferred<Response>();
    uploadResponses.push(response);
    return response.promise;
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  let viewerState: ViewerState = {
    activeDocumentId: "viewer-temp",
    openDocumentIds: ["viewer-temp"],
    documents: {
      "viewer-temp": createLocalUploadViewerDocumentSnapshot({
        viewerId: "viewer-temp",
        name: "Local.pdf",
        status: "loaded",
        error: null,
        upload: { status: "error", message: "Upload failed." },
      }),
    },
  };
  const viewerDocumentsRef = createRef(viewerState.documents);
  const setViewerState: Dispatch<SetStateAction<ViewerState>> = (action) => {
    viewerState = typeof action === "function" ? action(viewerState) : action;
    viewerDocumentsRef.current = viewerState.documents;
  };
  const selectedDocumentIds: string[][] = [];
  const refreshedBackendDocumentIds: string[] = [];
  const file = new File(["pdf"], "Local.pdf", { type: "application/pdf" });
  const docManager: DocumentManagerCapability = {
    closeDocument: () => ({ toPromise: async () => undefined }),
    getActiveDocumentId: () => "viewer-temp",
    getDocumentOrder: () => ["viewer-temp"],
    getOpenDocuments: () => [],
    isDocumentOpen: () => true,
    onActiveDocumentChanged: () => () => {},
    onDocumentClosed: () => () => {},
    onDocumentError: () => () => {},
    onDocumentOpened: () => () => {},
    onDocumentOrderChanged: () => () => {},
    openDocumentBuffer: () => ({ toPromise: async () => undefined }),
    setActiveDocument: () => {},
  };
  const extractionSettings: ExtractionPipelineSettings = {
    apiKey: "",
    baseUrl: "",
    model: "",
    provider: "",
  };
  let controls!: ReturnType<typeof useDocumentOpenActions>;

  function Harness() {
    controls = useDocumentOpenActions({
      apiUrl: "http://api.test",
      activateProject: () => {},
      bufferCacheRef: createRef(new Map<string, ArrayBuffer>()),
      createProject: async () => ({ id: "project-1" }) as ProjectRead,
      docManagerRef: createRef(docManager),
      extractionSettings,
      fileCacheRef: createRef(new Map([["viewer-temp", file]])),
      getProjectOwnershipToken: () => ({ projectId: "project-1", revision: 1 }),
      isProjectOwnershipTokenCurrent: (token) =>
        token.projectId === "project-1" && token.revision === 1,
      openingRef: createRef(new Set<string>()),
      refreshBackendDocumentChatAnchors: async (documentId) => {
        refreshedBackendDocumentIds.push(documentId);
      },
      refreshProjectDocuments: () => {},
      setSelectedDocumentIds: (documentIds) => {
        selectedDocumentIds.push(documentIds);
      },
      setViewerState,
      syncFromManager: () => {},
      viewerDocumentsRef,
      viewerOpenDocumentIds: viewerState.openDocumentIds,
      waitForDocumentManager: async () => docManager,
    });
    return null;
  }

  renderToString(createElement(Harness));
  controls.retryUpload("viewer-temp");
  await waitFor(() => assert.equal(uploadResponses.length, 1));
  assert.equal(
    viewerState.documents["viewer-temp"]?.upload.status,
    "uploading",
  );

  controls.retryUpload("viewer-temp");
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(uploadResponses.length, 1);

  uploadResponses[0].resolve(jsonResponse(documentFixture("backend-new")));
  await waitFor(() =>
    assert.equal(
      backendDocumentIdForViewerId(viewerState, "viewer-temp"),
      "backend-new",
    ),
  );

  assert.equal(
    backendDocumentIdForViewerId(viewerState, "viewer-temp"),
    "backend-new",
  );
  assert.deepEqual(selectedDocumentIds, [["backend-new"]]);
  assert.deepEqual(refreshedBackendDocumentIds, ["backend-new"]);
});

test("local upload completion skips side effects when sync transition is not applied", async (t) => {
  const originalFetch = globalThis.fetch;
  const uploadResponse = createDeferred<Response>();
  let uploadCalls = 0;
  globalThis.fetch = async () => {
    uploadCalls += 1;
    return uploadResponse.promise;
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  let viewerState: ViewerState = {
    activeDocumentId: "viewer-temp",
    openDocumentIds: ["viewer-temp"],
    documents: {
      "viewer-temp": createLocalUploadViewerDocumentSnapshot({
        viewerId: "viewer-temp",
        name: "Local.pdf",
        status: "loaded",
        error: null,
        upload: { status: "error", message: "Upload failed." },
      }),
    },
  };
  const viewerDocumentsRef = createRef(viewerState.documents);
  const setViewerState: Dispatch<SetStateAction<ViewerState>> = (action) => {
    viewerState = typeof action === "function" ? action(viewerState) : action;
    viewerDocumentsRef.current = viewerState.documents;
  };
  const selectedDocumentIds: string[][] = [];
  const refreshedProjects: string[] = [];
  const refreshedBackendDocumentIds: string[] = [];
  const file = new File(["pdf"], "Local.pdf", { type: "application/pdf" });
  const docManager: DocumentManagerCapability = {
    closeDocument: () => ({ toPromise: async () => undefined }),
    getActiveDocumentId: () => "viewer-temp",
    getDocumentOrder: () => ["viewer-temp"],
    getOpenDocuments: () => [],
    isDocumentOpen: () => true,
    onActiveDocumentChanged: () => () => {},
    onDocumentClosed: () => () => {},
    onDocumentError: () => () => {},
    onDocumentOpened: () => () => {},
    onDocumentOrderChanged: () => () => {},
    openDocumentBuffer: () => ({ toPromise: async () => undefined }),
    setActiveDocument: () => {},
  };
  const extractionSettings: ExtractionPipelineSettings = {
    apiKey: "",
    baseUrl: "",
    model: "",
    provider: "",
  };
  let controls!: ReturnType<typeof useDocumentOpenActions>;

  function Harness() {
    controls = useDocumentOpenActions({
      apiUrl: "http://api.test",
      activateProject: () => {},
      bufferCacheRef: createRef(new Map<string, ArrayBuffer>()),
      createProject: async () => ({ id: "project-1" }) as ProjectRead,
      docManagerRef: createRef(docManager),
      extractionSettings,
      fileCacheRef: createRef(new Map([["viewer-temp", file]])),
      getProjectOwnershipToken: () => ({ projectId: "project-1", revision: 1 }),
      isProjectOwnershipTokenCurrent: (token) =>
        token.projectId === "project-1" && token.revision === 1,
      openingRef: createRef(new Set<string>()),
      refreshBackendDocumentChatAnchors: async (documentId) => {
        refreshedBackendDocumentIds.push(documentId);
      },
      refreshProjectDocuments: (projectIdOverride) => {
        refreshedProjects.push(projectIdOverride ?? "current");
      },
      setSelectedDocumentIds: (documentIds) => {
        selectedDocumentIds.push(documentIds);
      },
      setViewerState,
      syncFromManager: () => {},
      viewerDocumentsRef,
      viewerOpenDocumentIds: viewerState.openDocumentIds,
      waitForDocumentManager: async () => docManager,
    });
    return null;
  }

  renderToString(createElement(Harness));
  controls.retryUpload("viewer-temp");
  await waitFor(() => assert.equal(uploadCalls, 1));

  viewerState = {
    ...viewerState,
    documents: {
      ...viewerState.documents,
      "viewer-temp": createLocalUploadViewerDocumentSnapshot({
        viewerId: "viewer-temp",
        name: "Replacement.pdf",
        status: "loaded",
        error: null,
        upload: { status: "synced", backendDocumentId: "backend-replacement" },
      }),
    },
  };
  viewerDocumentsRef.current = viewerState.documents;

  uploadResponse.resolve(jsonResponse(documentFixture("backend-new")));
  await new Promise((resolve) => setTimeout(resolve, 0));

  assert.equal(
    backendDocumentIdForViewerId(viewerState, "viewer-temp"),
    "backend-replacement",
  );
  assert.deepEqual(refreshedProjects, []);
  assert.deepEqual(selectedDocumentIds, []);
  assert.deepEqual(refreshedBackendDocumentIds, []);
});
