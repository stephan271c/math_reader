import assert from "node:assert/strict";
import { test } from "node:test";
import type { QueryClient } from "@tanstack/react-query";
import { createElement, type Dispatch, type SetStateAction } from "react";
import { toast, type ToastT } from "sonner";

import type {
  ExtractionPipelineSettings,
  ProjectRead,
} from "@/lib/backend-api";
import {
  backendDocumentIdForViewerId,
  createLocalUploadViewerDocumentSnapshot,
  projectSelectionBackendOrLocalViewerDocumentIdForViewerId,
  upsertViewerDocument,
  type ViewerDocumentSession,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import { queryKeys } from "@/lib/query-keys";
import { ApiError } from "@/lib/api-errors";
import {
  captureFetchRequest,
  jsonResponse,
  withMockFetch,
  type RecordedFetchRequest,
} from "@/lib/test-fetch";
import type { LocalUploadDraft } from "@/sections/pdf-viewer/upload/local-upload-types";
import type { LocalUploadAdapterPort } from "@/sections/pdf-viewer/upload/use-local-upload-actions";
import { localUploadBackendDocumentIdsByTempId } from "@/sections/pdf-viewer/upload/use-local-upload-drafts";
import { uploadFinishedToastForDocument } from "@/sections/pdf-viewer/upload/upload-document-messages";
import type { DocumentManagerCapability } from "./pdf-viewer/embedpdf-capabilities";
import { useEnsureUploadProject } from "./pdf-viewer/use-ensure-upload-project";
import { useLocalUploadActions } from "./pdf-viewer/use-local-upload-actions";
import {
  applyViewerActiveDocument,
  applyViewerClosedDocument,
  applyViewerDocumentOrder,
} from "./pdf-viewer/viewer-runtime-state";
import {
  createLocalUploadDraftStore,
  createUploadTestQueryClient,
  createDocumentManager,
  isProjectDocumentsQueryInvalidated,
  renderWithQueryClient,
  seedProjectDocumentsQuery,
} from "./pdf-viewer-local-upload-test-harness";
import {
  createDeferred,
  createRef,
  documentFixture,
  waitFor,
} from "./pdf-viewer-test-utils";

function lastToast(): ToastT {
  const toastEntry = toast.getToasts().at(-1);
  assert.ok(toastEntry);
  assert.equal("dismiss" in toastEntry, false);
  return toastEntry;
}

function projectFixture(id: string, name = id): ProjectRead {
  return { id, name };
}

function backendDocumentIdForHarnessViewer(
  viewerState: ViewerState,
  viewerDocumentId: string,
  localUploadDraftsByTempId: Record<string, LocalUploadDraft>,
): string | null {
  return backendDocumentIdForViewerId(viewerState, viewerDocumentId, {
    localUploadBackendDocumentIds: localUploadBackendDocumentIdsByTempId(
      localUploadDraftsByTempId,
    ),
  });
}

type LocalOpenBufferCall = {
  autoActivate?: boolean;
  documentId: string;
  manager: "fresh" | "initial";
  name: string;
};

function renderOpenLocalDocumentHarness(options: {
  createProjectNameConflict?: boolean;
  createdProjectId?: string;
  initialApiUrl?: string;
  initialProjectId: string;
  initialViewerReady?: boolean;
  switchApiUrlWhileCreateInFlightTo?: string;
  switchProjectWhileCreateInFlightTo?: string;
  switchProjectAwayAndBackBeforeReadyTo?: string;
  switchProjectBeforeReadyTo?: string;
}): {
  activatedProjectIds: string[];
  controls: ReturnType<typeof useLocalUploadActions>;
  createdProjectNames: string[];
  forgetLocalUploadDraft: (tempId: string) => void;
  getLocalUploadDrafts: () => Record<string, LocalUploadDraft>;
  getViewerState: () => ViewerState;
  openBufferCalls: LocalOpenBufferCall[];
  projectDocumentsInvalidated: (projectId: string) => boolean;
  queryClient: QueryClient;
  seedProjectDocuments: (projectId: string) => void;
  selectedDocumentIds: string[][];
  getCurrentApiUrl: () => string;
  getCurrentProjectId: () => string;
  getCurrentProjectScopeVersion: () => number;
  setApiUrl: (apiUrl: string) => void;
  setProjectId: (projectId: string) => void;
  setViewerState: Dispatch<SetStateAction<ViewerState>>;
  waitForDocumentManagerCalls: () => number;
} {
  let viewerState: ViewerState = {
    activeDocumentId: null,
    openDocumentIds: [],
    documents: {},
  };
  let currentApiUrl = options.initialApiUrl ?? "http://api.test";
  let currentProjectId = options.initialProjectId;
  let projectScopeVersion = 0;
  let documentOrder: string[] = [];
  let activeDocumentId: string | null = null;
  let waitCalls = 0;
  const activatedProjectIds: string[] = [];
  const createdProjectNames: string[] = [];
  const openBufferCalls: LocalOpenBufferCall[] = [];
  const selectedDocumentIds: string[][] = [];
  const queryClient = createUploadTestQueryClient();
  const seedProjectDocuments = (projectId: string) => {
    seedProjectDocumentsQuery(queryClient, currentApiUrl, projectId);
  };
  const projectDocumentsInvalidated = (projectId: string) =>
    isProjectDocumentsQueryInvalidated(
      queryClient,
      currentApiUrl,
      projectId,
    );
  const viewerDocumentsRef = createRef(viewerState.documents);
  const syncViewerRefs = () => {
    viewerDocumentsRef.current = viewerState.documents;
  };
  const commitViewerState = (next: ViewerState) => {
    viewerState = next;
    syncViewerRefs();
  };
  const setViewerState: Dispatch<SetStateAction<ViewerState>> = (action) => {
    commitViewerState(
      typeof action === "function" ? action(viewerState) : action,
    );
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
  const setProjectId = (projectId: string) => {
    currentProjectId = projectId;
    projectScopeVersion += 1;
  };
  const setApiUrl = (apiUrl: string) => {
    if (currentApiUrl === apiUrl) {
      return;
    }
    currentApiUrl = apiUrl;
    projectScopeVersion += 1;
  };
  const getCurrentProjectScope = () => ({
    apiUrl: currentApiUrl,
    projectId: currentProjectId,
    selectionVersion: projectScopeVersion,
  });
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
  let controls!: ReturnType<typeof useLocalUploadActions>;
  const localUploadDraftStore = createLocalUploadDraftStore();
  const localUploadAdapter: LocalUploadAdapterPort = {
    currentDocumentOrder: () =>
      docManagerRef.current?.getDocumentOrder() ?? null,
    hasPreview: (documentId) => Boolean(viewerState.documents[documentId]),
    openPreview: openLocalPreviewDocument,
    openPreviewBuffer: async ({ fileName, viewerDocumentId }) => {
      const docManager = docManagerRef.current;
      if (!docManager) {
        throw new Error("PDF viewer is still initializing.");
      }
      openBufferCalls.push({
        autoActivate: true,
        documentId: viewerDocumentId,
        manager: docManager === freshDocManager ? "fresh" : "initial",
        name: fileName,
      });
      if (!documentOrder.includes(viewerDocumentId)) {
        documentOrder = [...documentOrder, viewerDocumentId];
      }
      activeDocumentId = viewerDocumentId;
      syncFromManager();
      return true;
    },
    removePreview: (documentId) => {
      commitViewerState(applyViewerClosedDocument(viewerState, documentId));
      syncFromManager();
    },
    resolveSelection: ({
      backendDocumentIdOverrides = {},
      documentOrder: explicitDocumentOrder,
      localUploadBackendDocumentIds,
    }) => {
      const order =
        explicitDocumentOrder ?? docManagerRef.current?.getDocumentOrder();
      if (!order) {
        return null;
      }
      return order.map(
        (viewerDocumentId) =>
          backendDocumentIdOverrides[viewerDocumentId] ??
          projectSelectionBackendOrLocalViewerDocumentIdForViewerId(
            { documents: viewerDocumentsRef.current },
            viewerDocumentId,
            { localUploadBackendDocumentIds },
          ),
      );
    },
  };
  setViewerState(viewerState);

  function Harness() {
    const ensureUploadProject = useEnsureUploadProject({
      activateProject: (project) => {
        activatedProjectIds.push(project.id);
        setProjectId(project.id);
        docManagerRef.current = null;
      },
      createProjectWithoutActivation: async (name) => {
        createdProjectNames.push(name);
        await Promise.resolve();
        if (options.createProjectNameConflict) {
          throw new ApiError("Project name already exists.", {
            code: "project_name_conflict",
          });
        }
        if (options.switchProjectWhileCreateInFlightTo) {
          setProjectId(options.switchProjectWhileCreateInFlightTo);
        }
        if (options.switchApiUrlWhileCreateInFlightTo) {
          setApiUrl(options.switchApiUrlWhileCreateInFlightTo);
        }
        const project = projectFixture(
          options.createdProjectId ?? "project-created",
          name,
        );
        return project;
      },
      docManagerRef,
      getCurrentProjectScope,
      projectScope: getCurrentProjectScope(),
      waitForDocumentManager: async () => {
        waitCalls += 1;
        if (options.switchProjectAwayAndBackBeforeReadyTo) {
          const activatedProjectId = currentProjectId;
          setProjectId(options.switchProjectAwayAndBackBeforeReadyTo);
          setProjectId(activatedProjectId);
        }
        if (options.switchProjectBeforeReadyTo) {
          setProjectId(options.switchProjectBeforeReadyTo);
        }
        docManagerRef.current = freshDocManager;
        return freshDocManager;
      },
    });
    controls = useLocalUploadActions({
      adapter: localUploadAdapter,
      apiUrl: currentApiUrl,
      ensureUploadProject,
      extractionSettings,
      forgetLocalUploadDraft: localUploadDraftStore.forgetLocalUploadDraft,
      localUploadDraftsRef: localUploadDraftStore.localUploadDraftsRef,
      rememberLocalUploadDraft: localUploadDraftStore.rememberLocalUploadDraft,
      setSelectedDocumentIds: (documentIds) => {
        selectedDocumentIds.push(documentIds);
      },
      updateLocalUploadDraft: localUploadDraftStore.updateLocalUploadDraft,
    });
    return null;
  }

  renderWithQueryClient(queryClient, createElement(Harness));

  return {
    activatedProjectIds,
    controls,
    createdProjectNames,
    forgetLocalUploadDraft: localUploadDraftStore.forgetLocalUploadDraft,
    getLocalUploadDrafts: localUploadDraftStore.getLocalUploadDrafts,
    getViewerState: () => viewerState,
    openBufferCalls,
    projectDocumentsInvalidated,
    queryClient,
    seedProjectDocuments,
    selectedDocumentIds,
    getCurrentApiUrl: () => currentApiUrl,
    getCurrentProjectId: () => currentProjectId,
    getCurrentProjectScopeVersion: () => projectScopeVersion,
    setApiUrl,
    setProjectId,
    setViewerState,
    waitForDocumentManagerCalls: () => waitCalls,
  };
}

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
  harness.seedProjectDocuments("project-created");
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
          backendDocumentIdForHarnessViewer(
            harness.getViewerState(),
            openedDocumentId,
            harness.getLocalUploadDrafts(),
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
  assert.deepEqual(harness.activatedProjectIds, ["project-created"]);
  assert.equal(harness.waitForDocumentManagerCalls(), 1);
  assert.equal(harness.getLocalUploadDrafts()[opened.documentId]?.file, file);
  assert.equal(uploadRequests.length, 1);
  assert.equal(uploadRequests[0].formData?.get("title"), "New Upload.pdf");
  assert.deepEqual(harness.selectedDocumentIds.at(-1), ["backend-created"]);
  assert.equal(harness.projectDocumentsInvalidated("project-created"), true);
  assert.equal(
    requests.some(
      (request) =>
        request.method === "POST" &&
        new URL(request.url).pathname === "/api/v1/projects",
    ),
    false,
  );
});

test("openLocalDocument ignores project switch during lookup before activation", async () => {
  const existingProject = projectFixture("project-existing", "Stale Lookup");
  const harness = renderOpenLocalDocumentHarness({
    initialProjectId: "",
  });
  const file = new File(["pdf"], "Stale Lookup.pdf", {
    type: "application/pdf",
  });
  const toastCount = toast.getToasts().length;

  await withMockFetch(
    async (input, init) => {
      const request = await captureFetchRequest(input, init);
      const path = new URL(request.url).pathname;
      if (request.method === "GET" && path === "/api/v1/projects") {
        harness.setProjectId("project-other");
        return jsonResponse([existingProject]);
      }
      throw new Error(`Unexpected request: ${request.method} ${request.url}`);
    },
    async () => {
      await harness.controls.openLocalDocument(file);
    },
  );

  assert.deepEqual(harness.createdProjectNames, []);
  assert.deepEqual(harness.activatedProjectIds, []);
  assert.equal(harness.getCurrentProjectId(), "project-other");
  assert.equal(harness.waitForDocumentManagerCalls(), 0);
  assert.deepEqual(harness.openBufferCalls, []);
  assert.deepEqual(harness.getLocalUploadDrafts(), {});
  assert.deepEqual(harness.selectedDocumentIds, []);
  assert.equal(toast.getToasts().length, toastCount);
});

test("openLocalDocument ignores API URL switch during upload project lookup", async () => {
  const existingProject = projectFixture("project-existing", "Stale Api");
  const harness = renderOpenLocalDocumentHarness({
    initialProjectId: "",
  });
  const file = new File(["pdf"], "Stale Api.pdf", {
    type: "application/pdf",
  });
  const toastCount = toast.getToasts().length;

  await withMockFetch(
    async (input, init) => {
      const request = await captureFetchRequest(input, init);
      const path = new URL(request.url).pathname;
      if (request.method === "GET" && path === "/api/v1/projects") {
        harness.setApiUrl("http://api.other");
        return jsonResponse([existingProject]);
      }
      throw new Error(`Unexpected request: ${request.method} ${request.url}`);
    },
    async () => {
      await harness.controls.openLocalDocument(file);
    },
  );

  assert.equal(harness.getCurrentApiUrl(), "http://api.other");
  assert.equal(harness.getCurrentProjectId(), "");
  assert.deepEqual(harness.createdProjectNames, []);
  assert.deepEqual(harness.activatedProjectIds, []);
  assert.equal(harness.waitForDocumentManagerCalls(), 0);
  assert.deepEqual(harness.openBufferCalls, []);
  assert.deepEqual(harness.getLocalUploadDrafts(), {});
  assert.deepEqual(harness.selectedDocumentIds, []);
  assert.equal(toast.getToasts().length, toastCount);
});

test("openLocalDocument ignores ABA project selection during upload project lookup", async () => {
  const existingProject = projectFixture("project-existing", "Stale Aba");
  const harness = renderOpenLocalDocumentHarness({
    initialProjectId: "",
  });
  const file = new File(["pdf"], "Stale Aba.pdf", {
    type: "application/pdf",
  });
  const toastCount = toast.getToasts().length;

  await withMockFetch(
    async (input, init) => {
      const request = await captureFetchRequest(input, init);
      const path = new URL(request.url).pathname;
      if (request.method === "GET" && path === "/api/v1/projects") {
        harness.setProjectId("project-other");
        harness.setProjectId("");
        return jsonResponse([existingProject]);
      }
      throw new Error(`Unexpected request: ${request.method} ${request.url}`);
    },
    async () => {
      await harness.controls.openLocalDocument(file);
    },
  );

  assert.equal(harness.getCurrentProjectId(), "");
  assert.equal(harness.getCurrentProjectScopeVersion(), 2);
  assert.deepEqual(harness.createdProjectNames, []);
  assert.deepEqual(harness.activatedProjectIds, []);
  assert.equal(harness.waitForDocumentManagerCalls(), 0);
  assert.deepEqual(harness.openBufferCalls, []);
  assert.deepEqual(harness.getLocalUploadDrafts(), {});
  assert.deepEqual(harness.selectedDocumentIds, []);
  assert.equal(toast.getToasts().length, toastCount);
});

test("openLocalDocument ignores project switch while upload project create is in flight", async () => {
  const harness = renderOpenLocalDocumentHarness({
    createdProjectId: "project-created",
    initialProjectId: "",
    switchProjectWhileCreateInFlightTo: "project-other",
  });
  const file = new File(["pdf"], "Stale Create.pdf", {
    type: "application/pdf",
  });
  const toastCount = toast.getToasts().length;

  await withMockFetch(
    async (input, init) => {
      const request = await captureFetchRequest(input, init);
      const path = new URL(request.url).pathname;
      if (request.method === "GET" && path === "/api/v1/projects") {
        return jsonResponse([]);
      }
      throw new Error(`Unexpected request: ${request.method} ${request.url}`);
    },
    async () => {
      await harness.controls.openLocalDocument(file);
    },
  );

  assert.deepEqual(harness.createdProjectNames, ["Stale Create"]);
  assert.deepEqual(harness.activatedProjectIds, []);
  assert.equal(harness.getCurrentProjectId(), "project-other");
  assert.equal(harness.waitForDocumentManagerCalls(), 0);
  assert.deepEqual(harness.openBufferCalls, []);
  assert.deepEqual(harness.getLocalUploadDrafts(), {});
  assert.deepEqual(harness.selectedDocumentIds, []);
  assert.equal(toast.getToasts().length, toastCount);
});

test("openLocalDocument ignores API URL switch while upload project create is in flight", async () => {
  const harness = renderOpenLocalDocumentHarness({
    createdProjectId: "project-created",
    initialProjectId: "",
    switchApiUrlWhileCreateInFlightTo: "http://api.other",
  });
  const file = new File(["pdf"], "Stale Create Api.pdf", {
    type: "application/pdf",
  });
  const toastCount = toast.getToasts().length;

  await withMockFetch(
    async (input, init) => {
      const request = await captureFetchRequest(input, init);
      const path = new URL(request.url).pathname;
      if (request.method === "GET" && path === "/api/v1/projects") {
        return jsonResponse([]);
      }
      throw new Error(`Unexpected request: ${request.method} ${request.url}`);
    },
    async () => {
      await harness.controls.openLocalDocument(file);
    },
  );

  assert.deepEqual(harness.createdProjectNames, ["Stale Create Api"]);
  assert.deepEqual(harness.activatedProjectIds, []);
  assert.equal(harness.getCurrentApiUrl(), "http://api.other");
  assert.equal(harness.getCurrentProjectId(), "");
  assert.equal(harness.waitForDocumentManagerCalls(), 0);
  assert.deepEqual(harness.openBufferCalls, []);
  assert.deepEqual(harness.getLocalUploadDrafts(), {});
  assert.deepEqual(harness.selectedDocumentIds, []);
  assert.equal(toast.getToasts().length, toastCount);
});

test("openLocalDocument ignores project switch during conflict recovery", async () => {
  const conflictingProject = projectFixture(
    "project-conflicting",
    "Conflict Upload",
  );
  const harness = renderOpenLocalDocumentHarness({
    createProjectNameConflict: true,
    initialProjectId: "",
  });
  const file = new File(["pdf"], "Conflict Upload.pdf", {
    type: "application/pdf",
  });
  const toastCount = toast.getToasts().length;
  let projectLookups = 0;

  await withMockFetch(
    async (input, init) => {
      const request = await captureFetchRequest(input, init);
      const path = new URL(request.url).pathname;
      if (request.method === "GET" && path === "/api/v1/projects") {
        projectLookups += 1;
        if (projectLookups === 1) {
          return jsonResponse([]);
        }
        harness.setProjectId("project-other");
        return jsonResponse([conflictingProject]);
      }
      throw new Error(`Unexpected request: ${request.method} ${request.url}`);
    },
    async () => {
      await harness.controls.openLocalDocument(file);
    },
  );

  assert.deepEqual(harness.createdProjectNames, ["Conflict Upload"]);
  assert.deepEqual(harness.activatedProjectIds, []);
  assert.equal(harness.getCurrentProjectId(), "project-other");
  assert.equal(harness.waitForDocumentManagerCalls(), 0);
  assert.deepEqual(harness.openBufferCalls, []);
  assert.deepEqual(harness.getLocalUploadDrafts(), {});
  assert.deepEqual(harness.selectedDocumentIds, []);
  assert.equal(toast.getToasts().length, toastCount);
});

test("openLocalDocument activates an existing named project before local viewer upload", async () => {
  const existingProject = projectFixture("project-existing", "Existing Upload");
  const uploadRequests: RecordedFetchRequest[] = [];
  const harness = renderOpenLocalDocumentHarness({
    initialProjectId: "",
  });
  harness.seedProjectDocuments("project-existing");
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
          backendDocumentIdForHarnessViewer(
            harness.getViewerState(),
            openedDocumentId,
            harness.getLocalUploadDrafts(),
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
  assert.equal(harness.projectDocumentsInvalidated("project-existing"), true);
});

test("openLocalDocument with an active project opens locally and syncs through local upload", async () => {
  const requests: RecordedFetchRequest[] = [];
  const harness = renderOpenLocalDocumentHarness({
    initialProjectId: "project-active",
  });
  harness.seedProjectDocuments("project-active");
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
          backendDocumentIdForHarnessViewer(
            harness.getViewerState(),
            openedDocumentId,
            harness.getLocalUploadDrafts(),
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
});

test("overlapping local uploads from one hook resolve out of order independently", async () => {
  const uploadResponses: Array<{
    request: RecordedFetchRequest;
    response: ReturnType<typeof createDeferred<Response>>;
  }> = [];
  const harness = renderOpenLocalDocumentHarness({
    initialProjectId: "project-active",
  });
  harness.seedProjectDocuments("project-active");
  const firstFile = new File(["first-pdf"], "First Upload.pdf", {
    type: "application/pdf",
  });
  const secondFile = new File(["second-pdf"], "Second Upload.pdf", {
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
        const response = createDeferred<Response>();
        uploadResponses.push({ request, response });
        return response.promise;
      }
      throw new Error(`Unexpected request: ${request.method} ${request.url}`);
    },
    async () => {
      await Promise.all([
        harness.controls.openLocalDocument(firstFile),
        harness.controls.openLocalDocument(secondFile),
      ]);
      await waitFor(() => assert.equal(uploadResponses.length, 2));

      const firstViewerId = harness.openBufferCalls.find(
        (call) => call.name === "First Upload.pdf",
      )?.documentId;
      const secondViewerId = harness.openBufferCalls.find(
        (call) => call.name === "Second Upload.pdf",
      )?.documentId;
      assert.ok(firstViewerId);
      assert.ok(secondViewerId);

      uploadResponses[1].response.resolve(
        jsonResponse(documentFixture("backend-second")),
      );
      await waitFor(() =>
        assert.equal(
          backendDocumentIdForHarnessViewer(
            harness.getViewerState(),
            secondViewerId,
            harness.getLocalUploadDrafts(),
          ),
          "backend-second",
        ),
      );

      uploadResponses[0].response.resolve(
        jsonResponse(documentFixture("backend-first")),
      );
      await waitFor(() =>
        assert.equal(
          backendDocumentIdForHarnessViewer(
            harness.getViewerState(),
            firstViewerId,
            harness.getLocalUploadDrafts(),
          ),
          "backend-first",
        ),
      );
    },
  );

  assert.deepEqual(
    uploadResponses.map((upload) => upload.request.formData?.get("title")),
    ["First Upload.pdf", "Second Upload.pdf"],
  );
  assert.equal(harness.projectDocumentsInvalidated("project-active"), true);
  assert.deepEqual(harness.selectedDocumentIds.at(-1), [
    "backend-first",
    "backend-second",
  ]);
});

test("overlapping local uploads still invalidate when one preview is stale", async () => {
  const uploadResponses: Array<ReturnType<typeof createDeferred<Response>>> =
    [];
  const harness = renderOpenLocalDocumentHarness({
    initialProjectId: "project-active",
  });
  harness.seedProjectDocuments("project-active");
  const firstFile = new File(["first-pdf"], "First Upload.pdf", {
    type: "application/pdf",
  });
  const secondFile = new File(["second-pdf"], "Second Upload.pdf", {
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
        const response = createDeferred<Response>();
        uploadResponses.push(response);
        return response.promise;
      }
      throw new Error(`Unexpected request: ${request.method} ${request.url}`);
    },
    async () => {
      await Promise.all([
        harness.controls.openLocalDocument(firstFile),
        harness.controls.openLocalDocument(secondFile),
      ]);
      await waitFor(() => assert.equal(uploadResponses.length, 2));

      const firstViewerId = harness.openBufferCalls.find(
        (call) => call.name === "First Upload.pdf",
      )?.documentId;
      const secondViewerId = harness.openBufferCalls.find(
        (call) => call.name === "Second Upload.pdf",
      )?.documentId;
      assert.ok(firstViewerId);
      assert.ok(secondViewerId);

      harness.setViewerState((current) =>
        applyViewerClosedDocument(current, firstViewerId),
      );
      harness.forgetLocalUploadDraft(firstViewerId);

      uploadResponses[1].resolve(
        jsonResponse(documentFixture("backend-second")),
      );
      await waitFor(() =>
        assert.equal(
          backendDocumentIdForHarnessViewer(
            harness.getViewerState(),
            secondViewerId,
            harness.getLocalUploadDrafts(),
          ),
          "backend-second",
        ),
      );

      uploadResponses[0].resolve(
        jsonResponse(documentFixture("backend-first")),
      );
      await new Promise((resolve) => setTimeout(resolve, 0));

      assert.equal(
        backendDocumentIdForHarnessViewer(
          harness.getViewerState(),
          firstViewerId,
          harness.getLocalUploadDrafts(),
        ),
        null,
      );
    },
  );

  assert.equal(harness.projectDocumentsInvalidated("project-active"), true);
});

test("openLocalDocument leaves a retryable local upload error when backend sync fails", async (t) => {
  const originalConsoleError = console.error;
  const toastCount = toast.getToasts().length;
  console.error = () => {};
  t.after(() => {
    console.error = originalConsoleError;
  });
  const harness = renderOpenLocalDocumentHarness({
    initialProjectId: "project-active",
  });
  const projectDocumentsKey = queryKeys.projectDocuments(
    "http://api.test",
    "project-active",
  );
  harness.queryClient.setQueryData(projectDocumentsKey, []);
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
        assert.equal(toast.getToasts().length, toastCount + 1);
      });
    },
  );

  const openedDocumentId = harness.openBufferCalls[0].documentId;
  const draft = harness.getLocalUploadDrafts()[openedDocumentId];
  assert.ok(draft);
  assert.equal(harness.getLocalUploadDrafts()[openedDocumentId]?.file, file);
  assert.equal(
    backendDocumentIdForHarnessViewer(
      harness.getViewerState(),
      openedDocumentId,
      harness.getLocalUploadDrafts(),
    ),
    null,
  );
  assert.equal(harness.projectDocumentsInvalidated("project-active"), false);
  assert.deepEqual(harness.queryClient.getQueryData(projectDocumentsKey), []);
  assert.equal(lastToast().title, "Upload failed");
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
  assert.deepEqual(harness.getLocalUploadDrafts(), {});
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
  harness.seedProjectDocuments("project-existing");
  const file = new File(["pdf"], "Stale Upload.pdf", {
    type: "application/pdf",
  });
  const toastCount = toast.getToasts().length;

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
  assert.deepEqual(harness.getLocalUploadDrafts(), {});
  assert.deepEqual(harness.selectedDocumentIds, []);
  assert.equal(harness.projectDocumentsInvalidated("project-existing"), false);
  assert.equal(toast.getToasts().length, toastCount);
  assert.deepEqual(
    requests.map(
      (request) => `${request.method} ${new URL(request.url).pathname}`,
    ),
    ["GET /api/v1/projects"],
  );
});

test("openLocalDocument ignores ABA project selection after activation before local side effects", async () => {
  const requests: RecordedFetchRequest[] = [];
  const existingProject = projectFixture("project-existing", "Stale Aba Ready");
  const harness = renderOpenLocalDocumentHarness({
    initialProjectId: "",
    switchProjectAwayAndBackBeforeReadyTo: "project-other",
  });
  harness.seedProjectDocuments("project-existing");
  const file = new File(["pdf"], "Stale Aba Ready.pdf", {
    type: "application/pdf",
  });
  const toastCount = toast.getToasts().length;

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
  assert.equal(harness.getCurrentProjectId(), "project-existing");
  assert.equal(harness.getCurrentProjectScopeVersion(), 3);
  assert.equal(harness.waitForDocumentManagerCalls(), 1);
  assert.deepEqual(harness.openBufferCalls, []);
  assert.deepEqual(harness.getLocalUploadDrafts(), {});
  assert.deepEqual(harness.selectedDocumentIds, []);
  assert.equal(harness.projectDocumentsInvalidated("project-existing"), false);
  assert.equal(toast.getToasts().length, toastCount);
  assert.deepEqual(
    requests.map(
      (request) => `${request.method} ${new URL(request.url).pathname}`,
    ),
    ["GET /api/v1/projects"],
  );
});
