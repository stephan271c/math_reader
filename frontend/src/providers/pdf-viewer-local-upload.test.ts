import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement, type Dispatch, type SetStateAction } from "react";
import type { QueryClient } from "@tanstack/react-query";
import { toast, type ToastT } from "sonner";

import type {
  ExtractionPipelineSettings,
  ProjectRead,
} from "@/lib/backend-api";
import {
  backendDocumentIdForViewerId,
  createLocalUploadViewerDocumentSnapshot,
  createProjectViewerDocumentSnapshot,
  localUploadCanRetry,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import { queryKeys } from "@/lib/query-keys";
import {
  captureFetchRequest,
  jsonResponse,
  withMockFetch,
  type RecordedFetchRequest,
} from "@/lib/test-fetch";
import { useWorkspaceStateStore } from "@/lib/workspace-state-store";
import type { DocumentManagerCapability } from "./pdf-viewer/embedpdf-capabilities";
import { uploadFinishedToastForDocument } from "./pdf-viewer/document-open-action-helpers";
import { useLocalUploadActions } from "./pdf-viewer/use-local-upload-actions";
import {
  createUploadTestQueryClient,
  createDocumentManager,
  renderRetryUploadHarness,
  renderWithQueryClient,
  retryableLocalUploadState,
  trackProjectDocumentInvalidations,
} from "./pdf-viewer-local-upload-test-harness";
import {
  createDeferred,
  createRef,
  documentFixture,
  waitFor,
} from "./pdf-viewer-test-utils";

const RETRY_MISSING_PROJECT_MESSAGE =
  "No active project is available. Select a project, then retry upload.";

function lastToast(): ToastT {
  const toastEntry = toast.getToasts().at(-1);
  assert.ok(toastEntry);
  assert.equal("dismiss" in toastEntry, false);
  return toastEntry;
}

function projectFixture(id: string, name = id): ProjectRead {
  return { id, name };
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
  controls: ReturnType<typeof useLocalUploadActions>;
  createdProjectNames: string[];
  getViewerState: () => ViewerState;
  invalidatedProjectDocuments: string[];
  openBufferCalls: LocalOpenBufferCall[];
  queryClient: QueryClient;
  selectedDocumentIds: string[][];
  waitForDocumentManagerCalls: () => number;
} {
  let viewerState: ViewerState = {
    activeDocumentId: null,
    openDocumentIds: [],
    documents: {},
  };
  let currentProjectId = options.initialProjectId;
  let adapterGeneration = 1;
  let documentOrder: string[] = [];
  let activeDocumentId: string | null = null;
  let waitCalls = 0;
  const activatedProjectIds: string[] = [];
  const createdProjectNames: string[] = [];
  const openBufferCalls: LocalOpenBufferCall[] = [];
  const selectedDocumentIds: string[][] = [];
  const queryClient = createUploadTestQueryClient();
  const invalidatedProjectDocuments = trackProjectDocumentInvalidations(
    queryClient,
    "http://api.test",
  );
  const bufferCacheRef = createRef(new Map<string, ArrayBuffer>());
  const viewerDocumentsRef = createRef(viewerState.documents);
  const syncViewerStoreRefs = () => {
    viewerState = useWorkspaceStateStore.getState().viewerState;
    viewerDocumentsRef.current = viewerState.documents;
  };
  const setViewerState: Dispatch<SetStateAction<ViewerState>> = (action) => {
    viewerState = typeof action === "function" ? action(viewerState) : action;
    viewerDocumentsRef.current = viewerState.documents;
    useWorkspaceStateStore.setState({ viewerState });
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
    adapterGeneration += 1;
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
  let controls!: ReturnType<typeof useLocalUploadActions>;
  useWorkspaceStateStore.setState({
    localUploadsById: {},
  });
  setViewerState(viewerState);

  function Harness() {
    controls = useLocalUploadActions({
      apiUrl: "http://api.test",
      activateProject: (project) => {
        activatedProjectIds.push(project.id);
        setProjectId(project.id);
        docManagerRef.current = null;
      },
      bufferCacheRef,
      createProject: async (name) => {
        createdProjectNames.push(name);
        const project = projectFixture(
          options.createdProjectId ?? "project-created",
          name,
        );
        setProjectId(project.id);
        docManagerRef.current = null;
        return project;
      },
      docManagerRef,
      extractionSettings,
      getAdapterGeneration: () => adapterGeneration,
      getCurrentProjectId: () => currentProjectId,
      isAdapterGenerationCurrent: (generation) =>
        generation === adapterGeneration,
      projectId: currentProjectId,
      setSelectedDocumentIds: (documentIds) => {
        selectedDocumentIds.push(documentIds);
      },
      syncFromManager,
      syncViewerStoreRefs,
      viewerDocumentsRef,
      waitForDocumentManager: async () => {
        waitCalls += 1;
        if (options.switchProjectBeforeReadyTo) {
          setProjectId(options.switchProjectBeforeReadyTo);
        }
        docManagerRef.current = freshDocManager;
        return freshDocManager;
      },
    });
    return null;
  }

  renderWithQueryClient(queryClient, createElement(Harness));

  return {
    activatedProjectIds,
    bufferCacheRef,
    controls,
    createdProjectNames,
    getViewerState: () => viewerState,
    invalidatedProjectDocuments,
    openBufferCalls,
    queryClient,
    selectedDocumentIds,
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
  assert.equal(
    useWorkspaceStateStore.getState().localUploadsById[opened.documentId]?.file,
    file,
  );
  assert.equal(harness.bufferCacheRef.current.has(opened.documentId), true);
  assert.equal(uploadRequests.length, 1);
  assert.equal(uploadRequests[0].formData?.get("title"), "New Upload.pdf");
  assert.deepEqual(harness.selectedDocumentIds.at(-1), ["backend-created"]);
  assert.deepEqual(harness.invalidatedProjectDocuments, ["project-created"]);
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
  assert.deepEqual(harness.invalidatedProjectDocuments, ["project-existing"]);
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
        const document = harness.getViewerState().documents[openedDocumentId];
        assert.equal(document?.upload.status, "error");
      });
    },
  );

  const openedDocumentId = harness.openBufferCalls[0].documentId;
  const document = harness.getViewerState().documents[openedDocumentId];
  assert.equal(localUploadCanRetry(document), true);
  assert.equal(
    useWorkspaceStateStore.getState().localUploadsById[openedDocumentId]?.file,
    file,
  );
  assert.equal(
    backendDocumentIdForViewerId(harness.getViewerState(), openedDocumentId),
    null,
  );
  assert.deepEqual(harness.invalidatedProjectDocuments, ["project-active"]);
  assert.deepEqual(harness.queryClient.getQueryData(projectDocumentsKey), []);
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
  assert.deepEqual(useWorkspaceStateStore.getState().localUploadsById, {});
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
  assert.deepEqual(useWorkspaceStateStore.getState().localUploadsById, {});
  assert.equal(harness.bufferCacheRef.current.size, 0);
  assert.deepEqual(harness.selectedDocumentIds, []);
  assert.deepEqual(harness.invalidatedProjectDocuments, []);
  assert.equal(toast.getToasts().length, toastCount);
  assert.deepEqual(
    requests.map(
      (request) => `${request.method} ${new URL(request.url).pathname}`,
    ),
    ["GET /api/v1/projects"],
  );
});

test("retry upload reports missing active project without starting upload", async (t) => {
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
    draftFile: file,
    getCurrentProjectId: () => "",
    initialViewerState: retryableLocalUploadState(),
  });

  harness.controls.retryUpload("viewer-temp");
  await new Promise((resolve) => setTimeout(resolve, 0));

  const document = harness.getViewerState().documents["viewer-temp"];
  assert.equal(fetchCalls, 0);
  assert.equal(document.status, "loaded");
  assert.equal(document.upload.status, "error");
  assert.equal(document.upload.message, RETRY_MISSING_PROJECT_MESSAGE);
  assert.deepEqual(harness.invalidatedProjectDocuments, []);
  assert.deepEqual(harness.selectedDocumentIds, []);
  assert.equal(toast.getToasts().length, toastCount + 1);
  const toastEntry = lastToast();
  assert.equal(toastEntry.title, "Upload retry unavailable");
  assert.equal(toastEntry.description, RETRY_MISSING_PROJECT_MESSAGE);
});

test("retry upload requires an available draft file", async (t) => {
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
  const initialViewerState = retryableLocalUploadState();
  const harness = renderRetryUploadHarness({
    draftFile: null,
    initialViewerState,
  });

  harness.controls.retryUpload("viewer-temp");
  await new Promise((resolve) => setTimeout(resolve, 0));

  assert.equal(fetchCalls, 0);
  assert.deepEqual(harness.getViewerState(), initialViewerState);
  assert.deepEqual(harness.invalidatedProjectDocuments, []);
  assert.deepEqual(harness.selectedDocumentIds, []);
  assert.equal(toast.getToasts().length, toastCount);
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
      draftFile: file,
      initialViewerState: testCase.state,
    });

    harness.controls.retryUpload(testCase.viewerDocumentId);
    await new Promise((resolve) => setTimeout(resolve, 0));

    assert.equal(fetchCalls, 0, testCase.name);
    assert.deepEqual(harness.getViewerState(), testCase.state, testCase.name);
    assert.deepEqual(harness.invalidatedProjectDocuments, [], testCase.name);
    assert.deepEqual(harness.selectedDocumentIds, [], testCase.name);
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

  const file = new File(["pdf"], "Local.pdf", { type: "application/pdf" });
  const harness = renderRetryUploadHarness({
    draftFile: file,
    initialViewerState: retryableLocalUploadState(),
  });

  harness.controls.retryUpload("viewer-temp");
  await waitFor(() => assert.equal(uploadResponses.length, 1));
  assert.equal(
    harness.getViewerState().documents["viewer-temp"]?.upload.status,
    "uploading",
  );

  harness.controls.retryUpload("viewer-temp");
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(uploadResponses.length, 1);

  uploadResponses[0].resolve(jsonResponse(documentFixture("backend-new")));
  await waitFor(() =>
    assert.equal(
      backendDocumentIdForViewerId(harness.getViewerState(), "viewer-temp"),
      "backend-new",
    ),
  );

  assert.equal(
    backendDocumentIdForViewerId(harness.getViewerState(), "viewer-temp"),
    "backend-new",
  );
  assert.deepEqual(harness.selectedDocumentIds, [["backend-new"]]);
});
