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

import type {
  DocumentRead,
  ExtractionPipelineSettings,
  ProjectRead,
} from "@/lib/backend-api";
import {
  backendDocumentIdForViewerId,
  createLocalUploadViewerDocumentSnapshot,
  createProjectViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import { jsonResponse } from "@/lib/test-fetch";
import {
  type AnnotationCapability,
  type DocumentManagerCapability,
} from "./pdf-viewer/embedpdf-capabilities";
import type { ClearDocumentHighlightsTarget } from "./pdf-viewer/types";
import { useDocumentHighlightActions } from "./pdf-viewer/use-document-highlight-actions";
import {
  uploadFinishedToastForDocument,
  useDocumentOpenActions,
} from "./pdf-viewer/use-document-open-actions";

function createRef<T>(current: T): RefObject<T> {
  return { current };
}

function documentFixture(id: string): DocumentRead {
  return {
    checksum_sha256: `${id}-checksum`,
    created_at: "2026-01-01T00:00:00.000Z",
    file_size: 1,
    id,
    original_filename: `${id}.pdf`,
    project_ids: ["project-1"],
    status: "indexed",
    title: `${id}.pdf`,
    updated_at: "2026-01-01T00:00:00.000Z",
  };
}

function createDeferred<T>(): {
  promise: Promise<T>;
  resolve: (value: T | PromiseLike<T>) => void;
  reject: (reason?: unknown) => void;
} {
  let resolve!: (value: T | PromiseLike<T>) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((resolvePromise, rejectPromise) => {
    resolve = resolvePromise;
    reject = rejectPromise;
  });
  return { promise, resolve, reject };
}

async function waitFor(
  assertion: () => void,
  timeoutMs = 1_000,
): Promise<void> {
  const startedAt = Date.now();
  let lastError: unknown;
  while (Date.now() - startedAt < timeoutMs) {
    try {
      assertion();
      return;
    } catch (error) {
      lastError = error;
      await new Promise((resolve) => setTimeout(resolve, 0));
    }
  }
  throw lastError;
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
      openDocument: async (document) => {
        openedDocumentIds.push(document.id);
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
      openDocument: async (document) => {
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

test("local upload completion ignores stale attempts for the same viewer id", async (t) => {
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
      bufferCacheRef: createRef(new Map<string, ArrayBuffer>()),
      createProject: async () => ({ id: "project-1" }) as ProjectRead,
      docManagerRef: createRef(docManager),
      extractionSettings,
      fileCacheRef: createRef(new Map([["viewer-temp", file]])),
      getProjectOwnershipToken: () => ({ projectId: "project-1", revision: 1 }),
      isProjectOwnershipTokenCurrent: (token) =>
        token.projectId === "project-1" && token.revision === 1,
      openingRef: createRef(new Set<string>()),
      projectId: "project-1",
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
    });
    return null;
  }

  renderToString(createElement(Harness));
  controls.retryUpload("viewer-temp");
  controls.retryUpload("viewer-temp");
  await waitFor(() => assert.equal(uploadResponses.length, 2));

  uploadResponses[1].resolve(jsonResponse(documentFixture("backend-new")));
  await waitFor(() =>
    assert.equal(
      backendDocumentIdForViewerId(viewerState, "viewer-temp"),
      "backend-new",
    ),
  );

  uploadResponses[0].resolve(jsonResponse(documentFixture("backend-old")));
  await new Promise((resolve) => setTimeout(resolve, 0));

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
      bufferCacheRef: createRef(new Map<string, ArrayBuffer>()),
      createProject: async () => ({ id: "project-1" }) as ProjectRead,
      docManagerRef: createRef(docManager),
      extractionSettings,
      fileCacheRef: createRef(new Map([["viewer-temp", file]])),
      getProjectOwnershipToken: () => ({ projectId: "project-1", revision: 1 }),
      isProjectOwnershipTokenCurrent: (token) =>
        token.projectId === "project-1" && token.revision === 1,
      openingRef: createRef(new Set<string>()),
      projectId: "project-1",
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
