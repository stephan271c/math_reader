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
import { toast } from "sonner";
import type { ToastT } from "sonner";

import type { DocumentRead } from "@/lib/backend-api";
import {
  applyAnnotationSaveQueued,
  applyLocalUploadFailed,
  applyLocalUploadStarted,
  applyLocalUploadSynced,
  createLocalUploadViewerDocumentSnapshot,
  createProjectViewerDocumentSnapshot,
  hasPendingAnnotationSave,
  type ViewerDocumentAnnotationSaveState,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import {
  ANNOTATION_AUTOSAVE_CAPABILITY_ERROR,
  requireAnnotationAutosaveCapabilities,
  type AnnotationCapability,
  type DocumentManagerCapability,
  type ExportCapability,
} from "./pdf-viewer/embedpdf-capabilities";
import type {
  ClearDocumentHighlightsTarget,
  ViewerHighlightAnnotationRef,
} from "./pdf-viewer/types";
import {
  reportAnnotationSaveFailure,
  useAnnotationAutosave,
} from "./pdf-viewer/use-annotation-autosave";
import { useDocumentHighlightActions } from "./pdf-viewer/use-document-highlight-actions";
import { uploadFinishedToastForDocument } from "./pdf-viewer/use-document-open-actions";

const exportCapability: ExportCapability = {
  saveAsCopy: () => ({ toPromise: async () => new ArrayBuffer(0) }),
};

const annotationCapability: AnnotationCapability = {
  forDocument: () => ({
    createAnnotation: () => ({}),
  }),
};

function annotationStatus(
  state: ViewerState,
): ViewerDocumentAnnotationSaveState["status"] | undefined {
  return state.documents["doc-1"]?.annotationSave.status;
}

function annotationSaveRevision(state: ViewerState): number | undefined {
  const annotationSave = state.documents["doc-1"]?.annotationSave;
  return annotationSave && "revision" in annotationSave
    ? annotationSave.revision
    : undefined;
}

function createAutosaveState(): {
  getViewerState: () => ViewerState;
  setViewerState: Dispatch<SetStateAction<ViewerState>>;
} {
  let viewerState: ViewerState = applyAnnotationSaveQueued(
    {
      activeDocumentId: "doc-1",
      openDocumentIds: ["doc-1"],
      documents: {
        "doc-1": createLocalUploadViewerDocumentSnapshot({
          viewerId: "doc-1",
          name: "Document.pdf",
          status: "loaded",
          error: null,
          upload: { status: "synced", backendDocumentId: "backend-doc-1" },
        }),
      },
    },
    "doc-1",
  );
  const setViewerState: Dispatch<SetStateAction<ViewerState>> = (action) => {
    viewerState = typeof action === "function" ? action(viewerState) : action;
  };

  return {
    getViewerState: () => viewerState,
    setViewerState,
  };
}

function lastToast(): ToastT {
  const toastEntry = toast.getToasts().at(-1);
  assert.ok(toastEntry);
  assert.equal("dismiss" in toastEntry, false);
  return toastEntry;
}

function createDeferred<T = void>(): {
  promise: Promise<T>;
  resolve: (value?: T | PromiseLike<T>) => void;
  reject: (reason?: unknown) => void;
} {
  let resolve!: (value?: T | PromiseLike<T>) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((resolvePromise, rejectPromise) => {
    resolve = (value) => resolvePromise(value as T | PromiseLike<T>);
    reject = rejectPromise;
  });
  return { promise, resolve, reject };
}

type AutosaveControls = ReturnType<typeof useAnnotationAutosave>;
type AutosaveUploadStatus = "uploading" | "error" | "synced";

function createAutosaveHarnessDocument(uploadState: AutosaveUploadStatus) {
  const options = {
    viewerId: "doc-1",
    name: "Document.pdf",
    status: "loaded" as const,
    error: null,
  };
  if (uploadState === "synced") {
    return createLocalUploadViewerDocumentSnapshot({
      ...options,
      upload: { status: "synced", backendDocumentId: "backend-doc-1" },
    });
  }
  if (uploadState === "error") {
    return createLocalUploadViewerDocumentSnapshot({
      ...options,
      upload: { status: "error", message: "Upload failed." },
    });
  }
  return createLocalUploadViewerDocumentSnapshot({
    ...options,
    upload: { status: "uploading" },
  });
}

function createRef<T>(current: T): RefObject<T> {
  return { current };
}

function createAutosaveHarness({
  annotation = annotationCapability,
  exportApi = exportCapability,
  uploadState = "synced",
}: {
  annotation?: AnnotationCapability | null;
  exportApi?: ExportCapability | null;
  uploadState?: AutosaveUploadStatus;
} = {}): {
  annotationRef: RefObject<AnnotationCapability | null>;
  controls: AutosaveControls;
  exportRef: RefObject<ExportCapability | null>;
  getViewerState: () => ViewerState;
  setUploadStatus: (status: AutosaveUploadStatus) => void;
} {
  let viewerState: ViewerState = {
    activeDocumentId: "doc-1",
    openDocumentIds: ["doc-1"],
    documents: {
      "doc-1": createAutosaveHarnessDocument(uploadState),
    },
  };
  const viewerDocumentsRef = createRef(viewerState.documents);
  const setViewerState: Dispatch<SetStateAction<ViewerState>> = (action) => {
    viewerState = typeof action === "function" ? action(viewerState) : action;
    viewerDocumentsRef.current = viewerState.documents;
  };
  const annotationRef = createRef<AnnotationCapability | null>(annotation);
  const exportRef = createRef<ExportCapability | null>(exportApi);
  const highlightRefs = createRef<
    Record<string, ViewerHighlightAnnotationRef[]>
  >({});
  let controls: AutosaveControls | null = null;

  function Harness() {
    controls = useAnnotationAutosave({
      annotationRef,
      apiUrl: "http://api.test",
      clearDocumentHighlights: () => {},
      exportRef,
      highlightRefs,
      restoreDocumentHighlights: () => {},
      setViewerState,
      viewerState,
      viewerDocumentsRef,
    });
    return null;
  }

  renderToString(createElement(Harness));
  assert.ok(controls);

  return {
    annotationRef,
    controls,
    exportRef,
    getViewerState: () => viewerState,
    setUploadStatus: (status) => {
      setViewerState((current) => {
        if (status === "synced") {
          return applyLocalUploadSynced(current, "doc-1", "backend-doc-1");
        }
        if (status === "error") {
          return applyLocalUploadFailed(current, "doc-1", "Upload failed.");
        }
        return applyLocalUploadStarted(current, "doc-1");
      });
    },
  };
}

function installWindowTimers(t: { after: (fn: () => void) => void }): {
  flushAutosaveTimer: () => void;
  pendingTimerCount: () => number;
} {
  const testGlobal = globalThis as unknown as {
    window?: {
      clearTimeout: (timerId: number) => void;
      setTimeout: (handler: () => void, timeout?: number) => number;
    };
  };
  const originalWindow = testGlobal.window;
  let nextTimerId = 1;
  const timers = new Map<number, () => void>();
  testGlobal.window = {
    clearTimeout: (timerId) => {
      timers.delete(timerId);
    },
    setTimeout: (handler) => {
      const timerId = nextTimerId;
      nextTimerId += 1;
      timers.set(timerId, handler);
      return timerId;
    },
  };
  t.after(() => {
    if (originalWindow) {
      testGlobal.window = originalWindow;
    } else {
      delete testGlobal.window;
    }
  });
  return {
    flushAutosaveTimer: () => {
      const activeTimer = Array.from(timers).at(-1);
      assert.ok(activeTimer, "Expected a pending autosave timer");
      const [timerId, handler] = activeTimer;
      timers.delete(timerId);
      handler();
    },
    pendingTimerCount: () => timers.size,
  };
}

type FetchCall = {
  formData: FormData | null;
  method: string;
  url: string;
};

function jsonResponse(body: unknown): Response {
  return new Response(JSON.stringify(body), {
    status: 200,
    headers: { "content-type": "application/json" },
  });
}

async function captureCall(
  input: RequestInfo | URL,
  init?: RequestInit,
): Promise<FetchCall> {
  const request = input instanceof Request ? input : new Request(input, init);
  const clone = request.clone();
  const contentType = clone.headers.get("content-type") ?? "";
  return {
    formData: contentType.includes("multipart/form-data")
      ? await clone.formData()
      : null,
    method: request.method,
    url: request.url,
  };
}

function installAnnotationSaveFetch(
  t: {
    after: (fn: () => void) => void;
  },
  responseForCall: (callCount: number) => Promise<Response> | Response = (
    callCount,
  ) =>
    jsonResponse({
      annotation_revision: callCount,
      document_id: "backend-doc-1",
      has_annotated_pdf: true,
    }),
): FetchCall[] {
  const calls: FetchCall[] = [];
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (input, init) => {
    calls.push(await captureCall(input, init));
    return responseForCall(calls.length);
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  return calls;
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

test("upload finished toast only advertises document-list retry actions when retry intents exist", () => {
  assert.deepEqual(
    uploadFinishedToastForDocument("Ocr.pdf", {
      id: "doc-ocr",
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
      id: "doc-statements",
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
    id: "doc-index",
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
});

test("annotation autosave capability contract requires export capability", () => {
  assert.throws(
    () => requireAnnotationAutosaveCapabilities(null, annotationCapability),
    new RegExp(ANNOTATION_AUTOSAVE_CAPABILITY_ERROR),
  );
});

test("annotation autosave capability contract requires annotation capability", () => {
  assert.throws(
    () => requireAnnotationAutosaveCapabilities(exportCapability, null),
    new RegExp(ANNOTATION_AUTOSAVE_CAPABILITY_ERROR),
  );
});

test("annotation autosave capability contract returns registered capabilities", () => {
  assert.deepEqual(
    requireAnnotationAutosaveCapabilities(
      exportCapability,
      annotationCapability,
    ),
    {
      annotation: annotationCapability,
      exportApi: exportCapability,
    },
  );
});

test("annotation autosave hook does not expose a direct save operation", () => {
  const { controls } = createAutosaveHarness();

  assert.equal("saveDocumentAnnotations" in controls, false);
});

test("annotation autosave save boundary reports missing export capability", async (t) => {
  const timers = installWindowTimers(t);
  const consoleError = t.mock.method(console, "error", () => {});
  const { controls, getViewerState } = createAutosaveHarness({
    exportApi: null,
    uploadState: "synced",
  });
  controls.scheduleAnnotationAutosave("doc-1");

  timers.flushAutosaveTimer();

  await waitFor(() => {
    assert.equal(controls.hasPendingAnnotationSave("doc-1"), false);
    assert.equal(annotationStatus(getViewerState()), "error");
  });
  assert.equal(consoleError.mock.callCount(), 1);
  assert.equal(
    consoleError.mock.calls[0]?.arguments[0],
    ANNOTATION_AUTOSAVE_CAPABILITY_ERROR,
  );
  assert.equal(lastToast()?.title, "Annotation autosave unavailable");
  assert.equal(lastToast()?.description, ANNOTATION_AUTOSAVE_CAPABILITY_ERROR);
});

test("annotation autosave save boundary reports missing annotation capability", async (t) => {
  const timers = installWindowTimers(t);
  const consoleError = t.mock.method(console, "error", () => {});
  const { controls, getViewerState } = createAutosaveHarness({
    annotation: null,
    uploadState: "synced",
  });
  controls.scheduleAnnotationAutosave("doc-1");

  timers.flushAutosaveTimer();

  await waitFor(() => {
    assert.equal(controls.hasPendingAnnotationSave("doc-1"), false);
    assert.equal(annotationStatus(getViewerState()), "error");
  });
  assert.equal(consoleError.mock.callCount(), 1);
  assert.equal(
    consoleError.mock.calls[0]?.arguments[0],
    ANNOTATION_AUTOSAVE_CAPABILITY_ERROR,
  );
  assert.equal(lastToast()?.title, "Annotation autosave unavailable");
  assert.equal(lastToast()?.description, ANNOTATION_AUTOSAVE_CAPABILITY_ERROR);
});

test("annotation autosave save boundary defers upload states before requiring capabilities", async (t) => {
  const timers = installWindowTimers(t);
  const consoleError = t.mock.method(console, "error", () => {});

  for (const uploadState of ["uploading", "error"] as const) {
    const { controls, getViewerState } = createAutosaveHarness({
      annotation: null,
      exportApi: null,
      uploadState,
    });
    const toastCount = toast.getToasts().length;
    controls.scheduleAnnotationAutosave("doc-1");

    timers.flushAutosaveTimer();

    assert.equal(controls.hasPendingAnnotationSave("doc-1"), true);
    assert.equal(annotationStatus(getViewerState()), "deferred-by-upload");
    assert.equal(toast.getToasts().length, toastCount);
    assert.equal(timers.pendingTimerCount(), 0);
  }

  assert.equal(consoleError.mock.callCount(), 0);
});

test("annotation autosave successful save updates saved status and revision", async (t) => {
  const timers = installWindowTimers(t);
  const calls = installAnnotationSaveFetch(t);
  let committedDocumentId: string | null = null;
  let exportedDocumentId: string | null = null;
  const { controls, getViewerState } = createAutosaveHarness({
    annotation: {
      forDocument: (documentId) => {
        committedDocumentId = documentId;
        return {
          commit: () => ({ toPromise: async () => undefined }),
          createAnnotation: () => ({}),
        };
      },
    },
    exportApi: {
      forDocument: (documentId) => {
        exportedDocumentId = documentId;
        return {
          saveAsCopy: () => ({
            toPromise: async () => new ArrayBuffer(4),
          }),
        };
      },
      saveAsCopy: () => ({ toPromise: async () => new ArrayBuffer(0) }),
    },
  });

  controls.scheduleAnnotationAutosave("doc-1");
  timers.flushAutosaveTimer();

  await waitFor(() => {
    assert.equal(committedDocumentId, "doc-1");
    assert.equal(exportedDocumentId, "doc-1");
    assert.equal(calls.length, 1);
    assert.equal(annotationStatus(getViewerState()), "saved");
    assert.equal(annotationSaveRevision(getViewerState()), 1);
  });
  assert.equal(
    calls[0].url,
    "http://api.test/api/v1/documents/backend-doc-1/pdf/annotated",
  );
  const savedFile = calls[0].formData?.get("file");
  assert.ok(savedFile instanceof File);
  assert.equal(savedFile.name, "backend-doc-1-annotated.pdf");
  assert.equal(savedFile.type, "application/pdf");
});

test("annotation autosave records in-flight work before upload deferral checks", async (t) => {
  const timers = installWindowTimers(t);
  const calls = installAnnotationSaveFetch(t);
  const commit = createDeferred();
  const { controls, getViewerState, setUploadStatus } = createAutosaveHarness({
    annotation: {
      forDocument: () => ({
        commit: () => ({ toPromise: () => commit.promise }),
        createAnnotation: () => ({}),
      }),
    },
    exportApi: {
      saveAsCopy: () => ({ toPromise: async () => new ArrayBuffer(4) }),
    },
    uploadState: "synced",
  });
  controls.scheduleAnnotationAutosave("doc-1");
  timers.flushAutosaveTimer();
  assert.equal(annotationStatus(getViewerState()), "saving");
  setUploadStatus("error");

  controls.scheduleAnnotationAutosave("doc-1");
  timers.flushAutosaveTimer();

  assert.equal(controls.hasPendingAnnotationSave("doc-1"), true);
  assert.equal(annotationStatus(getViewerState()), "deferred-by-upload");
  commit.resolve();
  await waitFor(() => assert.equal(calls.length, 1));
  assert.equal(controls.hasPendingAnnotationSave("doc-1"), true);
  assert.equal(annotationStatus(getViewerState()), "deferred-by-upload");
  assert.equal(timers.pendingTimerCount(), 0);
});

test("annotation autosave does not require capabilities to queue behind an active save", async (t) => {
  const timers = installWindowTimers(t);
  const calls = installAnnotationSaveFetch(t);
  const commit = createDeferred();
  const {
    annotationRef,
    controls,
    exportRef,
    getViewerState,
    setUploadStatus,
  } = createAutosaveHarness({
    annotation: {
      forDocument: () => ({
        commit: () => ({ toPromise: () => commit.promise }),
        createAnnotation: () => ({}),
      }),
    },
    exportApi: {
      saveAsCopy: () => ({ toPromise: async () => new ArrayBuffer(4) }),
    },
    uploadState: "synced",
  });
  const toastCount = toast.getToasts().length;
  controls.scheduleAnnotationAutosave("doc-1");
  timers.flushAutosaveTimer();
  assert.equal(annotationStatus(getViewerState()), "saving");
  annotationRef.current = null;
  exportRef.current = null;

  controls.scheduleAnnotationAutosave("doc-1");
  timers.flushAutosaveTimer();

  assert.equal(controls.hasPendingAnnotationSave("doc-1"), true);
  assert.equal(toast.getToasts().length, toastCount);
  setUploadStatus("error");
  commit.resolve();
  await waitFor(() => assert.equal(calls.length, 1));
  assert.equal(controls.hasPendingAnnotationSave("doc-1"), true);
  assert.equal(annotationStatus(getViewerState()), "deferred-by-upload");
  assert.equal(timers.pendingTimerCount(), 0);
});

test("annotation autosave commit failures use backend failure path and preserve queued work", async (t) => {
  const timers = installWindowTimers(t);
  const consoleError = t.mock.method(console, "error", () => {});
  const commit = createDeferred();
  const { controls, getViewerState, setUploadStatus } = createAutosaveHarness({
    annotation: {
      forDocument: () => ({
        commit: () => ({ toPromise: () => commit.promise }),
        createAnnotation: () => ({}),
      }),
    },
    exportApi: {
      saveAsCopy: () => ({ toPromise: async () => new ArrayBuffer(4) }),
    },
    uploadState: "synced",
  });
  controls.scheduleAnnotationAutosave("doc-1");
  timers.flushAutosaveTimer();
  assert.equal(annotationStatus(getViewerState()), "saving");

  controls.scheduleAnnotationAutosave("doc-1");
  timers.flushAutosaveTimer();
  setUploadStatus("error");
  commit.reject(new Error("Commit failed"));

  await waitFor(() => {
    assert.equal(controls.hasPendingAnnotationSave("doc-1"), true);
    assert.equal(annotationStatus(getViewerState()), "deferred-by-upload");
    assert.equal(consoleError.mock.callCount(), 1);
  });
  assert.equal(
    consoleError.mock.calls[0]?.arguments[0],
    "Failed to save document annotations",
  );
  assert.equal(lastToast()?.title, "Annotation save failed");
  assert.equal(lastToast()?.description, "Commit failed");
  assert.equal(timers.pendingTimerCount(), 0);
});

test("annotation autosave export failures use backend failure path and preserve queued work", async (t) => {
  const timers = installWindowTimers(t);
  const consoleError = t.mock.method(console, "error", () => {});
  const commit = createDeferred();
  const { controls, getViewerState, setUploadStatus } = createAutosaveHarness({
    annotation: {
      forDocument: () => ({
        commit: () => ({ toPromise: () => commit.promise }),
        createAnnotation: () => ({}),
      }),
    },
    exportApi: {
      saveAsCopy: () => ({
        toPromise: async () => {
          throw new Error("Export failed");
        },
      }),
    },
    uploadState: "synced",
  });
  controls.scheduleAnnotationAutosave("doc-1");
  timers.flushAutosaveTimer();
  assert.equal(annotationStatus(getViewerState()), "saving");

  controls.scheduleAnnotationAutosave("doc-1");
  timers.flushAutosaveTimer();
  setUploadStatus("error");
  commit.resolve();

  await waitFor(() => {
    assert.equal(controls.hasPendingAnnotationSave("doc-1"), true);
    assert.equal(annotationStatus(getViewerState()), "deferred-by-upload");
    assert.equal(consoleError.mock.callCount(), 1);
  });
  assert.equal(
    consoleError.mock.calls[0]?.arguments[0],
    "Failed to save document annotations",
  );
  assert.equal(lastToast()?.title, "Annotation save failed");
  assert.equal(lastToast()?.description, "Export failed");
  assert.equal(timers.pendingTimerCount(), 0);
});

test("annotation autosave backend upload failures use backend failure path and preserve queued work", async (t) => {
  const timers = installWindowTimers(t);
  const calls = installAnnotationSaveFetch(t, () => {
    throw new Error("Backend upload failed");
  });
  const consoleError = t.mock.method(console, "error", () => {});
  const commit = createDeferred();
  const { controls, getViewerState, setUploadStatus } = createAutosaveHarness({
    annotation: {
      forDocument: () => ({
        commit: () => ({ toPromise: () => commit.promise }),
        createAnnotation: () => ({}),
      }),
    },
    exportApi: {
      saveAsCopy: () => ({ toPromise: async () => new ArrayBuffer(4) }),
    },
    uploadState: "synced",
  });
  controls.scheduleAnnotationAutosave("doc-1");
  timers.flushAutosaveTimer();
  assert.equal(annotationStatus(getViewerState()), "saving");

  controls.scheduleAnnotationAutosave("doc-1");
  timers.flushAutosaveTimer();
  setUploadStatus("error");
  commit.resolve();

  await waitFor(() => {
    assert.equal(calls.length, 1);
    assert.equal(controls.hasPendingAnnotationSave("doc-1"), true);
    assert.equal(annotationStatus(getViewerState()), "deferred-by-upload");
  });
  assert.equal(consoleError.mock.callCount(), 1);
  assert.equal(
    consoleError.mock.calls[0]?.arguments[0],
    "Failed to save document annotations",
  );
  assert.equal(lastToast()?.title, "Annotation save failed");
  assert.equal(lastToast()?.description, "Backend upload failed");
  assert.equal(timers.pendingTimerCount(), 0);
});

test("annotation autosave commits queued in-flight work for effect replay after successful save", async (t) => {
  const timers = installWindowTimers(t);
  const calls = installAnnotationSaveFetch(t);
  const commit = createDeferred();
  const { controls, getViewerState } = createAutosaveHarness({
    annotation: {
      forDocument: () => ({
        commit: () => ({ toPromise: () => commit.promise }),
        createAnnotation: () => ({}),
      }),
    },
    exportApi: {
      saveAsCopy: () => ({ toPromise: async () => new ArrayBuffer(4) }),
    },
    uploadState: "synced",
  });
  controls.scheduleAnnotationAutosave("doc-1");
  timers.flushAutosaveTimer();
  assert.equal(annotationStatus(getViewerState()), "saving");

  controls.scheduleAnnotationAutosave("doc-1");
  timers.flushAutosaveTimer();
  assert.equal(controls.hasPendingAnnotationSave("doc-1"), true);
  commit.resolve();
  await waitFor(() =>
    assert.equal(annotationStatus(getViewerState()), "queued"),
  );

  assert.equal(calls.length, 1);
  assert.equal(controls.hasPendingAnnotationSave("doc-1"), true);
  assert.equal(annotationSaveRevision(getViewerState()), 1);
  assert.equal(timers.pendingTimerCount(), 0);
});

test("annotation autosave preserves queued in-flight work after ordinary save failure", (t) => {
  const consoleError = t.mock.method(console, "error", () => {});
  const { getViewerState, setViewerState } = createAutosaveState();
  const error = new Error("Backend save failed");

  reportAnnotationSaveFailure({
    error,
    setViewerState,
    viewerDocumentId: "doc-1",
  });

  assert.equal(hasPendingAnnotationSave(getViewerState(), "doc-1"), true);
  assert.equal(annotationStatus(getViewerState()), "queued");
  assert.equal(consoleError.mock.callCount(), 1);
  assert.equal(lastToast()?.description, "Backend save failed");
});
