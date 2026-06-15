import assert from "node:assert/strict";
import { test } from "node:test";
import {
  createElement,
  type Dispatch,
  type RefObject,
  type SetStateAction,
} from "react";
import { renderToString } from "react-dom/server";
import { toast } from "sonner";
import type { ToastT } from "sonner";

import type { ViewerState } from "@/lib/pdf-viewer-state";
import {
  ANNOTATION_AUTOSAVE_CAPABILITY_ERROR,
  resolveAnnotationAutosaveCapabilities,
  type AnnotationCapability,
  type ExportCapability,
} from "./pdf-viewer/embedpdf-capabilities";
import type { ViewerHighlightAnnotationRef } from "./pdf-viewer/types";
import {
  hasPendingAnnotationSaveRequest,
  reportAnnotationSaveFailure,
  useAnnotationAutosave,
} from "./pdf-viewer/use-annotation-autosave";

const exportCapability: ExportCapability = {
  saveAsCopy: () => ({ toPromise: async () => new ArrayBuffer(0) }),
};

const annotationCapability: AnnotationCapability = {
  forDocument: () => ({
    createAnnotation: () => ({}),
  }),
};

function createAutosaveState(): {
  dirtyAnnotations: Set<string>;
  saveRequestedDuringInFlight: Set<string>;
  getViewerState: () => ViewerState;
  setViewerState: Dispatch<SetStateAction<ViewerState>>;
} {
  let viewerState: ViewerState = {
    activeDocumentId: "doc-1",
    openDocumentIds: ["doc-1"],
    documents: {
      "doc-1": {
        id: "doc-1",
        name: "Document.pdf",
        status: "loaded",
        error: null,
      },
    },
  };
  const setViewerState: Dispatch<SetStateAction<ViewerState>> = (action) => {
    viewerState = typeof action === "function" ? action(viewerState) : action;
  };

  return {
    dirtyAnnotations: new Set(["doc-1"]),
    getViewerState: () => viewerState,
    saveRequestedDuringInFlight: new Set(["doc-1"]),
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

function createRef<T>(current: T): RefObject<T> {
  return { current };
}

function createAutosaveHarness({
  annotation = annotationCapability,
  exportApi = exportCapability,
  uploadStatus,
}: {
  annotation?: AnnotationCapability | null;
  exportApi?: ExportCapability | null;
  uploadStatus?: ViewerState["documents"][string]["uploadStatus"];
} = {}): {
  annotationRef: RefObject<AnnotationCapability | null>;
  controls: AutosaveControls;
  exportRef: RefObject<ExportCapability | null>;
  getViewerState: () => ViewerState;
  idMapRef: RefObject<Map<string, string>>;
  updateDocument: (patch: Partial<ViewerState["documents"][string]>) => void;
} {
  let viewerState: ViewerState = {
    activeDocumentId: "doc-1",
    openDocumentIds: ["doc-1"],
    documents: {
      "doc-1": {
        id: "doc-1",
        name: "Document.pdf",
        status: "loaded",
        error: null,
        uploadStatus,
      },
    },
  };
  const viewerDocumentsRef = createRef(viewerState.documents);
  const setViewerState: Dispatch<SetStateAction<ViewerState>> = (action) => {
    viewerState = typeof action === "function" ? action(viewerState) : action;
    viewerDocumentsRef.current = viewerState.documents;
  };
  const annotationRef = createRef<AnnotationCapability | null>(annotation);
  const exportRef = createRef<ExportCapability | null>(exportApi);
  const idMapRef = createRef(new Map([["doc-1", "backend-doc-1"]]));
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
      idMapRef,
      restoreDocumentHighlights: () => {},
      setViewerState,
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
    idMapRef,
    updateDocument: (patch) => {
      setViewerState((current) => ({
        ...current,
        documents: {
          ...current.documents,
          "doc-1": {
            ...current.documents["doc-1"],
            ...patch,
          },
        },
      }));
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

test("annotation autosave capability contract requires export capability", () => {
  assert.throws(
    () =>
      resolveAnnotationAutosaveCapabilities({
        annotation: annotationCapability,
        exportApi: null,
      }),
    new RegExp(ANNOTATION_AUTOSAVE_CAPABILITY_ERROR),
  );
});

test("annotation autosave capability contract requires annotation capability", () => {
  assert.throws(
    () =>
      resolveAnnotationAutosaveCapabilities({
        annotation: null,
        exportApi: exportCapability,
      }),
    new RegExp(ANNOTATION_AUTOSAVE_CAPABILITY_ERROR),
  );
});

test("annotation autosave capability contract returns registered capabilities", () => {
  assert.deepEqual(
    resolveAnnotationAutosaveCapabilities({
      annotation: annotationCapability,
      exportApi: exportCapability,
    }),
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
    uploadStatus: "synced",
  });
  controls.scheduleAnnotationAutosave("doc-1");

  timers.flushAutosaveTimer();

  await waitFor(() => {
    assert.equal(controls.hasPendingAnnotationSave("doc-1"), false);
    assert.equal(
      getViewerState().documents["doc-1"]?.annotationSaveStatus,
      "error",
    );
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
    uploadStatus: "synced",
  });
  controls.scheduleAnnotationAutosave("doc-1");

  timers.flushAutosaveTimer();

  await waitFor(() => {
    assert.equal(controls.hasPendingAnnotationSave("doc-1"), false);
    assert.equal(
      getViewerState().documents["doc-1"]?.annotationSaveStatus,
      "error",
    );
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

  for (const uploadStatus of ["uploading", "error"] as const) {
    const { controls, getViewerState } = createAutosaveHarness({
      annotation: null,
      exportApi: null,
      uploadStatus,
    });
    const toastCount = toast.getToasts().length;
    controls.scheduleAnnotationAutosave("doc-1");

    timers.flushAutosaveTimer();

    assert.equal(controls.hasPendingAnnotationSave("doc-1"), true);
    assert.equal(
      getViewerState().documents["doc-1"]?.annotationSaveStatus,
      undefined,
    );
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
    assert.equal(
      getViewerState().documents["doc-1"]?.annotationSaveStatus,
      "saved",
    );
    assert.equal(getViewerState().documents["doc-1"]?.annotationRevision, 1);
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
  const { controls, getViewerState, updateDocument } = createAutosaveHarness({
    annotation: {
      forDocument: () => ({
        commit: () => ({ toPromise: () => commit.promise }),
        createAnnotation: () => ({}),
      }),
    },
    exportApi: {
      saveAsCopy: () => ({ toPromise: async () => new ArrayBuffer(4) }),
    },
    uploadStatus: "synced",
  });
  controls.scheduleAnnotationAutosave("doc-1");
  timers.flushAutosaveTimer();
  assert.equal(
    getViewerState().documents["doc-1"]?.annotationSaveStatus,
    "saving",
  );
  updateDocument({ uploadStatus: "error" });

  controls.scheduleAnnotationAutosave("doc-1");
  timers.flushAutosaveTimer();

  assert.equal(controls.hasPendingAnnotationSave("doc-1"), true);
  commit.resolve();
  await waitFor(() => assert.equal(calls.length, 1));
  assert.equal(controls.hasPendingAnnotationSave("doc-1"), true);
  assert.equal(timers.pendingTimerCount(), 0);
});

test("annotation autosave does not require capabilities to queue behind an active save", async (t) => {
  const timers = installWindowTimers(t);
  const calls = installAnnotationSaveFetch(t);
  const commit = createDeferred();
  const { annotationRef, controls, exportRef, getViewerState, updateDocument } =
    createAutosaveHarness({
      annotation: {
        forDocument: () => ({
          commit: () => ({ toPromise: () => commit.promise }),
          createAnnotation: () => ({}),
        }),
      },
      exportApi: {
        saveAsCopy: () => ({ toPromise: async () => new ArrayBuffer(4) }),
      },
      uploadStatus: "synced",
    });
  const toastCount = toast.getToasts().length;
  controls.scheduleAnnotationAutosave("doc-1");
  timers.flushAutosaveTimer();
  assert.equal(
    getViewerState().documents["doc-1"]?.annotationSaveStatus,
    "saving",
  );
  annotationRef.current = null;
  exportRef.current = null;

  controls.scheduleAnnotationAutosave("doc-1");
  timers.flushAutosaveTimer();

  assert.equal(controls.hasPendingAnnotationSave("doc-1"), true);
  assert.equal(toast.getToasts().length, toastCount);
  updateDocument({ uploadStatus: "error" });
  commit.resolve();
  await waitFor(() => assert.equal(calls.length, 1));
  assert.equal(controls.hasPendingAnnotationSave("doc-1"), true);
  assert.equal(timers.pendingTimerCount(), 0);
});

test("annotation autosave commit failures use backend failure path and preserve queued work", async (t) => {
  const timers = installWindowTimers(t);
  const consoleError = t.mock.method(console, "error", () => {});
  const commit = createDeferred();
  const { controls, getViewerState, updateDocument } = createAutosaveHarness({
    annotation: {
      forDocument: () => ({
        commit: () => ({ toPromise: () => commit.promise }),
        createAnnotation: () => ({}),
      }),
    },
    exportApi: {
      saveAsCopy: () => ({ toPromise: async () => new ArrayBuffer(4) }),
    },
    uploadStatus: "synced",
  });
  controls.scheduleAnnotationAutosave("doc-1");
  timers.flushAutosaveTimer();
  assert.equal(
    getViewerState().documents["doc-1"]?.annotationSaveStatus,
    "saving",
  );

  controls.scheduleAnnotationAutosave("doc-1");
  timers.flushAutosaveTimer();
  updateDocument({ uploadStatus: "error" });
  commit.reject(new Error("Commit failed"));

  await waitFor(() => {
    assert.equal(controls.hasPendingAnnotationSave("doc-1"), true);
    assert.equal(
      getViewerState().documents["doc-1"]?.annotationSaveStatus,
      "error",
    );
  });
  assert.equal(consoleError.mock.callCount(), 1);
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
  const { controls, getViewerState, updateDocument } = createAutosaveHarness({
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
    uploadStatus: "synced",
  });
  controls.scheduleAnnotationAutosave("doc-1");
  timers.flushAutosaveTimer();
  assert.equal(
    getViewerState().documents["doc-1"]?.annotationSaveStatus,
    "saving",
  );

  controls.scheduleAnnotationAutosave("doc-1");
  timers.flushAutosaveTimer();
  updateDocument({ uploadStatus: "error" });
  commit.resolve();

  await waitFor(() => {
    assert.equal(controls.hasPendingAnnotationSave("doc-1"), true);
    assert.equal(
      getViewerState().documents["doc-1"]?.annotationSaveStatus,
      "error",
    );
  });
  assert.equal(consoleError.mock.callCount(), 1);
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
  const { controls, getViewerState, updateDocument } = createAutosaveHarness({
    annotation: {
      forDocument: () => ({
        commit: () => ({ toPromise: () => commit.promise }),
        createAnnotation: () => ({}),
      }),
    },
    exportApi: {
      saveAsCopy: () => ({ toPromise: async () => new ArrayBuffer(4) }),
    },
    uploadStatus: "synced",
  });
  controls.scheduleAnnotationAutosave("doc-1");
  timers.flushAutosaveTimer();
  assert.equal(
    getViewerState().documents["doc-1"]?.annotationSaveStatus,
    "saving",
  );

  controls.scheduleAnnotationAutosave("doc-1");
  timers.flushAutosaveTimer();
  updateDocument({ uploadStatus: "error" });
  commit.resolve();

  await waitFor(() => {
    assert.equal(calls.length, 1);
    assert.equal(controls.hasPendingAnnotationSave("doc-1"), true);
    assert.equal(
      getViewerState().documents["doc-1"]?.annotationSaveStatus,
      "error",
    );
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

test("annotation autosave replays pending in-flight work after successful save", async (t) => {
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
    uploadStatus: "synced",
  });
  controls.scheduleAnnotationAutosave("doc-1");
  timers.flushAutosaveTimer();
  assert.equal(
    getViewerState().documents["doc-1"]?.annotationSaveStatus,
    "saving",
  );

  controls.scheduleAnnotationAutosave("doc-1");
  timers.flushAutosaveTimer();
  assert.equal(controls.hasPendingAnnotationSave("doc-1"), true);
  commit.resolve();
  await waitFor(() => assert.equal(calls.length, 2));

  assert.equal(controls.hasPendingAnnotationSave("doc-1"), false);
  assert.equal(
    getViewerState().documents["doc-1"]?.annotationSaveStatus,
    "saved",
  );
  assert.equal(getViewerState().documents["doc-1"]?.annotationRevision, 2);
  assert.equal(timers.pendingTimerCount(), 0);
});

test("annotation autosave preserves queued in-flight work after ordinary save failure", (t) => {
  const consoleError = t.mock.method(console, "error", () => {});
  const {
    dirtyAnnotations,
    getViewerState,
    saveRequestedDuringInFlight,
    setViewerState,
  } = createAutosaveState();
  const error = new Error("Backend save failed");

  reportAnnotationSaveFailure({
    error,
    setViewerState,
    viewerDocumentId: "doc-1",
  });

  assert.equal(dirtyAnnotations.has("doc-1"), true);
  assert.equal(saveRequestedDuringInFlight.has("doc-1"), true);
  assert.equal(
    hasPendingAnnotationSaveRequest({
      dirtyAnnotations,
      saveRequestedDuringInFlight,
      viewerDocumentId: "doc-1",
    }),
    true,
  );
  assert.equal(
    getViewerState().documents["doc-1"]?.annotationSaveStatus,
    "error",
  );
  assert.equal(consoleError.mock.callCount(), 1);
  assert.equal(lastToast()?.description, "Backend save failed");
});
