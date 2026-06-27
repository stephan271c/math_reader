import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import {
  createElement,
  type Dispatch,
  type RefObject,
  type SetStateAction,
} from "react";
import { render } from "@testing-library/react";
import { toast } from "sonner";
import type { ToastT } from "sonner";

import {
  applyAnnotationSaveQueued,
  applyAnnotationSaveStarted,
  applyLocalUploadFailed,
  applyLocalUploadStarted,
  applyLocalUploadSynced,
  createLocalUploadViewerDocumentSnapshot,
  hasPendingAnnotationSave,
  type ViewerDocumentAnnotationSaveState,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import {
  ANNOTATION_AUTOSAVE_CAPABILITY_ERROR,
  requireAnnotationAutosaveCapabilities,
  type AnnotationCapability,
  type ExportCapability,
} from "./pdf-viewer/embedpdf-capabilities";
import type {
  ClearDocumentHighlightsTarget,
  ViewerHighlightAnnotationRef,
} from "./pdf-viewer/types";
import {
  reportAnnotationAutosaveInvariantFailure,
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
    applyAnnotationSaveStarted(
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
    ),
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
    upload: { status: "uploading", attemptId: "upload-attempt-1" },
  });
}

function createRef<T>(current: T): RefObject<T> {
  return { current };
}

function createAutosaveHarness({
  annotation = annotationCapability,
  clearDocumentHighlights = () => {},
  exportApi = exportCapability,
  highlightRefs = {},
  restoreDocumentHighlights = () => {},
  queueStateUpdates = false,
  uploadState = "synced",
}: {
  annotation?: AnnotationCapability | null;
  clearDocumentHighlights?: (target: ClearDocumentHighlightsTarget) => void;
  exportApi?: ExportCapability | null;
  highlightRefs?: Record<string, ViewerHighlightAnnotationRef[]>;
  queueStateUpdates?: boolean;
  restoreDocumentHighlights?: (
    documentId: string,
    refs: ViewerHighlightAnnotationRef[],
  ) => void;
  uploadState?: AutosaveUploadStatus;
} = {}): {
  annotationRef: RefObject<AnnotationCapability | null>;
  controls: AutosaveControls;
  exportRef: RefObject<ExportCapability | null>;
  flushQueuedStateUpdates: () => void;
  getViewerState: () => ViewerState;
  queuedStateUpdateCount: () => number;
  replaceCurrentDocument: (backendDocumentId: string) => void;
  replaceCurrentDocumentWithoutRefreshingDocumentsRef: (
    backendDocumentId: string,
  ) => void;
  setViewerState: Dispatch<SetStateAction<ViewerState>>;
  setUploadStatus: (status: AutosaveUploadStatus) => void;
} {
  let viewerState: ViewerState = {
    activeDocumentId: "doc-1",
    openDocumentIds: ["doc-1"],
    documents: {
      "doc-1": createAutosaveHarnessDocument(uploadState),
    },
  };
  const viewerStateRef = createRef(viewerState);
  const viewerDocumentsRef = createRef(viewerState.documents);
  const queuedStateUpdates: SetStateAction<ViewerState>[] = [];
  let renderedHarness: ReturnType<typeof render> | null = null;
  const commitViewerState = (nextState: ViewerState) => {
    viewerState = nextState;
    viewerStateRef.current = viewerState;
    viewerDocumentsRef.current = viewerState.documents;
    renderedHarness?.rerender(createElement(Harness));
  };
  const setViewerState: Dispatch<SetStateAction<ViewerState>> = (action) => {
    if (queueStateUpdates) {
      queuedStateUpdates.push(action);
      return;
    }
    commitViewerState(
      typeof action === "function" ? action(viewerState) : action,
    );
  };
  const flushQueuedStateUpdates = () => {
    while (queuedStateUpdates.length) {
      const action = queuedStateUpdates.shift();
      assert.ok(action);
      commitViewerState(
        typeof action === "function" ? action(viewerState) : action,
      );
    }
  };
  const annotationRef = createRef<AnnotationCapability | null>(annotation);
  const exportRef = createRef<ExportCapability | null>(exportApi);
  const highlightRefsRef = createRef(highlightRefs);
  let controls: AutosaveControls | null = null;

  function Harness() {
    controls = useAnnotationAutosave({
      annotationRef,
      apiUrl: "http://api.test",
      clearDocumentHighlights,
      exportRef,
      highlightRefs: highlightRefsRef,
      restoreDocumentHighlights,
      setViewerState,
      viewerState,
      viewerDocumentsRef,
    });
    return null;
  }

  renderedHarness = render(createElement(Harness));
  assert.ok(controls);

  return {
    annotationRef,
    controls,
    exportRef,
    flushQueuedStateUpdates,
    getViewerState: () => viewerState,
    queuedStateUpdateCount: () => queuedStateUpdates.length,
    replaceCurrentDocument: (backendDocumentId) => {
      commitViewerState({
        ...viewerState,
        documents: {
          ...viewerState.documents,
          "doc-1": createLocalUploadViewerDocumentSnapshot({
            viewerId: "doc-1",
            name: "Replacement.pdf",
            status: "loaded",
            error: null,
            upload: { status: "synced", backendDocumentId },
          }),
        },
      });
    },
    replaceCurrentDocumentWithoutRefreshingDocumentsRef: (
      backendDocumentId,
    ) => {
      viewerState = {
        ...viewerState,
        documents: {
          ...viewerState.documents,
          "doc-1": createLocalUploadViewerDocumentSnapshot({
            viewerId: "doc-1",
            name: "Replacement.pdf",
            status: "loaded",
            error: null,
            upload: { status: "synced", backendDocumentId },
          }),
        },
      };
      viewerStateRef.current = viewerState;
    },
    setViewerState,
    setUploadStatus: (status) => {
      setViewerState((current) => {
        if (status === "synced") {
          return applyLocalUploadSynced(current, "doc-1", "backend-doc-1");
        }
        if (status === "error") {
          return applyLocalUploadFailed(current, "doc-1", "Upload failed.");
        }
        return applyLocalUploadStarted(
          current,
          "doc-1",
          undefined,
          "upload-attempt-1",
        );
      });
    },
  };
}

function installWindowTimers(t: { after: (fn: () => void) => void }): {
  flushAutosaveTimer: () => void;
  pendingTimerCount: () => number;
} {
  const originalClearTimeout = window.clearTimeout;
  const originalSetTimeout = window.setTimeout;
  let nextTimerId = 1;
  const timers = new Map<number, () => void>();
  window.clearTimeout = (timerId) => {
    timers.delete(Number(timerId));
  };
  window.setTimeout = ((handler: () => void) => {
    const timerId = nextTimerId;
    nextTimerId += 1;
    timers.set(timerId, handler);
    return timerId;
  }) as typeof window.setTimeout;
  t.after(() => {
    window.clearTimeout = originalClearTimeout;
    window.setTimeout = originalSetTimeout;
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

test("annotation autosave releases capability-unavailable operation ids for retry", async (t) => {
  const timers = installWindowTimers(t);
  const consoleError = t.mock.method(console, "error", () => {});
  const calls = installAnnotationSaveFetch(t);
  t.mock.method(
    crypto,
    "randomUUID",
    () =>
      "00000000-0000-4000-8000-000000000001" as ReturnType<
        typeof crypto.randomUUID
      >,
  );
  const { controls, exportRef, getViewerState } = createAutosaveHarness({
    exportApi: null,
    uploadState: "synced",
  });

  controls.scheduleAnnotationAutosave("doc-1");
  timers.flushAutosaveTimer();

  await waitFor(() => {
    assert.equal(annotationStatus(getViewerState()), "error");
    assert.equal(controls.hasPendingAnnotationSave("doc-1"), false);
  });
  assert.equal(consoleError.mock.callCount(), 1);

  exportRef.current = exportCapability;
  controls.scheduleAnnotationAutosave("doc-1");
  timers.flushAutosaveTimer();

  await waitFor(() => {
    assert.equal(calls.length, 1);
    assert.equal(annotationStatus(getViewerState()), "saved");
  });
  assert.equal(annotationSaveRevision(getViewerState()), 1);
});

test("annotation autosave invariant failure skips stale backend documents", (t) => {
  const consoleError = t.mock.method(console, "error", () => {});
  let viewerState: ViewerState = {
    activeDocumentId: "doc-1",
    openDocumentIds: ["doc-1"],
    documents: {
      "doc-1": createLocalUploadViewerDocumentSnapshot({
        viewerId: "doc-1",
        name: "Replacement.pdf",
        status: "loaded",
        error: null,
        upload: { status: "synced", backendDocumentId: "backend-doc-2" },
      }),
    },
  };
  const setViewerState: Dispatch<SetStateAction<ViewerState>> = (action) => {
    viewerState = typeof action === "function" ? action(viewerState) : action;
  };

  reportAnnotationAutosaveInvariantFailure({
    expectedBackendDocumentId: "backend-doc-1",
    operationId: "save-operation-1",
    setViewerState,
    viewerDocumentId: "doc-1",
  });

  assert.equal(annotationStatus(viewerState), "idle");
  assert.equal(consoleError.mock.callCount(), 1);
  assert.equal(lastToast()?.title, "Annotation autosave unavailable");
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
  assert.ok(savedFile);
});

test("annotation autosave aborts save work when save start sees a stale backend document", async (t) => {
  const timers = installWindowTimers(t);
  const calls = installAnnotationSaveFetch(t);
  const clearedTargets: ClearDocumentHighlightsTarget[] = [];
  const restoredDocumentIds: string[] = [];
  let commitCalls = 0;
  let exportCalls = 0;
  const {
    controls,
    getViewerState,
    replaceCurrentDocumentWithoutRefreshingDocumentsRef,
  } = createAutosaveHarness({
    annotation: {
      forDocument: () => ({
        commit: () => {
          commitCalls += 1;
          return { toPromise: async () => undefined };
        },
        createAnnotation: () => ({}),
      }),
    },
    clearDocumentHighlights: (target) => {
      clearedTargets.push(target);
    },
    exportApi: {
      saveAsCopy: () => {
        exportCalls += 1;
        return { toPromise: async () => new ArrayBuffer(4) };
      },
    },
    highlightRefs: {
      "doc-1": [{} as ViewerHighlightAnnotationRef],
    },
    restoreDocumentHighlights: (documentId) => {
      restoredDocumentIds.push(documentId);
    },
  });

  controls.scheduleAnnotationAutosave("doc-1");
  replaceCurrentDocumentWithoutRefreshingDocumentsRef("backend-doc-2");
  timers.flushAutosaveTimer();

  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(calls.length, 0);
  assert.equal(commitCalls, 0);
  assert.equal(exportCalls, 0);
  assert.deepEqual(clearedTargets, []);
  assert.deepEqual(restoredDocumentIds, []);
  assert.equal(annotationStatus(getViewerState()), "idle");
  assert.equal(annotationSaveRevision(getViewerState()), undefined);
  assert.equal(timers.pendingTimerCount(), 0);
});

test("annotation autosave save start preserves earlier queued React updates", async (t) => {
  const timers = installWindowTimers(t);
  const calls = installAnnotationSaveFetch(t);
  let commitCalls = 0;
  let exportCalls = 0;
  const {
    controls,
    flushQueuedStateUpdates,
    getViewerState,
    queuedStateUpdateCount,
    setViewerState,
  } = createAutosaveHarness({
    annotation: {
      forDocument: () => ({
        commit: () => {
          commitCalls += 1;
          return { toPromise: async () => undefined };
        },
        createAnnotation: () => ({}),
      }),
    },
    exportApi: {
      saveAsCopy: () => {
        exportCalls += 1;
        return { toPromise: async () => new ArrayBuffer(4) };
      },
    },
    queueStateUpdates: true,
  });

  controls.scheduleAnnotationAutosave("doc-1");
  flushQueuedStateUpdates();
  assert.equal(annotationStatus(getViewerState()), "dirty");

  setViewerState((current) => ({
    ...current,
    activeDocumentId: "doc-2",
    openDocumentIds: [...current.openDocumentIds, "doc-2"],
  }));
  timers.flushAutosaveTimer();
  assert.equal(queuedStateUpdateCount(), 2);
  assert.equal(calls.length, 0);

  flushQueuedStateUpdates();
  await waitFor(() => assert.equal(calls.length, 1));
  flushQueuedStateUpdates();
  assert.equal(annotationStatus(getViewerState()), "saved");
  assert.equal(getViewerState().activeDocumentId, "doc-2");
  assert.equal(commitCalls, 1);
  assert.equal(exportCalls, 1);
  assert.equal(timers.pendingTimerCount(), 0);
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

test("annotation autosave commit failures after upload deferral are stale no-ops", async (t) => {
  const timers = installWindowTimers(t);
  const consoleError = t.mock.method(console, "error", () => {});
  const toastCount = toast.getToasts().length;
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
    assert.equal(consoleError.mock.callCount(), 0);
  });
  assert.equal(toast.getToasts().length, toastCount);
  assert.equal(timers.pendingTimerCount(), 0);
});

test("annotation autosave export failures after upload deferral are stale no-ops", async (t) => {
  const timers = installWindowTimers(t);
  const consoleError = t.mock.method(console, "error", () => {});
  const toastCount = toast.getToasts().length;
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
    assert.equal(consoleError.mock.callCount(), 0);
  });
  assert.equal(toast.getToasts().length, toastCount);
  assert.equal(timers.pendingTimerCount(), 0);
});

test("annotation autosave backend upload failures after upload deferral are stale no-ops", async (t) => {
  const timers = installWindowTimers(t);
  const calls = installAnnotationSaveFetch(t, () => {
    throw new Error("Backend upload failed");
  });
  const consoleError = t.mock.method(console, "error", () => {});
  const toastCount = toast.getToasts().length;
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
    assert.equal(consoleError.mock.callCount(), 0);
  });
  assert.equal(toast.getToasts().length, toastCount);
  assert.equal(timers.pendingTimerCount(), 0);
});

test("annotation autosave replays queued in-flight work after successful save", async (t) => {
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
  await waitFor(() => assert.equal(calls.length, 2));

  assert.equal(controls.hasPendingAnnotationSave("doc-1"), false);
  assert.equal(annotationStatus(getViewerState()), "saved");
  assert.equal(annotationSaveRevision(getViewerState()), 2);
  assert.equal(timers.pendingTimerCount(), 0);
});

test("annotation autosave preserves queued in-flight work after ordinary save failure", (t) => {
  const consoleError = t.mock.method(console, "error", () => {});
  const { getViewerState, setViewerState } = createAutosaveState();
  const error = new Error("Backend save failed");

  reportAnnotationSaveFailure({
    error,
    expectedBackendDocumentId: "backend-doc-1",
    operationId: "doc-1:annotation-save",
    setViewerState,
    viewerDocumentId: "doc-1",
  });

  assert.equal(hasPendingAnnotationSave(getViewerState(), "doc-1"), true);
  assert.equal(annotationStatus(getViewerState()), "queued");
  assert.equal(consoleError.mock.callCount(), 1);
  assert.equal(lastToast()?.description, "Backend save failed");
});

test("annotation autosave failure report skips stale backend documents", (t) => {
  const consoleError = t.mock.method(console, "error", () => {});
  const toastCount = toast.getToasts().length;
  let viewerState: ViewerState = {
    activeDocumentId: "doc-1",
    openDocumentIds: ["doc-1"],
    documents: {
      "doc-1": {
        ...createLocalUploadViewerDocumentSnapshot({
          viewerId: "doc-1",
          name: "Replacement.pdf",
          status: "loaded",
          error: null,
          upload: { status: "synced", backendDocumentId: "backend-doc-2" },
        }),
        annotationSave: { status: "saving", operationId: "save-operation-1" },
      },
    },
  };
  const setViewerState: Dispatch<SetStateAction<ViewerState>> = (action) => {
    viewerState = typeof action === "function" ? action(viewerState) : action;
  };

  reportAnnotationSaveFailure({
    error: new Error("Backend save failed"),
    expectedBackendDocumentId: "backend-doc-1",
    operationId: "save-operation-2",
    setViewerState,
    viewerDocumentId: "doc-1",
  });

  assert.equal(annotationStatus(viewerState), "saving");
  assert.equal(consoleError.mock.callCount(), 0);
  assert.equal(toast.getToasts().length, toastCount);
});
