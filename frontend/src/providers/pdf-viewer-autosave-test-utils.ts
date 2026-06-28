import assert from "node:assert/strict";
import { createElement, type RefObject } from "react";
import { render } from "@testing-library/react";
import { toast } from "sonner";
import type { ToastT } from "sonner";

import {
  applyLocalUploadFailed,
  applyLocalUploadStarted,
  applyLocalUploadSynced,
  createLocalUploadViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import type {
  AnnotationAutosaveCapabilities,
  AnnotationCapability,
  ExportCapability,
} from "./pdf-viewer/embedpdf-capabilities";
import type {
  ClearDocumentHighlightsTarget,
  ViewerHighlightAnnotationRef,
} from "./pdf-viewer/types";
import { useAnnotationAutosave } from "./pdf-viewer/use-annotation-autosave";

export const exportCapability: ExportCapability = {
  saveAsCopy: () => ({ toPromise: async () => new ArrayBuffer(0) }),
};

export const annotationCapability: AnnotationCapability = {
  forDocument: () => ({
    createAnnotation: () => ({}),
  }),
};

export function lastToast(): ToastT {
  const toastEntry = toast.getToasts().at(-1);
  assert.ok(toastEntry);
  assert.equal("dismiss" in toastEntry, false);
  return toastEntry;
}

export function createDeferred<T = void>(): {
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

export function createAutosaveHarness({
  annotation = annotationCapability,
  apiUrl = "http://api.test",
  clearDocumentHighlights = () => {},
  exportApi = exportCapability,
  highlightRefs = {},
  restoreDocumentHighlights = () => {},
  uploadState = "synced",
}: {
  annotation?: AnnotationCapability | null;
  apiUrl?: string;
  clearDocumentHighlights?: (target: ClearDocumentHighlightsTarget) => void;
  exportApi?: ExportCapability | null;
  highlightRefs?: Record<string, ViewerHighlightAnnotationRef[]>;
  restoreDocumentHighlights?: (
    documentId: string,
    refs: ViewerHighlightAnnotationRef[],
  ) => void;
  uploadState?: AutosaveUploadStatus;
} = {}): {
  annotationAutosaveRef: RefObject<AnnotationAutosaveCapabilities | null>;
  controls: AutosaveControls;
  getViewerState: () => ViewerState;
  replaceCurrentDocumentWithoutRefreshingDocumentsRef: (
    backendDocumentId: string,
  ) => void;
  replaceCurrentDocument: (backendDocumentId: string) => void;
  setApiUrl: (apiUrl: string) => void;
  setUploadStatus: (status: AutosaveUploadStatus) => void;
} {
  let currentApiUrl = apiUrl;
  let viewerState: ViewerState = {
    activeDocumentId: "doc-1",
    openDocumentIds: ["doc-1"],
    documents: {
      "doc-1": createAutosaveHarnessDocument(uploadState),
    },
  };
  const viewerDocumentsRef = createRef(viewerState.documents);
  const annotationAutosaveRef =
    createRef<AnnotationAutosaveCapabilities | null>(
      annotation && exportApi ? { annotation, exportApi } : null,
    );
  const highlightRefsRef = createRef(highlightRefs);
  let controls: AutosaveControls | null = null;
  let renderedHarness: ReturnType<typeof render> | null = null;

  function rerender(nextState: ViewerState) {
    viewerState = nextState;
    viewerDocumentsRef.current = viewerState.documents;
    renderedHarness?.rerender(createElement(Harness));
  }

  function Harness() {
    controls = useAnnotationAutosave({
      annotationAutosaveRef,
      apiUrl: currentApiUrl,
      clearDocumentHighlights,
      highlightRefs: highlightRefsRef,
      restoreDocumentHighlights,
      viewerState,
      viewerDocumentsRef,
    });
    return null;
  }

  renderedHarness = render(createElement(Harness));
  assert.ok(controls);

  return {
    annotationAutosaveRef,
    controls,
    getViewerState: () => viewerState,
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
    },
    replaceCurrentDocument: (backendDocumentId) => {
      rerender({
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
    setApiUrl: (nextApiUrl) => {
      currentApiUrl = nextApiUrl;
      renderedHarness?.rerender(createElement(Harness));
    },
    setUploadStatus: (status) => {
      if (status === "synced") {
        rerender(applyLocalUploadSynced(viewerState, "doc-1", "backend-doc-1"));
        return;
      }
      if (status === "error") {
        rerender(applyLocalUploadFailed(viewerState, "doc-1", "Upload failed."));
        return;
      }
      rerender(
        applyLocalUploadStarted(
          viewerState,
          "doc-1",
          undefined,
          "upload-attempt-1",
        ),
      );
    },
  };
}

export function installWindowTimers(t: { after: (fn: () => void) => void }): {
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

export function installAnnotationSaveFetch(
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

export async function waitFor(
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
