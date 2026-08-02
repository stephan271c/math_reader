import assert from "node:assert/strict";
import type { RefObject } from "react";
import { toast } from "sonner";
import type { ToastT } from "sonner";

import { saveAnnotatedDocumentPdf } from "@/lib/api-client/sdk.gen";
import { backendClient, responseData } from "@/lib/api/client";
import { logApiError } from "@/lib/frontend-logger";
import {
  createLocalUploadViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf/viewer-state";
import type {
  AnnotationAutosaveCapabilities,
  AnnotationCapability,
  ExportCapability,
} from "@/sections/pdf-viewer/adapter/embedpdf-capabilities";
import { taskToPromise } from "@/sections/pdf-viewer/adapter/embedpdf-capabilities";
import {
  AnnotationAutosaveCoordinator,
  type AnnotationAutosaveContext,
} from "@/sections/pdf-viewer/annotations/annotation-autosave-coordinator";
import type { WithTransientHighlightsSuspended } from "@/sections/pdf-viewer/highlights/transient-highlight-controller";
import { createViewerIdentityTestResolver } from "@/sections/pdf-viewer/test-utils";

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

export function installAnnotationSaveErrorLogger(t: {
  mock: {
    method: <T extends object, K extends keyof T>(
      object: T,
      methodName: K,
      implementation: T[K],
    ) => unknown;
  };
}): {
  callCount: () => number;
} {
  let callCount = 0;
  t.mock.method(console, "error", ((message: unknown) => {
    if (message === "Failed to save document annotations") {
      callCount += 1;
    }
  }) as typeof console.error);
  return {
    callCount: () => callCount,
  };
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

type AutosaveControls = Readonly<{
  handleAnnotationEvent: AnnotationAutosaveCoordinator["handleAnnotationEvent"];
}>;
type AutosaveUploadStatus = "uploading" | "error" | "synced";

function createAutosaveHarnessDocument(uploadState: AutosaveUploadStatus) {
  void uploadState;
  return createLocalUploadViewerDocumentSnapshot({
    viewerId: "doc-1",
    name: "Document.pdf",
    status: "loaded" as const,
    error: null,
  });
}

function createRef<T>(current: T): RefObject<T> {
  return { current };
}

export function createAutosaveHarness({
  annotation = annotationCapability,
  apiUrl = "http://api.test",
  exportApi = exportCapability,
  uploadState = "synced",
  withTransientHighlightsSuspended = async ({ run }) => await run(),
}: {
  annotation?: AnnotationCapability | null;
  apiUrl?: string;
  exportApi?: ExportCapability | null;
  uploadState?: AutosaveUploadStatus;
  withTransientHighlightsSuspended?: WithTransientHighlightsSuspended;
} = {}): {
  annotationAutosaveRef: RefObject<AnnotationAutosaveCapabilities | null>;
  closeViewerDocument: (viewerDocumentId?: string) => void;
  controls: AutosaveControls;
  emitDirtyAnnotationEvent: (viewerDocumentId?: string) => void;
  getViewerState: () => ViewerState;
  replaceCurrentDocumentWithoutRefreshingDocumentsRef: (
    backendDocumentId: string,
  ) => void;
  replaceCurrentDocument: (backendDocumentId: string) => void;
  setApiUrl: (apiUrl: string) => void;
  setUploadStatus: (status: AutosaveUploadStatus) => void;
  unmount: () => void;
} {
  let currentApiUrl = apiUrl;
  let viewerState: ViewerState = {
    activeDocumentId: "doc-1",
    openDocumentIds: ["doc-1"],
    documents: {
      "doc-1": createAutosaveHarnessDocument(uploadState),
    },
  };
  let localUploadBackendDocumentIds: Record<string, string> =
    uploadState === "synced" ? { "doc-1": "backend-doc-1" } : {};
  const annotationAutosaveRef =
    createRef<AnnotationAutosaveCapabilities | null>(
      annotation && exportApi ? { annotation, exportApi } : null,
    );
  const viewerIdentity = createViewerIdentityTestResolver({
    getLocalUploadBackendDocumentIds: () => localUploadBackendDocumentIds,
    getViewerState: () => viewerState,
  });
  const annotationAutosavePort = {
    getAutosaveHandle: () => {
      const capabilities = annotationAutosaveRef.current;
      if (!capabilities) return null;
      return {
        commitAnnotations: async (viewerDocumentId: string) => {
          const scope = capabilities.annotation.forDocument(viewerDocumentId);
          if (scope.commit) await taskToPromise(scope.commit());
        },
        exportAnnotatedPdf: (viewerDocumentId: string) =>
          taskToPromise(
            (
              capabilities.exportApi.forDocument?.(viewerDocumentId) ??
              capabilities.exportApi
            ).saveAsCopy(),
          ),
      };
    },
  };
  const makeContext = (): AnnotationAutosaveContext => ({
    annotationAutosavePort,
    apiUrl: currentApiUrl,
    viewerIdentity,
    withTransientHighlightsSuspended,
  });
  const coordinator = new AnnotationAutosaveCoordinator({
    context: makeContext(),
    initialOpenDocumentIds: viewerState.openDocumentIds,
    reportFailure: ({ error }) => {
      const message =
        error instanceof Error ? error.message : "Annotation save failed.";
      logApiError("Failed to save document annotations", error);
      toast.error("Annotation save failed", { description: message });
    },
    uploadAnnotatedPdf: ({
      apiUrl: requestApiUrl,
      backendDocumentId,
      file,
      signal,
    }) =>
      responseData(
        saveAnnotatedDocumentPdf({
          body: { file },
          client: backendClient(requestApiUrl),
          path: { document_id: backendDocumentId },
          signal,
        }),
      ),
  });
  const reconcile = () => coordinator.reconcileContext(makeContext());
  const controls: AutosaveControls = {
    handleAnnotationEvent: coordinator.handleAnnotationEvent,
  };

  return {
    annotationAutosaveRef,
    closeViewerDocument: (viewerDocumentId = "doc-1") => {
      const nextDocuments = { ...viewerState.documents };
      delete nextDocuments[viewerDocumentId];
      const nextLocalUploadBackendDocumentIds = {
        ...localUploadBackendDocumentIds,
      };
      delete nextLocalUploadBackendDocumentIds[viewerDocumentId];
      localUploadBackendDocumentIds = nextLocalUploadBackendDocumentIds;
      viewerState = {
        ...viewerState,
        activeDocumentId:
          viewerState.activeDocumentId === viewerDocumentId
            ? null
            : viewerState.activeDocumentId,
        openDocumentIds: viewerState.openDocumentIds.filter(
          (documentId) => documentId !== viewerDocumentId,
        ),
        documents: nextDocuments,
      };
      coordinator.reconcileOpenDocuments(viewerState.openDocumentIds);
      reconcile();
    },
    controls,
    emitDirtyAnnotationEvent: (viewerDocumentId = "doc-1") => {
      controls.handleAnnotationEvent({}, viewerDocumentId);
    },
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
          }),
        },
      };
      localUploadBackendDocumentIds = { "doc-1": backendDocumentId };
    },
    replaceCurrentDocument: (backendDocumentId) => {
      localUploadBackendDocumentIds = { "doc-1": backendDocumentId };
      viewerState = {
        ...viewerState,
        documents: {
          ...viewerState.documents,
          "doc-1": createLocalUploadViewerDocumentSnapshot({
            viewerId: "doc-1",
            name: "Replacement.pdf",
            status: "loaded",
            error: null,
          }),
        },
      };
      reconcile();
    },
    setApiUrl: (nextApiUrl) => {
      currentApiUrl = nextApiUrl;
      reconcile();
    },
    setUploadStatus: (status) => {
      localUploadBackendDocumentIds =
        status === "synced" ? { "doc-1": "backend-doc-1" } : {};
      viewerState = {
        ...viewerState,
        documents: { ...viewerState.documents },
      };
      reconcile();
    },
    unmount: () => coordinator.dispose(),
  };
}

export function installWindowTimers(t: { after: (fn: () => void) => void }): {
  flushAutosaveTimer: () => boolean;
  flushNextAutosaveTimer: () => boolean;
  hasAutosaveTimer: () => boolean;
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
  const flushNextAutosaveTimer = () => {
    const activeTimer = Array.from(timers).at(-1);
    if (!activeTimer) return false;
    const [timerId, handler] = activeTimer;
    timers.delete(timerId);
    handler();
    return true;
  };

  return {
    flushAutosaveTimer: flushNextAutosaveTimer,
    flushNextAutosaveTimer,
    hasAutosaveTimer: () => timers.size > 0,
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
  t: { after: (fn: () => void) => void },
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
