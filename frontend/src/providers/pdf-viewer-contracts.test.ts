import assert from "node:assert/strict";
import { test } from "node:test";
import type { Dispatch, SetStateAction } from "react";
import { toast } from "sonner";
import type { ToastT } from "sonner";

import type { ViewerState } from "@/lib/pdf-viewer-state";
import {
  ANNOTATION_AUTOSAVE_CAPABILITY_ERROR,
  resolveAnnotationAutosaveCapabilities,
  type AnnotationCapability,
  type ExportCapability,
} from "./pdf-viewer/embedpdf-capabilities";
import {
  hasPendingAnnotationSaveRequest,
  reportAnnotationSaveFailure,
  resolveAnnotationAutosaveCapabilitiesForSave,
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

test("annotation autosave capability contract requires export capability", () => {
  assert.throws(
    () =>
      resolveAnnotationAutosaveCapabilities({
        annotation: annotationCapability,
        exportApi: null,
        uploadStatus: undefined,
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
        uploadStatus: undefined,
      }),
    new RegExp(ANNOTATION_AUTOSAVE_CAPABILITY_ERROR),
  );
});

test("annotation autosave defers while local upload is pending or failed", () => {
  assert.equal(
    resolveAnnotationAutosaveCapabilities({
      annotation: null,
      exportApi: null,
      uploadStatus: "uploading",
    }),
    null,
  );
  assert.equal(
    resolveAnnotationAutosaveCapabilities({
      annotation: null,
      exportApi: null,
      uploadStatus: "error",
    }),
    null,
  );
});

test("annotation autosave capability contract returns registered capabilities", () => {
  assert.deepEqual(
    resolveAnnotationAutosaveCapabilities({
      annotation: annotationCapability,
      exportApi: exportCapability,
      uploadStatus: "synced",
    }),
    {
      annotation: annotationCapability,
      exportApi: exportCapability,
    },
  );
});

test("annotation autosave save boundary reports missing export capability", (t) => {
  const consoleError = t.mock.method(console, "error", () => {});
  const {
    dirtyAnnotations,
    getViewerState,
    saveRequestedDuringInFlight,
    setViewerState,
  } = createAutosaveState();

  const capabilities = resolveAnnotationAutosaveCapabilitiesForSave({
    annotation: annotationCapability,
    dirtyAnnotations,
    exportApi: null,
    saveRequestedDuringInFlight,
    setViewerState,
    uploadStatus: undefined,
    viewerDocumentId: "doc-1",
  });

  assert.equal(capabilities, null);
  assert.equal(dirtyAnnotations.has("doc-1"), false);
  assert.equal(saveRequestedDuringInFlight.has("doc-1"), false);
  assert.equal(
    getViewerState().documents["doc-1"]?.annotationSaveStatus,
    "error",
  );
  assert.equal(consoleError.mock.callCount(), 1);
  assert.equal(
    consoleError.mock.calls[0]?.arguments[0],
    "Failed to save document annotations",
  );
  assert.equal(lastToast()?.title, "Annotation save failed");
  assert.equal(lastToast()?.description, ANNOTATION_AUTOSAVE_CAPABILITY_ERROR);
});

test("annotation autosave save boundary reports missing annotation capability", (t) => {
  const consoleError = t.mock.method(console, "error", () => {});
  const {
    dirtyAnnotations,
    getViewerState,
    saveRequestedDuringInFlight,
    setViewerState,
  } = createAutosaveState();

  const capabilities = resolveAnnotationAutosaveCapabilitiesForSave({
    annotation: null,
    dirtyAnnotations,
    exportApi: exportCapability,
    saveRequestedDuringInFlight,
    setViewerState,
    uploadStatus: undefined,
    viewerDocumentId: "doc-1",
  });

  assert.equal(capabilities, null);
  assert.equal(dirtyAnnotations.has("doc-1"), false);
  assert.equal(saveRequestedDuringInFlight.has("doc-1"), false);
  assert.equal(
    getViewerState().documents["doc-1"]?.annotationSaveStatus,
    "error",
  );
  assert.equal(consoleError.mock.callCount(), 1);
  assert.equal(
    consoleError.mock.calls[0]?.arguments[0],
    "Failed to save document annotations",
  );
  assert.equal(lastToast()?.title, "Annotation save failed");
  assert.equal(lastToast()?.description, ANNOTATION_AUTOSAVE_CAPABILITY_ERROR);
});

test("annotation autosave save boundary defers upload states before requiring capabilities", (t) => {
  const consoleError = t.mock.method(console, "error", () => {});

  for (const uploadStatus of ["uploading", "error"] as const) {
    const {
      dirtyAnnotations,
      getViewerState,
      saveRequestedDuringInFlight,
      setViewerState,
    } = createAutosaveState();
    const toastCount = toast.getToasts().length;

    const capabilities = resolveAnnotationAutosaveCapabilitiesForSave({
      annotation: null,
      dirtyAnnotations,
      exportApi: null,
      saveRequestedDuringInFlight,
      setViewerState,
      uploadStatus,
      viewerDocumentId: "doc-1",
    });

    assert.equal(capabilities, null);
    assert.equal(dirtyAnnotations.has("doc-1"), true);
    assert.equal(saveRequestedDuringInFlight.has("doc-1"), true);
    assert.equal(
      getViewerState().documents["doc-1"]?.annotationSaveStatus,
      undefined,
    );
    assert.equal(toast.getToasts().length, toastCount);
  }

  assert.equal(consoleError.mock.callCount(), 0);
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
    dirtyAnnotations,
    error,
    saveRequestedDuringInFlight,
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
