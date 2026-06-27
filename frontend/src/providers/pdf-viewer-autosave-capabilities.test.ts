import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { type Dispatch, type SetStateAction } from "react";
import { toast } from "sonner";

import {
  createLocalUploadViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import {
  ANNOTATION_AUTOSAVE_CAPABILITY_ERROR,
  requireAnnotationAutosaveCapabilities,
} from "./pdf-viewer/embedpdf-capabilities";
import { reportAnnotationAutosaveInvariantFailure } from "./pdf-viewer/use-annotation-autosave";
import {
  annotationCapability,
  annotationSaveRevision,
  annotationStatus,
  createAutosaveHarness,
  exportCapability,
  installAnnotationSaveFetch,
  installWindowTimers,
  lastToast,
  waitFor,
} from "./pdf-viewer-autosave-test-utils";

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
