import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { toast } from "sonner";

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

test("annotation autosave hook does not expose a direct save operation", () => {
  const { controls } = createAutosaveHarness();

  assert.equal("saveDocumentAnnotations" in controls, false);
});

test("annotation autosave scheduler ignores missing export capability", (t) => {
  const timers = installWindowTimers(t);
  const consoleError = t.mock.method(console, "error", () => {});
  const toastCount = toast.getToasts().length;
  const { controls, getViewerState } = createAutosaveHarness({
    exportApi: null,
    uploadState: "synced",
  });

  controls.scheduleAnnotationAutosave("doc-1");

  assert.equal(controls.hasPendingAnnotationSave("doc-1"), false);
  assert.equal(annotationStatus(getViewerState()), "idle");
  assert.equal(timers.pendingTimerCount(), 0);
  assert.equal(consoleError.mock.callCount(), 0);
  assert.equal(toast.getToasts().length, toastCount);
});

test("annotation autosave scheduler ignores missing annotation capability", (t) => {
  const timers = installWindowTimers(t);
  const consoleError = t.mock.method(console, "error", () => {});
  const toastCount = toast.getToasts().length;
  const { controls, getViewerState } = createAutosaveHarness({
    annotation: null,
    uploadState: "synced",
  });

  controls.scheduleAnnotationAutosave("doc-1");

  assert.equal(controls.hasPendingAnnotationSave("doc-1"), false);
  assert.equal(annotationStatus(getViewerState()), "idle");
  assert.equal(timers.pendingTimerCount(), 0);
  assert.equal(consoleError.mock.callCount(), 0);
  assert.equal(toast.getToasts().length, toastCount);
});

test("annotation autosave schedules after validated capabilities become available", async (t) => {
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
  const { annotationAutosaveRef, controls, getViewerState } =
    createAutosaveHarness({
      exportApi: null,
      uploadState: "synced",
    });

  controls.scheduleAnnotationAutosave("doc-1");

  assert.equal(annotationStatus(getViewerState()), "idle");
  assert.equal(controls.hasPendingAnnotationSave("doc-1"), false);
  assert.equal(timers.pendingTimerCount(), 0);

  annotationAutosaveRef.current = {
    annotation: annotationCapability,
    exportApi: exportCapability,
  };
  controls.scheduleAnnotationAutosave("doc-1");
  timers.flushAutosaveTimer();

  await waitFor(() => {
    assert.equal(calls.length, 1);
    assert.equal(annotationStatus(getViewerState()), "saved");
  });
  assert.equal(annotationSaveRevision(getViewerState()), 1);
  assert.equal(consoleError.mock.callCount(), 0);
});

test("annotation autosave ordinary export failures still report save failure", async (t) => {
  const timers = installWindowTimers(t);
  const consoleError = t.mock.method(console, "error", () => {});
  const { controls, getViewerState } = createAutosaveHarness({
    exportApi: {
      saveAsCopy: () => ({
        toPromise: async () => {
          throw new Error("Export failed");
        },
      }),
    },
  });

  controls.scheduleAnnotationAutosave("doc-1");
  timers.flushAutosaveTimer();

  await waitFor(() => {
    assert.equal(annotationStatus(getViewerState()), "error");
    assert.equal(controls.hasPendingAnnotationSave("doc-1"), false);
    assert.equal(consoleError.mock.callCount(), 1);
  });
  assert.equal(lastToast()?.title, "Annotation save failed");
  assert.equal(lastToast()?.description, "Export failed");
});

test("annotation autosave scheduler ignores upload states when autosave is unavailable", (t) => {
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

    assert.equal(controls.hasPendingAnnotationSave("doc-1"), false);
    assert.equal(annotationStatus(getViewerState()), "idle");
    assert.equal(toast.getToasts().length, toastCount);
    assert.equal(timers.pendingTimerCount(), 0);
  }

  assert.equal(consoleError.mock.callCount(), 0);
});
