import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { toast } from "sonner";

import {
  annotationCapability,
  createAutosaveHarness,
  exportCapability,
  installAnnotationSaveErrorLogger,
  installAnnotationSaveFetch,
  installWindowTimers,
  lastToast,
  waitFor,
} from "./autosave-test-utils";

test("annotation autosave hook only exposes annotation event handling", () => {
  const { controls } = createAutosaveHarness();

  assert.deepEqual(Object.keys(controls), ["handleAnnotationEvent"]);
  assert.equal("saveDocumentAnnotations" in controls, false);
});

test("annotation autosave ignores dirty events without export capability", async (t) => {
  installWindowTimers(t);
  const calls = installAnnotationSaveFetch(t);
  const autosaveErrors = installAnnotationSaveErrorLogger(t);
  const toastCount = toast.getToasts().length;
  const { emitDirtyAnnotationEvent } = createAutosaveHarness({
    exportApi: null,
    uploadState: "synced",
  });

  emitDirtyAnnotationEvent();
  await Promise.resolve();

  assert.equal(calls.length, 0);
  assert.equal(autosaveErrors.callCount(), 0);
  assert.equal(toast.getToasts().length, toastCount);
});

test("annotation autosave ignores dirty events without annotation capability", async (t) => {
  installWindowTimers(t);
  const calls = installAnnotationSaveFetch(t);
  const autosaveErrors = installAnnotationSaveErrorLogger(t);
  const toastCount = toast.getToasts().length;
  const { emitDirtyAnnotationEvent } = createAutosaveHarness({
    annotation: null,
    uploadState: "synced",
  });

  emitDirtyAnnotationEvent();
  await Promise.resolve();

  assert.equal(calls.length, 0);
  assert.equal(autosaveErrors.callCount(), 0);
  assert.equal(toast.getToasts().length, toastCount);
});

test("annotation autosave schedules after validated capabilities become available", async (t) => {
  const timers = installWindowTimers(t);
  const autosaveErrors = installAnnotationSaveErrorLogger(t);
  const calls = installAnnotationSaveFetch(t);
  const { annotationAutosaveRef, emitDirtyAnnotationEvent } =
    createAutosaveHarness({
      exportApi: null,
      uploadState: "synced",
    });

  emitDirtyAnnotationEvent();

  annotationAutosaveRef.current = {
    annotation: annotationCapability,
    exportApi: exportCapability,
  };
  emitDirtyAnnotationEvent();
  timers.flushAutosaveTimer();

  await waitFor(() => assert.equal(calls.length, 1));
  assert.equal(autosaveErrors.callCount(), 0);
});

test("annotation autosave handles dirty annotation events and ignores viewer-only events", async (t) => {
  const timers = installWindowTimers(t);
  const calls = installAnnotationSaveFetch(t);
  const { controls } = createAutosaveHarness();

  controls.handleAnnotationEvent({ documentId: "doc-1", type: "loaded" });
  controls.handleAnnotationEvent({
    annotation: { custom: { transient: true } },
    documentId: "doc-1",
  });
  controls.handleAnnotationEvent({
    annotation: { object: { custom: { transient: true } } },
    documentId: "doc-1",
  });

  controls.handleAnnotationEvent({}, "doc-1");
  timers.flushAutosaveTimer();

  await waitFor(() => assert.equal(calls.length, 1));
});

test("annotation autosave ordinary export failures are visible and a later change retries", async (t) => {
  const timers = installWindowTimers(t);
  const autosaveErrors = installAnnotationSaveErrorLogger(t);
  const calls = installAnnotationSaveFetch(t);
  let failExport = true;
  const { emitDirtyAnnotationEvent } = createAutosaveHarness({
    exportApi: {
      saveAsCopy: () => ({
        toPromise: async () => {
          if (failExport) {
            throw new Error("Export failed");
          }
          return new ArrayBuffer(4);
        },
      }),
    },
  });

  emitDirtyAnnotationEvent();
  timers.flushAutosaveTimer();

  await waitFor(() => {
    assert.equal(autosaveErrors.callCount(), 1);
  });
  assert.equal(lastToast()?.title, "Annotation save failed");
  assert.equal(lastToast()?.description, "Export failed");

  failExport = false;
  emitDirtyAnnotationEvent();
  timers.flushAutosaveTimer();

  await waitFor(() => assert.equal(calls.length, 1));
});

test("annotation autosave ignores upload states when autosave is unavailable", (t) => {
  installWindowTimers(t);
  const autosaveErrors = installAnnotationSaveErrorLogger(t);

  for (const uploadState of ["uploading", "error"] as const) {
    const { emitDirtyAnnotationEvent } = createAutosaveHarness({
      annotation: null,
      exportApi: null,
      uploadState,
    });
    const toastCount = toast.getToasts().length;
    emitDirtyAnnotationEvent();

    assert.equal(toast.getToasts().length, toastCount);
  }

  assert.equal(autosaveErrors.callCount(), 0);
});
