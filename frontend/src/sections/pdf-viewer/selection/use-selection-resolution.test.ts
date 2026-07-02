import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { toast } from "sonner";

import { createLocalUploadViewerDocumentSnapshot } from "@/lib/pdf-viewer-state";
import {
  createSelectionHarness,
  createSelectionReader,
  existingPendingSelection,
  installSelectionResolveFetch,
  jsonResponse,
  lastToast,
  resolvedSelectionResponse,
  selectionChange,
  syncedLocalDocument,
  unrelatedPendingSelection,
} from "./use-selection-resolution-test-utils";

test("backend selection resolution applies resolved text and visible expansion", async (t) => {
  const calls = installSelectionResolveFetch(t, () =>
    jsonResponse(
      resolvedSelectionResponse({
        line_regions: [
          {
            bbox_2d: ["11", "12", "13", "14"],
            page_index: 1,
          },
        ],
        resolved_pages: [
          {
            page_index: 1,
            rects: [{ x0: 4, x1: 6, y0: 5, y1: 7 }],
          },
        ],
        selection_expansion: {
          expanded_offsets: { end: 60, start: 10 },
          expanded_statement_indices: [2],
          expanded_statement_names: ["Theorem 2"],
          original_offsets: { end: 30, start: 10 },
          threshold: 0.5,
        },
      }),
    ),
  );
  const { controls, getPendingSelection, getVisibleHighlights } =
    createSelectionHarness();

  await controls.syncPendingSelection(selectionChange());

  assert.equal(calls.length, 1);
  assert.deepEqual(getPendingSelection()?.identity, {
    type: "backend",
    backendDocumentId: "backend-doc",
    viewerDocumentId: "viewer-doc",
  });
  assert.equal(getPendingSelection()?.text, "Resolved markdown");
  assert.deepEqual(getVisibleHighlights("viewer-doc"), [
    { bbox_2d: [11, 12, 13, 14], page_index: 1 },
  ]);
});

test("backend selection resolution publishes fallback when expansion highlight is rejected", async (t) => {
  const toastCount = toast.getToasts().length;
  const calls = installSelectionResolveFetch(t, () =>
    jsonResponse(
      resolvedSelectionResponse({
        line_regions: [
          {
            bbox_2d: [11, 12, 13, 14],
            page_index: 1,
          },
        ],
        resolved_pages: [
          {
            page_index: 1,
            rects: [{ x0: 4, x1: 6, y0: 5, y1: 7 }],
          },
        ],
        selection_expansion: {
          expanded_offsets: { end: 60, start: 10 },
          expanded_statement_indices: [2],
          expanded_statement_names: ["Theorem 2"],
          original_offsets: { end: 30, start: 10 },
          threshold: 0.5,
        },
      }),
    ),
  );
  const {
    controls,
    getPendingSelection,
    getVisibleHighlights,
    highlightEvents,
  } = createSelectionHarness({ highlightOpenDocumentRegionsResult: false });

  await controls.syncPendingSelection(selectionChange());

  assert.equal(calls.length, 1);
  assert.deepEqual(getPendingSelection()?.identity, {
    type: "backend",
    backendDocumentId: "backend-doc",
    viewerDocumentId: "viewer-doc",
  });
  assert.equal(getPendingSelection()?.text, "Raw PDF text");
  assert.equal(getPendingSelection()?.selection_expansion, undefined);
  assert.deepEqual(getVisibleHighlights("viewer-doc"), []);
  assert.deepEqual(
    highlightEvents.map((event) => event.type),
    ["highlight", "clear"],
  );
  assert.equal(toast.getToasts().length, toastCount + 1);
  assert.equal(lastToast().title, "PDF annotations are still initializing.");
});

test("backend selection resolution surfaces incoherent expansion highlight failure without fallback", async (t) => {
  const toastCount = toast.getToasts().length;
  const calls = installSelectionResolveFetch(t, () =>
    jsonResponse(
      resolvedSelectionResponse({
        line_regions: [
          {
            bbox_2d: [11, 12, 13, 14],
            page_index: 1,
          },
        ],
        resolved_pages: [
          {
            page_index: 1,
            rects: [{ x0: 4, x1: 6, y0: 5, y1: 7 }],
          },
        ],
        selection_expansion: {
          expanded_offsets: { end: 60, start: 10 },
          expanded_statement_indices: [2],
          expanded_statement_names: ["Theorem 2"],
          original_offsets: { end: 30, start: 10 },
          threshold: 0.5,
        },
      }),
    ),
  );
  const { controls, getPendingSelection, getVisibleHighlights } =
    createSelectionHarness({
      highlightOpenDocumentRegionsError: new Error("incoherent highlight state"),
    });

  await controls.syncPendingSelection(selectionChange());

  assert.equal(calls.length, 1);
  assert.equal(getPendingSelection(), null);
  assert.deepEqual(getVisibleHighlights("viewer-doc"), [
    { bbox_2d: [11, 12, 13, 14], page_index: 1 },
  ]);
  assert.equal(toast.getToasts().length, toastCount + 1);
  assert.equal(lastToast().title, "PDF annotations are still initializing.");
});

test("resolved selections without expansion clear transient viewer highlights", async (t) => {
  installSelectionResolveFetch(t, () =>
    jsonResponse(resolvedSelectionResponse()),
  );
  const harness = createSelectionHarness();
  harness.seedVisibleHighlights("viewer-doc");
  assert.notDeepEqual(harness.getVisibleHighlights("viewer-doc"), []);

  await harness.controls.syncPendingSelection(selectionChange());

  assert.deepEqual(harness.getPendingSelection()?.identity, {
    type: "backend",
    backendDocumentId: "backend-doc",
    viewerDocumentId: "viewer-doc",
  });
  assert.equal(harness.getPendingSelection()?.text, "Resolved markdown");
  assert.deepEqual(harness.getVisibleHighlights("viewer-doc"), []);
});

test("invalid resolved selections show fallback and leave no expansion highlight", async (t) => {
  const toastCount = toast.getToasts().length;
  const originalError = console.error;
  t.after(() => {
    console.error = originalError;
  });
  console.error = () => {};
  const calls = installSelectionResolveFetch(t, () =>
    jsonResponse(
      resolvedSelectionResponse({
        line_regions: [{ bbox_2d: [11, 12, 13, 14], page_index: 1 }],
        resolved_pages: [
          { page_index: 1, rects: [{ x0: 4, x1: 4, y0: 5, y1: 7 }] },
        ],
        selection_expansion: {
          expanded_offsets: { end: 60, start: 10 },
          expanded_statement_indices: [2],
          expanded_statement_names: ["Theorem 2"],
          original_offsets: { end: 30, start: 10 },
          threshold: 0.5,
        },
      }),
    ),
  );
  const harness = createSelectionHarness();
  harness.seedVisibleHighlights("viewer-doc");

  await harness.controls.syncPendingSelection(selectionChange());

  assert.equal(calls.length, 1);
  assert.deepEqual(harness.getPendingSelection()?.identity, {
    type: "backend",
    backendDocumentId: "backend-doc",
    viewerDocumentId: "viewer-doc",
  });
  assert.equal(harness.getPendingSelection()?.text, "Raw PDF text");
  assert.deepEqual(harness.getVisibleHighlights("viewer-doc"), []);
  assert.equal(toast.getToasts().length, toastCount + 1);
  const toastEntry = lastToast();
  assert.equal(toastEntry.title, "Selection resolution failed");
  assert.equal(
    toastEntry.description,
    "Using raw PDF text because OCR or alignment is unavailable.",
  );
});

test("local-only selections preserve explicit viewer identity without backend resolution", async (t) => {
  const calls = installSelectionResolveFetch(t, () => {
    throw new Error("Local-only selection should not call the backend");
  });
  const harness = createSelectionHarness({
    viewerDocuments: {
      "viewer-local": createLocalUploadViewerDocumentSnapshot({
        viewerId: "viewer-local",
        name: "Local Paper.pdf",
        status: "loaded",
        error: null,
      }),
    },
  });
  harness.seedVisibleHighlights("viewer-local");

  await harness.controls.syncPendingSelection(
    selectionChange({ documentId: "viewer-local" }),
  );

  assert.equal(calls.length, 0);
  assert.deepEqual(harness.getPendingSelection()?.identity, {
    type: "viewer",
    viewerDocumentId: "viewer-local",
  });
  assert.equal(harness.getPendingSelection()?.text, "Raw PDF text");
  assert.deepEqual(harness.getVisibleHighlights("viewer-local"), []);
});

test("malformed viewer selection clears pending selection and viewer highlights", async (t) => {
  const calls = installSelectionResolveFetch(t, () => {
    throw new Error("Malformed selection should not call the backend");
  });
  const harness = createSelectionHarness({
    initialPendingSelection: existingPendingSelection,
  });
  harness.seedVisibleHighlights("viewer-doc");

  await harness.controls.syncPendingSelection(
    selectionChange({
      reader: createSelectionReader({
        formattedSelections: [
          {
            pageIndex: 0,
            rect: {},
            segmentRects: [],
          },
        ],
      }),
    }),
  );

  assert.equal(calls.length, 0);
  assert.equal(harness.getPendingSelection(), null);
  assert.deepEqual(harness.getVisibleHighlights("viewer-doc"), []);
});

test("selected-text capture failure clears pending selection and viewer highlights", async (t) => {
  const calls = installSelectionResolveFetch(t, () => {
    throw new Error("Capture failure should not call the backend");
  });
  const harness = createSelectionHarness({
    initialPendingSelection: existingPendingSelection,
  });
  harness.seedVisibleHighlights("viewer-doc");

  await harness.controls.syncPendingSelection(
    selectionChange({
      reader: createSelectionReader({
        selectedTextPromise: Promise.reject(new Error("Capture failed")),
      }),
    }),
  );

  assert.equal(calls.length, 0);
  assert.equal(harness.getPendingSelection(), null);
  assert.deepEqual(harness.getVisibleHighlights("viewer-doc"), []);
});

test("selected-text capture failure preserves unrelated pending selection", async (t) => {
  const calls = installSelectionResolveFetch(t, () => {
    throw new Error("Capture failure should not call the backend");
  });
  const harness = createSelectionHarness({
    initialPendingSelection: unrelatedPendingSelection,
    localUploadBackendDocumentIds: {
      "other-viewer-doc": "other-backend-doc",
      "viewer-doc": "backend-doc",
    },
    viewerDocuments: {
      "other-viewer-doc": syncedLocalDocument({
        backendDocumentId: "other-backend-doc",
        name: "Other Paper.pdf",
        viewerId: "other-viewer-doc",
      }),
      "viewer-doc": syncedLocalDocument({
        backendDocumentId: "backend-doc",
        name: "Active Paper.pdf",
        viewerId: "viewer-doc",
      }),
    },
  });
  harness.seedVisibleHighlights("viewer-doc");
  harness.seedVisibleHighlights("other-viewer-doc", [
    { bbox_2d: [201, 202, 203, 204], page_index: 1 },
  ]);

  await harness.controls.syncPendingSelection(
    selectionChange({
      reader: createSelectionReader({
        selectedTextPromise: Promise.reject(new Error("Capture failed")),
      }),
    }),
  );

  assert.equal(calls.length, 0);
  assert.equal(harness.getPendingSelection(), unrelatedPendingSelection);
  assert.deepEqual(harness.getVisibleHighlights("viewer-doc"), []);
  assert.deepEqual(harness.getVisibleHighlights("other-viewer-doc"), [
    { bbox_2d: [201, 202, 203, 204], page_index: 1 },
  ]);
});

test("backend resolution failure shows fallback and clears visible expansion highlights", async (t) => {
  const toastCount = toast.getToasts().length;
  const originalError = console.error;
  t.after(() => {
    console.error = originalError;
  });
  console.error = () => {};
  const calls = installSelectionResolveFetch(t, () => {
    throw new Error("Backend unavailable");
  });
  const harness = createSelectionHarness();
  harness.seedVisibleHighlights("viewer-doc");

  await harness.controls.syncPendingSelection(selectionChange());

  assert.equal(calls.length, 1);
  assert.deepEqual(harness.getPendingSelection()?.identity, {
    type: "backend",
    backendDocumentId: "backend-doc",
    viewerDocumentId: "viewer-doc",
  });
  assert.equal(harness.getPendingSelection()?.text, "Raw PDF text");
  assert.deepEqual(harness.getVisibleHighlights("viewer-doc"), []);
  assert.equal(toast.getToasts().length, toastCount + 1);
  const toastEntry = lastToast();
  assert.equal(toastEntry.title, "Selection resolution failed");
  assert.equal(
    toastEntry.description,
    "Using raw PDF text because OCR or alignment is unavailable.",
  );
});

test("selection loss clears pending selection state and viewer highlights", async () => {
  const harness = createSelectionHarness({
    initialPendingSelection: existingPendingSelection,
  });
  harness.seedVisibleHighlights("viewer-doc");

  await harness.controls.syncPendingSelection(
    selectionChange({ hasSelection: false }),
  );

  assert.equal(harness.getPendingSelection(), null);
  assert.deepEqual(harness.getVisibleHighlights("viewer-doc"), []);
});

test("selection loss preserves pending selection and highlights for a different document", async () => {
  const harness = createSelectionHarness({
    initialPendingSelection: unrelatedPendingSelection,
    localUploadBackendDocumentIds: {
      "other-viewer-doc": "other-backend-doc",
      "viewer-doc": "backend-doc",
    },
    viewerDocuments: {
      "other-viewer-doc": syncedLocalDocument({
        backendDocumentId: "other-backend-doc",
        name: "Other Paper.pdf",
        viewerId: "other-viewer-doc",
      }),
      "viewer-doc": syncedLocalDocument({
        backendDocumentId: "backend-doc",
        name: "Active Paper.pdf",
        viewerId: "viewer-doc",
      }),
    },
  });
  harness.seedVisibleHighlights("viewer-doc");
  harness.seedVisibleHighlights("other-viewer-doc", [
    { bbox_2d: [201, 202, 203, 204], page_index: 1 },
  ]);

  await harness.controls.syncPendingSelection(
    selectionChange({ hasSelection: false }),
  );

  assert.equal(harness.getPendingSelection(), unrelatedPendingSelection);
  assert.deepEqual(harness.getVisibleHighlights("viewer-doc"), []);
  assert.deepEqual(harness.getVisibleHighlights("other-viewer-doc"), [
    { bbox_2d: [201, 202, 203, 204], page_index: 1 },
  ]);
});
