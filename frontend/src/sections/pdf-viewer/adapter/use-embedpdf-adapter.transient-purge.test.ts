import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";

import type { AnnotationCapability } from "./embedpdf-capabilities";
import {
  createDocumentManager,
  fileBackedBy,
  renderLiveAdapterHarness,
  runAfterViewerReady,
} from "./use-embedpdf-adapter-test-utils";

test("PDF adapter transient purge reports false without annotation capability", async () => {
  const harness = renderLiveAdapterHarness({
    docManager: createDocumentManager(),
  });
  await runAfterViewerReady(harness, () =>
    harness.adapter.actions.openLocalBuffer({
      file: fileBackedBy(new Uint8Array([1, 2, 3]).buffer),
      fileName: "Local.pdf",
      tempId: "backend-doc",
    }),
  );

  assert.equal(
    harness.adapter.transientAnnotationPort.purgeAnnotation(
      "backend-doc",
      0,
      "highlight-1",
    ),
    false,
  );
});

test("PDF adapter transient purge reports false without purge or delete API", async () => {
  const annotation: AnnotationCapability = {
    forDocument: () => ({
      createAnnotation: () => undefined,
    }),
  };
  const harness = renderLiveAdapterHarness({
    annotation,
    docManager: createDocumentManager(),
  });
  await runAfterViewerReady(harness, () =>
    harness.adapter.actions.openLocalBuffer({
      file: fileBackedBy(new Uint8Array([1, 2, 3]).buffer),
      fileName: "Local.pdf",
      tempId: "backend-doc",
    }),
  );

  assert.equal(
    harness.adapter.transientAnnotationPort.purgeAnnotation(
      "backend-doc",
      0,
      "highlight-1",
    ),
    false,
  );
});

test("PDF adapter transient purge reports success after invoking scoped purge", async () => {
  const purgeCalls: Array<{
    annotationId: string;
    pageIndex: number;
  }> = [];
  const annotation: AnnotationCapability = {
    forDocument: () => ({
      createAnnotation: () => undefined,
      purgeAnnotation: (pageIndex, annotationId) => {
        purgeCalls.push({ annotationId, pageIndex });
      },
    }),
  };
  const harness = renderLiveAdapterHarness({
    annotation,
    docManager: createDocumentManager(),
  });
  await runAfterViewerReady(harness, () =>
    harness.adapter.actions.openLocalBuffer({
      file: fileBackedBy(new Uint8Array([1, 2, 3]).buffer),
      fileName: "Local.pdf",
      tempId: "backend-doc",
    }),
  );

  assert.equal(
    harness.adapter.transientAnnotationPort.purgeAnnotation(
      "backend-doc",
      2,
      "highlight-1",
    ),
    true,
  );
  assert.deepEqual(purgeCalls, [{ annotationId: "highlight-1", pageIndex: 2 }]);
});

test("PDF adapter transient purge can fall back to scoped delete", async () => {
  const deleteCalls: Array<{
    annotationId: string;
    pageIndex: number;
  }> = [];
  const annotation: AnnotationCapability = {
    forDocument: () => ({
      createAnnotation: () => undefined,
      deleteAnnotation: (pageIndex, annotationId) => {
        deleteCalls.push({ annotationId, pageIndex });
      },
    }),
  };
  const harness = renderLiveAdapterHarness({
    annotation,
    docManager: createDocumentManager(),
  });
  await runAfterViewerReady(harness, () =>
    harness.adapter.actions.openLocalBuffer({
      file: fileBackedBy(new Uint8Array([1, 2, 3]).buffer),
      fileName: "Local.pdf",
      tempId: "backend-doc",
    }),
  );

  assert.equal(
    harness.adapter.transientAnnotationPort.purgeAnnotation(
      "backend-doc",
      3,
      "highlight-2",
    ),
    true,
  );
  assert.deepEqual(deleteCalls, [
    { annotationId: "highlight-2", pageIndex: 3 },
  ]);
});
