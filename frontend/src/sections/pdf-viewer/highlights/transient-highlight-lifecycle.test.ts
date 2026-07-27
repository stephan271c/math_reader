import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";

import { createProjectViewerDocumentSnapshot } from "@/lib/pdf/viewer-state";
import { createViewerIdentityTestResolver } from "@/sections/pdf-viewer/test-utils";
import { TransientHighlightController } from "./transient-highlight-controller";
import {
  createController,
  deferred,
  replaceOwner,
  seed,
} from "./transient-highlight-controller-test-support";
import { createVisibleAnnotationAdapter } from "./transient-highlight-test-utils";
import {
  CITATION_FOCUS_HIGHLIGHT_OWNER,
  pendingSelectionHighlightOwnerKey,
} from "./transient-highlights";

test("pending owners remain isolated across replacement, clear, documents, and citation focus", async () => {
  const documentA = "document-a";
  const documentB = "document-b";
  const ownerA1 = pendingSelectionHighlightOwnerKey("a1");
  const ownerA2 = pendingSelectionHighlightOwnerKey("a2");
  const ownerB1 = pendingSelectionHighlightOwnerKey("b1");
  const { controller, visibleAnnotationAdapter } = createController([
    documentA,
    documentB,
  ]);

  assert.deepEqual(
    replaceOwner(
      controller,
      documentA,
      [{ page_index: 0, bbox_2d: [1, 2, 3, 4] }],
      ownerA1,
    ),
    { status: "applied" },
  );
  assert.deepEqual(
    replaceOwner(
      controller,
      documentA,
      [{ page_index: 1, bbox_2d: [5, 6, 7, 8] }],
      ownerA2,
    ),
    { status: "applied" },
  );
  assert.deepEqual(
    replaceOwner(
      controller,
      documentB,
      [{ page_index: 2, bbox_2d: [9, 10, 11, 12] }],
      ownerB1,
    ),
    { status: "applied" },
  );
  const [originalA1] = controller.getTransientHighlightRefs(documentA, ownerA1);
  const [originalA2] = controller.getTransientHighlightRefs(documentA, ownerA2);
  const [originalB1] = controller.getTransientHighlightRefs(documentB, ownerB1);
  assert.ok(originalA1 && originalA2 && originalB1);

  const focusPorts = {
    adapter: {
      activateViewerDocument: () => true,
      isViewerDocumentAvailable: () => true,
      scrollToPage: () => undefined,
    },
    ensureBackendDocumentOpen: async () => undefined,
    reportFailure: () => undefined,
  };
  assert.deepEqual(
    await controller.highlightBackendDocumentRegions({
      backendDocumentId: documentA,
      focusPorts,
      regions: [{ page_index: 3, bbox_2d: [13, 14, 15, 16] }],
    }),
    { status: "applied" },
  );
  const [citationA] = controller.getTransientHighlightRefs(
    documentA,
    CITATION_FOCUS_HIGHLIGHT_OWNER,
  );
  assert.ok(citationA);

  assert.deepEqual(
    replaceOwner(
      controller,
      documentA,
      [{ page_index: 4, bbox_2d: [17, 18, 19, 20] }],
      ownerA1,
    ),
    { status: "applied" },
  );
  assert.deepEqual(controller.getTransientHighlightRefs(documentA, ownerA2), [
    originalA2,
  ]);
  assert.deepEqual(
    controller.getTransientHighlightRefs(
      documentA,
      CITATION_FOCUS_HIGHLIGHT_OWNER,
    ),
    [citationA],
  );

  assert.equal(
    controller.clearTransientHighlightOwner(
      { type: "viewer", viewerDocumentId: documentA },
      ownerA1,
    ),
    true,
  );
  assert.deepEqual(controller.getTransientHighlightRefs(documentA, ownerA2), [
    originalA2,
  ]);
  assert.deepEqual(controller.getTransientHighlightRefs(documentB, ownerB1), [
    originalB1,
  ]);
  assert.deepEqual(
    controller.getTransientHighlightRefs(
      documentA,
      CITATION_FOCUS_HIGHLIGHT_OWNER,
    ),
    [citationA],
  );

  assert.deepEqual(
    await controller.highlightBackendDocumentRegions({
      backendDocumentId: documentB,
      focusPorts,
      regions: [{ page_index: 5, bbox_2d: [21, 22, 23, 24] }],
    }),
    { status: "applied" },
  );
  assert.deepEqual(
    controller.getTransientHighlightRefs(
      documentA,
      CITATION_FOCUS_HIGHLIGHT_OWNER,
    ),
    [],
  );
  assert.deepEqual(controller.getTransientHighlightRefs(documentA, ownerA2), [
    originalA2,
  ]);
  assert.deepEqual(controller.getTransientHighlightRefs(documentB, ownerB1), [
    originalB1,
  ]);

  assert.equal(
    controller.clearDocumentHighlights({
      type: "viewer",
      viewerDocumentId: documentA,
    }),
    true,
  );
  assert.deepEqual(controller.getTransientHighlightRefs(documentA), []);
  assert.equal(visibleAnnotationAdapter.visibleRefsFor(documentB).length, 2);
});

test("viewer identity replacement settles every current owner", () => {
  const documentId = "document-a";
  const ownerA1 = pendingSelectionHighlightOwnerKey("a1");
  const ownerA2 = pendingSelectionHighlightOwnerKey("a2");
  const visibleAnnotationAdapter = createVisibleAnnotationAdapter();
  const viewerState = {
    activeDocumentId: documentId,
    openDocumentIds: [documentId],
    documents: {
      [documentId]: createProjectViewerDocumentSnapshot({
        id: documentId,
        name: "Document.pdf",
        status: "loaded" as const,
        error: null,
      }),
    },
  };
  const controller = new TransientHighlightController({
    annotationPort: visibleAnnotationAdapter.adapter,
    initialOpenDocumentIds: [documentId],
    viewerIdentity: createViewerIdentityTestResolver({
      getViewerState: () => viewerState,
    }),
  });
  for (const [ownerKey, pageIndex] of [
    [ownerA1, 0],
    [ownerA2, 1],
  ] as const) {
    assert.equal(
      replaceOwner(
        controller,
        documentId,
        [{ page_index: pageIndex, bbox_2d: [1, 2, 3, 4] }],
        ownerKey,
      ).status,
      "applied",
    );
  }
  assert.equal(visibleAnnotationAdapter.visibleRefsFor(documentId).length, 2);

  controller.updatePorts({
    annotationPort: visibleAnnotationAdapter.adapter,
    viewerIdentity: createViewerIdentityTestResolver({
      getViewerState: () => viewerState,
    }),
  });

  assert.deepEqual(controller.getTransientHighlightRefs(documentId), []);
  assert.deepEqual(visibleAnnotationAdapter.visibleRefsFor(documentId), []);
});

test("document close and disposal both prevent a pending restore", async () => {
  for (const action of ["close", "dispose"] as const) {
    const documentId = `document-${action}`;
    const { controller, visibleAnnotationAdapter } = createController([
      documentId,
    ]);
    seed(controller, documentId);
    const entered = deferred<void>();
    const release = deferred<void>();
    const suspension = controller.withTransientHighlightsSuspended({
      isCurrent: () => true,
      run: async () => {
        entered.resolve();
        await release.promise;
      },
      viewerDocumentId: documentId,
    });
    await entered.promise;
    if (action === "close") controller.reconcileOpenDocuments([]);
    else controller.dispose();
    release.resolve();
    await suspension;

    assert.deepEqual(controller.getTransientHighlightRefs(documentId), []);
    assert.deepEqual(visibleAnnotationAdapter.visibleRefsFor(documentId), []);
  }
});
