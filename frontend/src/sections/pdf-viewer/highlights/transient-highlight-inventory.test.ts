import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";

import { createProjectViewerDocumentSnapshot } from "@/lib/pdf/viewer-state";
import { createViewerIdentityTestResolver } from "@/sections/pdf-viewer/test-utils";
import { TransientHighlightController } from "./transient-highlight-controller";
import { replaceOwner } from "./transient-highlight-controller-test-support";
import { createVisibleAnnotationAdapter } from "./transient-highlight-test-utils";
import {
  CITATION_FOCUS_HIGHLIGHT_OWNER,
  pendingSelectionHighlightOwnerKey,
} from "./transient-highlights";

test("failed owner rollback inventory remains local to that owner", () => {
  const documentId = "document-a";
  const ownerA1 = pendingSelectionHighlightOwnerKey("a1");
  const ownerA2 = pendingSelectionHighlightOwnerKey("a2");
  let failA1Create = false;
  let rejectRollback = false;
  let createAttempt = 0;
  const purgeAttempts: string[] = [];
  const visibleAnnotationAdapter = createVisibleAnnotationAdapter({
    createAnnotation: () => {
      if (!failA1Create) return true;
      createAttempt += 1;
      return createAttempt === 1;
    },
    purgeAnnotation: (_documentId, _pageIndex, annotationId) => {
      purgeAttempts.push(annotationId);
      return !rejectRollback;
    },
  });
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
  assert.equal(
    replaceOwner(
      controller,
      documentId,
      [{ page_index: 4, bbox_2d: [1, 2, 3, 4] }],
      ownerA2,
    ).status,
    "applied",
  );
  assert.equal(
    replaceOwner(
      controller,
      documentId,
      [{ page_index: 5, bbox_2d: [5, 6, 7, 8] }],
      CITATION_FOCUS_HIGHLIGHT_OWNER,
    ).status,
    "applied",
  );
  const ownerA2Refs = controller.getTransientHighlightRefs(documentId, ownerA2);
  const citationRefs = controller.getTransientHighlightRefs(
    documentId,
    CITATION_FOCUS_HIGHLIGHT_OWNER,
  );

  failA1Create = true;
  rejectRollback = true;
  const outcome = replaceOwner(
    controller,
    documentId,
    [
      { page_index: 0, bbox_2d: [9, 10, 11, 12] },
      { page_index: 1, bbox_2d: [13, 14, 15, 16] },
    ],
    ownerA1,
  );
  assert.equal(outcome.status, "failed");
  const ownerA1Debt = controller.getTransientHighlightRefs(documentId, ownerA1);
  assert.equal(ownerA1Debt.length, 1);
  assert.deepEqual(
    controller.getTransientHighlightRefs(documentId, ownerA2),
    ownerA2Refs,
  );
  assert.deepEqual(
    controller.getTransientHighlightRefs(
      documentId,
      CITATION_FOCUS_HIGHLIGHT_OWNER,
    ),
    citationRefs,
  );

  purgeAttempts.length = 0;
  rejectRollback = false;
  assert.equal(
    controller.clearTransientHighlightOwner(
      { type: "viewer", viewerDocumentId: documentId },
      ownerA1,
    ),
    true,
  );
  assert.deepEqual(purgeAttempts, [ownerA1Debt[0]?.id]);
  assert.deepEqual(
    controller.getTransientHighlightRefs(documentId, ownerA2),
    ownerA2Refs,
  );
  assert.deepEqual(
    controller.getTransientHighlightRefs(
      documentId,
      CITATION_FOCUS_HIGHLIGHT_OWNER,
    ),
    citationRefs,
  );
});

test("owner clear contains and logs an adapter exception with local context", (t) => {
  const documentId = "document-a";
  const ownerKey = pendingSelectionHighlightOwnerKey("a1");
  const failure = new Error("annotation removal failed");
  const errorLogs: unknown[][] = [];
  t.mock.method(console, "error", (...args: unknown[]) => {
    errorLogs.push(args);
  });
  const visibleAnnotationAdapter = createVisibleAnnotationAdapter({
    purgeAnnotation: () => {
      throw failure;
    },
  });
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
  assert.equal(
    replaceOwner(
      controller,
      documentId,
      [{ page_index: 0, bbox_2d: [1, 2, 3, 4] }],
      ownerKey,
    ).status,
    "applied",
  );
  const refs = controller.getTransientHighlightRefs(documentId, ownerKey);

  assert.equal(
    controller.clearTransientHighlightOwner(
      { type: "viewer", viewerDocumentId: documentId },
      ownerKey,
    ),
    false,
  );

  assert.deepEqual(
    controller.getTransientHighlightRefs(documentId, ownerKey),
    refs,
  );
  assert.equal(errorLogs.length, 1);
  assert.equal(
    errorLogs[0]?.[0],
    `Failed to clear transient highlight owner ${ownerKey} for ${JSON.stringify({ type: "viewer", viewerDocumentId: documentId })}`,
  );
  assert.deepEqual(errorLogs[0]?.[1], {
    error_message: failure.message,
    error_name: failure.name,
    stack: failure.stack,
  });
});
