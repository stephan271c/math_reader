import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement } from "react";
import { render } from "@testing-library/react";

import {
  createProjectViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf/viewer-state";
import type { ViewerHighlightAnnotationRef } from "@/sections/pdf-viewer/pdf-viewer-facade-types";
import { createViewerIdentityTestResolver } from "@/sections/pdf-viewer/test-utils";
import { useTransientHighlights } from "./use-transient-highlights";
import {
  SELECTION_PREVIEW_HIGHLIGHT_OWNER,
  TRANSIENT_HIGHLIGHT_CONTENTS,
} from "./transient-highlights";

function viewerStateFixture(documentId: string): ViewerState {
  return {
    activeDocumentId: documentId,
    openDocumentIds: [documentId],
    documents: {
      [documentId]: createProjectViewerDocumentSnapshot({
        id: documentId,
        name: "Backend.pdf",
        status: "loaded",
        error: null,
      }),
    },
  };
}

function seedTransientHighlights(
  controls: ReturnType<typeof useTransientHighlights>,
  documentId: string,
): ViewerHighlightAnnotationRef[] {
  const highlighted = controls.replaceTransientHighlightOwner(
    documentId,
    SELECTION_PREVIEW_HIGHLIGHT_OWNER,
    [{ bbox_2d: [1, 2, 3, 4], page_index: 0 }],
    { contents: TRANSIENT_HIGHLIGHT_CONTENTS.expandedSelection },
  );
  assert.deepEqual(highlighted, { status: "applied" });
  const refs = controls.getTransientHighlightRefs(documentId);
  assert.equal(refs.length, 1);
  return refs;
}

test("transient highlight snapshots cannot mutate owner inventory", () => {
  const documentId = "backend-doc";
  const purgedAnnotations: Array<{
    annotationId: string;
    pageIndex: number;
  }> = [];
  let controls!: ReturnType<typeof useTransientHighlights>;

  function Harness() {
    const viewerState = viewerStateFixture(documentId);
    controls = useTransientHighlights({
      annotationPort: {
        createAnnotation: () => true,
        purgeAnnotation: (_targetDocumentId, pageIndex, annotationId) => {
          purgedAnnotations.push({ annotationId, pageIndex });
          return true;
        },
      },
      viewerIdentity: createViewerIdentityTestResolver({
        getViewerState: () => viewerState,
      }),
      viewerState,
    });
    return null;
  }

  render(createElement(Harness));
  const [originalRef] = seedTransientHighlights(controls, documentId);
  const snapshot = controls.getTransientHighlightRefs(documentId);

  snapshot.push({
    ...snapshot[0],
    id: "corrupted-extra-ref",
    pageIndex: 99,
  });
  snapshot[0].id = "corrupted-id";
  snapshot[0].pageIndex = 42;
  snapshot[0].rect.origin.x = 999;
  snapshot[0].segmentRects[0].origin.y = 888;

  const freshSnapshot = controls.getTransientHighlightRefs(documentId);
  assert.equal(freshSnapshot.length, 1);
  assert.equal(freshSnapshot[0].id, originalRef.id);
  assert.equal(freshSnapshot[0].pageIndex, originalRef.pageIndex);
  assert.equal(freshSnapshot[0].rect.origin.x, originalRef.rect.origin.x);
  assert.equal(
    freshSnapshot[0].segmentRects[0].origin.y,
    originalRef.segmentRects[0].origin.y,
  );

  assert.equal(
    controls.clearDocumentHighlights({
      type: "viewer",
      viewerDocumentId: documentId,
    }),
    true,
  );
  assert.deepEqual(purgedAnnotations, [
    { annotationId: originalRef.id, pageIndex: originalRef.pageIndex },
  ]);
});
