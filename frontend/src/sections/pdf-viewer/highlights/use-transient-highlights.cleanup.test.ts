import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test, type TestContext } from "node:test";
import { createElement, useEffect } from "react";
import { render, waitFor } from "@testing-library/react";

import {
  createProjectViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf/viewer-state";
import type { ViewerHighlightAnnotationRef } from "@/sections/pdf-viewer/pdf-viewer-facade-types";
import { createViewerIdentityTestResolver } from "@/sections/pdf-viewer/test-utils";
import { createVisibleAnnotationAdapter } from "./transient-highlight-test-utils";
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
  pageIndices: number[] = [0],
): ViewerHighlightAnnotationRef[] {
  const highlighted = controls.replaceTransientHighlightOwner(
    documentId,
    SELECTION_PREVIEW_HIGHLIGHT_OWNER,
    pageIndices.map((pageIndex) => ({
      bbox_2d: [1 + pageIndex, 2 + pageIndex, 3 + pageIndex, 4 + pageIndex],
      page_index: pageIndex,
    })),
    { contents: TRANSIENT_HIGHLIGHT_CONTENTS.expandedSelection },
  );
  assert.deepEqual(highlighted, { status: "applied" });
  const refs = controls.getTransientHighlightRefs(documentId);
  assert.equal(refs.length, pageIndices.length);
  return refs;
}

function captureConsoleError(t: TestContext): unknown[][] {
  const originalConsoleError = console.error;
  const calls: unknown[][] = [];
  console.error = (...args: unknown[]) => {
    calls.push(args);
  };
  t.after(() => {
    console.error = originalConsoleError;
  });
  return calls;
}

test("closed viewer document clears transient highlight annotations", async () => {
  const documentId = "backend-doc";
  const purgedAnnotations: Array<{
    annotationId: string;
    documentId: string;
    pageIndex: number;
  }> = [];
  let controls!: ReturnType<typeof useTransientHighlights>;
  let seeded = false;
  let seededRefId = "";

  function Harness({ viewerState }: { viewerState: ViewerState }) {
    const transientHighlights = useTransientHighlights({
      annotationPort: {
        createAnnotation: () => true,
        purgeAnnotation: (targetDocumentId, pageIndex, annotationId) => {
          purgedAnnotations.push({
            annotationId,
            documentId: targetDocumentId,
            pageIndex,
          });
          return true;
        },
      },
      viewerIdentity: createViewerIdentityTestResolver({
        getViewerState: () => viewerState,
      }),
      viewerState,
    });
    controls = transientHighlights;

    useEffect(() => {
      if (seeded) return;
      seeded = true;
      const [ref] = seedTransientHighlights(transientHighlights, documentId);
      seededRefId = ref.id;
    }, [transientHighlights]);
    return null;
  }

  const openViewerState: ViewerState = {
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
  const view = render(createElement(Harness, { viewerState: openViewerState }));

  await waitFor(() => {
    assert.equal(controls.getTransientHighlightRefs(documentId).length, 1);
  });

  view.rerender(
    createElement(Harness, {
      viewerState: {
        activeDocumentId: null,
        openDocumentIds: [],
        documents: {},
      },
    }),
  );

  await waitFor(() => {
    assert.deepEqual(purgedAnnotations, [
      { annotationId: seededRefId, documentId, pageIndex: 0 },
    ]);
  });
  assert.deepEqual(controls.getTransientHighlightRefs(documentId), []);
});

test("clearDocumentHighlights attempts all refs and keeps refs whose purge returns false", () => {
  const documentId = "backend-doc";
  const purgedAnnotations: string[] = [];
  const visibleAnnotationAdapter = createVisibleAnnotationAdapter({
    purgeAnnotation: (_targetDocumentId, pageIndex, annotationId) => {
      purgedAnnotations.push(annotationId);
      return pageIndex !== 1;
    },
  });
  let controls!: ReturnType<typeof useTransientHighlights>;

  function Harness() {
    const viewerState = viewerStateFixture(documentId);
    controls = useTransientHighlights({
      annotationPort: visibleAnnotationAdapter.adapter,
      viewerIdentity: createViewerIdentityTestResolver({
        getViewerState: () => viewerState,
      }),
      viewerState,
    });
    return null;
  }

  render(createElement(Harness));
  const [refA, refB, refC] = seedTransientHighlights(
    controls,
    documentId,
    [0, 1, 2],
  );
  purgedAnnotations.length = 0;

  const cleared = controls.clearDocumentHighlights({
    type: "viewer",
    viewerDocumentId: documentId,
  });

  assert.equal(cleared, false);
  assert.deepEqual(
    [...purgedAnnotations].sort(),
    [refA.id, refB.id, refC.id].sort(),
  );
  assert.deepEqual(
    controls.getTransientHighlightRefs(documentId).map((ref) => ref.id),
    [refB.id],
  );
  assert.deepEqual(visibleAnnotationAdapter.visibleRefsFor(documentId), [refB]);
});

test("expanded selection highlights do not track refs when annotation create is unavailable", () => {
  const documentId = "backend-doc";
  let controls!: ReturnType<typeof useTransientHighlights>;

  function Harness() {
    const viewerState = viewerStateFixture(documentId);
    controls = useTransientHighlights({
      annotationPort: {
        createAnnotation: () => false,
        purgeAnnotation: () => {
          throw new Error("untracked highlights should not be purged");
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

  controls.replaceTransientHighlightOwner(
    documentId,
    SELECTION_PREVIEW_HIGHLIGHT_OWNER,
    [{ page_index: 0, bbox_2d: [1, 2, 3, 4] }],
    { contents: TRANSIENT_HIGHLIGHT_CONTENTS.expandedSelection },
  );

  assert.deepEqual(controls.getTransientHighlightRefs(documentId), []);
});
