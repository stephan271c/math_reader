import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test, type TestContext } from "node:test";
import { createElement } from "react";
import { render } from "@testing-library/react";

import {
  createProjectViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf/viewer-state";
import type { TransientAnnotationAdapterPort } from "@/sections/pdf-viewer/adapter/types";
import { createViewerIdentityTestResolver } from "@/sections/pdf-viewer/test-utils";
import { createVisibleAnnotationAdapter } from "./transient-highlight-test-utils";
import { useTransientHighlights } from "./use-transient-highlights";
import {
  SELECTION_PREVIEW_HIGHLIGHT_OWNER,
  TRANSIENT_HIGHLIGHT_CONTENTS,
} from "./transient-highlights";

interface CreatedAnnotation {
  annotation: { id?: string };
  documentId: string;
  pageIndex: number;
}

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

function renderTransientHighlights({
  createAnnotation,
  documentId,
  purgeAnnotation,
}: {
  createAnnotation: TransientAnnotationAdapterPort["createAnnotation"];
  documentId: string;
  purgeAnnotation: TransientAnnotationAdapterPort["purgeAnnotation"];
}): ReturnType<typeof useTransientHighlights> {
  let controls!: ReturnType<typeof useTransientHighlights>;

  function Harness() {
    const viewerState = viewerStateFixture(documentId);
    controls = useTransientHighlights({
      annotationPort: {
        createAnnotation,
        purgeAnnotation,
      },
      viewerIdentity: createViewerIdentityTestResolver({
        getViewerState: () => viewerState,
      }),
      viewerState,
    });
    return null;
  }

  render(createElement(Harness));
  return controls;
}

test("expanded selection replacement commits exactly the requested transient set", () => {
  const documentId = "backend-doc";
  const createdAnnotations: CreatedAnnotation[] = [];
  let purgeAttempts = 0;
  const controls = renderTransientHighlights({
    createAnnotation: (targetDocumentId, pageIndex, annotation) => {
      createdAnnotations.push({
        annotation: annotation as { id?: string },
        documentId: targetDocumentId,
        pageIndex,
      });
      return true;
    },
    documentId,
    purgeAnnotation: () => {
      purgeAttempts += 1;
      return true;
    },
  });

  const highlighted = controls.replaceTransientHighlightOwner(
    documentId,
    SELECTION_PREVIEW_HIGHLIGHT_OWNER,
    [
      { page_index: 0, bbox_2d: [1, 2, 3, 4] },
      { page_index: 1, bbox_2d: [5, 6, 7, 8] },
    ],
    { contents: TRANSIENT_HIGHLIGHT_CONTENTS.expandedSelection },
  );

  assert.deepEqual(highlighted, { status: "applied" });
  assert.deepEqual(
    createdAnnotations.map((entry) => ({
      documentId: entry.documentId,
      pageIndex: entry.pageIndex,
    })),
    [
      { documentId, pageIndex: 0 },
      { documentId, pageIndex: 1 },
    ],
  );
  assert.deepEqual(
    controls.getTransientHighlightRefs(documentId).map((ref) => ref.id),
    createdAnnotations.map((entry) => entry.annotation.id),
  );
  assert.equal(purgeAttempts, 0);
});

test("expanded selection highlights roll back successful creates after a later create failure", () => {
  const documentId = "backend-doc";
  let createAttempts = 0;
  const visibleAnnotationAdapter = createVisibleAnnotationAdapter({
    createAnnotation: () => {
      createAttempts += 1;
      return createAttempts < 3;
    },
  });
  const controls = renderTransientHighlights({
    createAnnotation: visibleAnnotationAdapter.adapter.createAnnotation,
    documentId,
    purgeAnnotation: visibleAnnotationAdapter.adapter.purgeAnnotation,
  });

  const highlighted = controls.replaceTransientHighlightOwner(
    documentId,
    SELECTION_PREVIEW_HIGHLIGHT_OWNER,
    [
      { page_index: 0, bbox_2d: [1, 2, 3, 4] },
      { page_index: 1, bbox_2d: [5, 6, 7, 8] },
      { page_index: 2, bbox_2d: [9, 10, 11, 12] },
    ],
    { contents: TRANSIENT_HIGHLIGHT_CONTENTS.expandedSelection },
  );

  assert.equal(highlighted.status, "failed");
  assert.deepEqual(controls.getTransientHighlightRefs(documentId), []);
  assert.deepEqual(visibleAnnotationAdapter.visibleRefsFor(documentId), []);
});

test("expanded selection highlights roll back successful creates and report create errors", () => {
  const documentId = "backend-doc";
  const createError = new Error("create failed");
  let createAttempts = 0;
  const visibleAnnotationAdapter = createVisibleAnnotationAdapter({
    createAnnotation: () => {
      createAttempts += 1;
      if (createAttempts === 2) {
        throw createError;
      }
      return true;
    },
  });
  const controls = renderTransientHighlights({
    createAnnotation: visibleAnnotationAdapter.adapter.createAnnotation,
    documentId,
    purgeAnnotation: visibleAnnotationAdapter.adapter.purgeAnnotation,
  });

  const outcome = controls.replaceTransientHighlightOwner(
    documentId,
    SELECTION_PREVIEW_HIGHLIGHT_OWNER,
    [
      { page_index: 0, bbox_2d: [1, 2, 3, 4] },
      { page_index: 1, bbox_2d: [5, 6, 7, 8] },
    ],
    { contents: TRANSIENT_HIGHLIGHT_CONTENTS.expandedSelection },
  );
  assert.deepEqual(outcome, { status: "failed", cause: createError });

  assert.deepEqual(controls.getTransientHighlightRefs(documentId), []);
  assert.deepEqual(visibleAnnotationAdapter.visibleRefsFor(documentId), []);
});

for (const cleanupFailure of [
  {
    name: "purge is refused",
    purgeError: null,
    purgeAnnotation: () => false,
  },
  {
    name: "purge throws",
    purgeError: new Error("purge failed"),
    purgeAnnotation: () => {
      throw new Error("purge failed");
    },
  },
]) {
  test(`replacement rollback reports failure and keeps inventory truthful when cleanup ${cleanupFailure.name}`, (t) => {
    const documentId = "backend-doc";
    const consoleErrors = captureConsoleError(t);
    let createAttempts = 0;
    const visibleAnnotationAdapter = createVisibleAnnotationAdapter({
      createAnnotation: () => {
        createAttempts += 1;
        return createAttempts === 1;
      },
      purgeAnnotation: cleanupFailure.purgeAnnotation,
    });
    const controls = renderTransientHighlights({
      createAnnotation: visibleAnnotationAdapter.adapter.createAnnotation,
      documentId,
      purgeAnnotation: visibleAnnotationAdapter.adapter.purgeAnnotation,
    });

    const outcome = controls.replaceTransientHighlightOwner(
      documentId,
      SELECTION_PREVIEW_HIGHLIGHT_OWNER,
      [
        { page_index: 0, bbox_2d: [1, 2, 3, 4] },
        { page_index: 1, bbox_2d: [5, 6, 7, 8] },
      ],
      { contents: TRANSIENT_HIGHLIGHT_CONTENTS.expandedSelection },
    );
    assert.equal(outcome.status, "failed");

    const visibleRefs = visibleAnnotationAdapter.visibleRefsFor(documentId);
    assert.equal(visibleRefs.length, 1);
    assert.deepEqual(
      controls.getTransientHighlightRefs(documentId),
      visibleRefs,
    );

    if (cleanupFailure.purgeError) {
      assert.equal(consoleErrors.length, 1);
      assert.equal(
        consoleErrors[0][0],
        "Failed to roll back transient highlights",
      );
      const loggedError = consoleErrors[0][1] as {
        error_message?: string;
        error_name?: string;
      };
      assert.equal(
        loggedError.error_message,
        cleanupFailure.purgeError.message,
      );
      assert.equal(loggedError.error_name, cleanupFailure.purgeError.name);
    } else {
      assert.equal(consoleErrors.length, 0);
    }
  });
}
