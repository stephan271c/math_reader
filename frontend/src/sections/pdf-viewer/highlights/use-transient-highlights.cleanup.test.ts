import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test, type TestContext } from "node:test";
import { createElement, useEffect } from "react";
import { render, waitFor } from "@testing-library/react";

import {
  createProjectViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import type { ViewerHighlightAnnotationRef } from "@/sections/pdf-viewer/pdf-viewer-facade-types";
import { createViewerIdentityTestResolver } from "@/sections/pdf-viewer/test-utils";
import { useTransientHighlights } from "./use-transient-highlights";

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
  const highlighted = controls.highlightOpenDocumentRegions(
    documentId,
    pageIndices.map((pageIndex) => ({
      bbox_2d: [1 + pageIndex, 2 + pageIndex, 3 + pageIndex, 4 + pageIndex],
      page_index: pageIndex,
    })),
  );
  assert.equal(highlighted, true);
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
  let controls!: ReturnType<typeof useTransientHighlights>;

  function Harness() {
    const viewerState = viewerStateFixture(documentId);
    controls = useTransientHighlights({
      annotationPort: {
        createAnnotation: () => true,
        purgeAnnotation: (_targetDocumentId, pageIndex, annotationId) => {
          purgedAnnotations.push(annotationId);
          return pageIndex !== 1;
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

  controls.highlightOpenDocumentRegions(documentId, [
    { page_index: 0, bbox_2d: [1, 2, 3, 4] },
  ]);

  assert.deepEqual(controls.getTransientHighlightRefs(documentId), []);
});

test("transient highlight suspension purges before callback and restores after success", async () => {
  const documentId = "backend-doc";
  const purgedAnnotations: Array<{
    annotationId: string;
    documentId: string;
    pageIndex: number;
  }> = [];
  const createdAnnotations: Array<{
    annotation: {
      contents?: string;
      custom?: { transient?: boolean };
      id?: string;
      rect?: ViewerHighlightAnnotationRef["rect"];
      segmentRects?: ViewerHighlightAnnotationRef["segmentRects"];
    };
    documentId: string;
    pageIndex: number;
  }> = [];
  let controls!: ReturnType<typeof useTransientHighlights>;

  function Harness() {
    const viewerState = viewerStateFixture(documentId);
    controls = useTransientHighlights({
      annotationPort: {
        createAnnotation: (targetDocumentId, pageIndex, annotation) => {
          createdAnnotations.push({
            annotation:
              annotation as (typeof createdAnnotations)[number]["annotation"],
            documentId: targetDocumentId,
            pageIndex,
          });
          return true;
        },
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
    return null;
  }

  render(createElement(Harness));
  const [originalRef] = seedTransientHighlights(controls, documentId);
  createdAnnotations.length = 0;
  purgedAnnotations.length = 0;

  const result = await controls.withTransientHighlightsSuspended({
    run: async () => {
      assert.deepEqual(purgedAnnotations, [
        { annotationId: originalRef.id, documentId, pageIndex: 0 },
      ]);
      assert.deepEqual(controls.getTransientHighlightRefs(documentId), []);
      return "saved";
    },
    isCurrent: () => true,
    viewerDocumentId: documentId,
  });

  assert.equal(result, "saved");
  assert.equal(createdAnnotations.length, 1);
  assert.equal(createdAnnotations[0].documentId, documentId);
  assert.equal(createdAnnotations[0].pageIndex, originalRef.pageIndex);
  assert.equal(createdAnnotations[0].annotation.contents, originalRef.contents);
  assert.deepEqual(createdAnnotations[0].annotation.rect, originalRef.rect);
  assert.deepEqual(
    createdAnnotations[0].annotation.segmentRects,
    originalRef.segmentRects,
  );
  assert.equal(createdAnnotations[0].annotation.custom?.transient, true);
  assert.equal(createdAnnotations[0].annotation.id, originalRef.id);
  const trackedRefs = controls.getTransientHighlightRefs(documentId);
  assert.equal(trackedRefs.length, 1);
  assert.equal(trackedRefs[0].id, originalRef.id);
});

test("transient highlight suspension restores after callback failure when current", async () => {
  const documentId = "backend-doc";
  const purgedAnnotations: Array<{
    annotationId: string;
    documentId: string;
    pageIndex: number;
  }> = [];
  const createdAnnotations: Array<{
    annotation: {
      id?: string;
    };
    documentId: string;
    pageIndex: number;
  }> = [];
  let callbackObservedEmptyInventory = false;
  let controls!: ReturnType<typeof useTransientHighlights>;

  function Harness() {
    const viewerState = viewerStateFixture(documentId);
    controls = useTransientHighlights({
      annotationPort: {
        createAnnotation: (targetDocumentId, pageIndex, annotation) => {
          createdAnnotations.push({
            annotation:
              annotation as (typeof createdAnnotations)[number]["annotation"],
            documentId: targetDocumentId,
            pageIndex,
          });
          return true;
        },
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
    return null;
  }

  render(createElement(Harness));
  const [originalRef] = seedTransientHighlights(controls, documentId);
  createdAnnotations.length = 0;
  purgedAnnotations.length = 0;

  await assert.rejects(
    () =>
      controls.withTransientHighlightsSuspended({
        run: async () => {
          callbackObservedEmptyInventory =
            controls.getTransientHighlightRefs(documentId).length === 0;
          throw new Error("save failed");
        },
        isCurrent: () => true,
        viewerDocumentId: documentId,
      }),
    /save failed/,
  );

  assert.equal(callbackObservedEmptyInventory, true);
  assert.deepEqual(purgedAnnotations, [
    { annotationId: originalRef.id, documentId, pageIndex: 0 },
  ]);
  assert.equal(createdAnnotations.length, 1);
  assert.equal(createdAnnotations[0].documentId, documentId);
  assert.equal(createdAnnotations[0].pageIndex, 0);
  const trackedIds = controls
    .getTransientHighlightRefs(documentId)
    .map((ref) => ref.id);
  assert.equal(trackedIds.length, 1);
  assert.equal(createdAnnotations[0].annotation.id, originalRef.id);
  assert.equal(trackedIds.includes(originalRef.id), true);
});

test("transient highlight suspension restores only missing refs after partial purge failure", async () => {
  const documentId = "backend-doc";
  const purgeError = new Error("purge failed for B");
  const purgedAnnotations: string[] = [];
  const createdAnnotations: Array<{
    annotation: {
      contents?: string;
      id?: string;
    };
    documentId: string;
    pageIndex: number;
  }> = [];
  let runCalled = false;
  let controls!: ReturnType<typeof useTransientHighlights>;

  function Harness() {
    const viewerState = viewerStateFixture(documentId);
    controls = useTransientHighlights({
      annotationPort: {
        createAnnotation: (targetDocumentId, pageIndex, annotation) => {
          createdAnnotations.push({
            annotation:
              annotation as (typeof createdAnnotations)[number]["annotation"],
            documentId: targetDocumentId,
            pageIndex,
          });
          return true;
        },
        purgeAnnotation: (_targetDocumentId, pageIndex, annotationId) => {
          purgedAnnotations.push(annotationId);
          if (pageIndex === 1) {
            throw purgeError;
          }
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
  const [refA, refB, refC] = seedTransientHighlights(
    controls,
    documentId,
    [0, 1, 2],
  );
  purgedAnnotations.length = 0;
  createdAnnotations.length = 0;

  await assert.rejects(
    () =>
      controls.withTransientHighlightsSuspended({
        run: async () => {
          runCalled = true;
        },
        isCurrent: () => true,
        viewerDocumentId: documentId,
      }),
    (error) => {
      assert.equal(error, purgeError);
      return true;
    },
  );

  assert.equal(runCalled, false);
  assert.deepEqual(
    [...purgedAnnotations].sort(),
    [refA.id, refB.id, refC.id].sort(),
  );
  assert.equal(createdAnnotations.length, 2);
  assert.equal(createdAnnotations[0].documentId, documentId);
  assert.equal(createdAnnotations[0].pageIndex, refA.pageIndex);
  assert.equal(createdAnnotations[0].annotation.contents, refA.contents);
  assert.equal(createdAnnotations[0].annotation.id, refA.id);
  assert.equal(createdAnnotations[1].documentId, documentId);
  assert.equal(createdAnnotations[1].pageIndex, refC.pageIndex);
  assert.equal(createdAnnotations[1].annotation.contents, refC.contents);
  assert.equal(createdAnnotations[1].annotation.id, refC.id);

  const trackedIds = controls
    .getTransientHighlightRefs(documentId)
    .map((ref) => ref.id);
  assert.equal(trackedIds.length, 3);
  assert.equal(trackedIds.includes(refA.id), true);
  assert.equal(trackedIds.includes(refB.id), true);
  assert.equal(trackedIds.includes(refC.id), true);
});

test("transient highlight suspension treats false purge as a primary failure", async () => {
  const documentId = "backend-doc";
  const purgedAnnotations: string[] = [];
  const createdAnnotations: Array<{
    annotation: {
      contents?: string;
      id?: string;
    };
    documentId: string;
    pageIndex: number;
  }> = [];
  let runCalled = false;
  let controls!: ReturnType<typeof useTransientHighlights>;

  function Harness() {
    const viewerState = viewerStateFixture(documentId);
    controls = useTransientHighlights({
      annotationPort: {
        createAnnotation: (targetDocumentId, pageIndex, annotation) => {
          createdAnnotations.push({
            annotation:
              annotation as (typeof createdAnnotations)[number]["annotation"],
            documentId: targetDocumentId,
            pageIndex,
          });
          return true;
        },
        purgeAnnotation: (_targetDocumentId, pageIndex, annotationId) => {
          purgedAnnotations.push(annotationId);
          return pageIndex !== 1;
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
  const [refA, refB, refC] = seedTransientHighlights(
    controls,
    documentId,
    [0, 1, 2],
  );
  purgedAnnotations.length = 0;
  createdAnnotations.length = 0;

  await assert.rejects(
    () =>
      controls.withTransientHighlightsSuspended({
        run: async () => {
          runCalled = true;
        },
        isCurrent: () => true,
        viewerDocumentId: documentId,
      }),
    /PDF annotations are still initializing/,
  );

  assert.equal(runCalled, false);
  assert.deepEqual(
    [...purgedAnnotations].sort(),
    [refA.id, refB.id, refC.id].sort(),
  );
  assert.equal(createdAnnotations.length, 2);
  assert.equal(createdAnnotations[0].documentId, documentId);
  assert.equal(createdAnnotations[0].pageIndex, refA.pageIndex);
  assert.equal(createdAnnotations[0].annotation.contents, refA.contents);
  assert.equal(createdAnnotations[0].annotation.id, refA.id);
  assert.equal(createdAnnotations[1].documentId, documentId);
  assert.equal(createdAnnotations[1].pageIndex, refC.pageIndex);
  assert.equal(createdAnnotations[1].annotation.contents, refC.contents);
  assert.equal(createdAnnotations[1].annotation.id, refC.id);

  const trackedIds = controls
    .getTransientHighlightRefs(documentId)
    .map((ref) => ref.id);
  assert.equal(trackedIds.length, 3);
  assert.equal(trackedIds.includes(refA.id), true);
  assert.equal(trackedIds.includes(refB.id), true);
  assert.equal(trackedIds.includes(refC.id), true);
});

test("transient highlight suspension preserves purge failure when restore also fails", async (t) => {
  const documentId = "backend-doc";
  const purgeError = new Error("purge failed for B");
  const restoreError = new Error("restore failed");
  const consoleErrors = captureConsoleError(t);
  let failCreate = false;
  let controls!: ReturnType<typeof useTransientHighlights>;

  function Harness() {
    const viewerState = viewerStateFixture(documentId);
    controls = useTransientHighlights({
      annotationPort: {
        createAnnotation: () => {
          if (failCreate) {
            throw restoreError;
          }
          return true;
        },
        purgeAnnotation: (_targetDocumentId, pageIndex) => {
          if (pageIndex === 1) {
            throw purgeError;
          }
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
  seedTransientHighlights(controls, documentId, [0, 1]);
  failCreate = true;

  await assert.rejects(
    () =>
      controls.withTransientHighlightsSuspended({
        run: async () => {
          throw new Error("run should not be called after purge failure");
        },
        isCurrent: () => true,
        viewerDocumentId: documentId,
      }),
    (error) => {
      assert.equal(error, purgeError);
      return true;
    },
  );

  assert.equal(consoleErrors.length, 1);
  assert.equal(consoleErrors[0][0], "Failed to restore transient highlights");
});

test("transient highlight suspension keeps later surviving refs tracked when earlier restore create fails", async (t) => {
  const documentId = "backend-doc";
  const purgeError = new Error("purge failed for B");
  const restoreError = new Error("restore failed for A");
  const consoleErrors = captureConsoleError(t);
  const restoreCreateAttempts: Array<{
    annotationId?: string;
    pageIndex: number;
  }> = [];
  let failCreatePageIndex: number | null = null;
  let controls!: ReturnType<typeof useTransientHighlights>;

  function Harness() {
    const viewerState = viewerStateFixture(documentId);
    controls = useTransientHighlights({
      annotationPort: {
        createAnnotation: (_targetDocumentId, pageIndex, annotation) => {
          if (failCreatePageIndex !== null) {
            restoreCreateAttempts.push({
              annotationId: (annotation as { id?: string }).id,
              pageIndex,
            });
          }
          if (failCreatePageIndex === pageIndex) {
            throw restoreError;
          }
          return true;
        },
        purgeAnnotation: (_targetDocumentId, pageIndex) => {
          if (pageIndex === 1) {
            throw purgeError;
          }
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
  const [refA, refB] = seedTransientHighlights(controls, documentId, [0, 1, 2]);
  failCreatePageIndex = 0;

  await assert.rejects(
    () =>
      controls.withTransientHighlightsSuspended({
        run: async () => {
          throw new Error("run should not be called after purge failure");
        },
        isCurrent: () => true,
        viewerDocumentId: documentId,
      }),
    (error) => {
      assert.equal(error, purgeError);
      return true;
    },
  );

  assert.deepEqual(restoreCreateAttempts, [
    {
      annotationId: refA.id,
      pageIndex: refA.pageIndex,
    },
  ]);
  assert.deepEqual(
    controls.getTransientHighlightRefs(documentId).map((ref) => ref.id),
    [refB.id],
  );
  assert.equal(consoleErrors.length, 1);
  assert.equal(consoleErrors[0][0], "Failed to restore transient highlights");
});

test("transient highlight suspension preserves callback failure when restore also fails", async (t) => {
  const documentId = "backend-doc";
  const callbackError = new Error("save failed");
  const restoreError = new Error("restore failed");
  const consoleErrors = captureConsoleError(t);
  let failCreate = false;
  let controls!: ReturnType<typeof useTransientHighlights>;

  function Harness() {
    const viewerState = viewerStateFixture(documentId);
    controls = useTransientHighlights({
      annotationPort: {
        createAnnotation: () => {
          if (failCreate) {
            throw restoreError;
          }
          return true;
        },
        purgeAnnotation: () => true,
      },
      viewerIdentity: createViewerIdentityTestResolver({
        getViewerState: () => viewerState,
      }),
      viewerState,
    });
    return null;
  }

  render(createElement(Harness));
  seedTransientHighlights(controls, documentId);
  failCreate = true;

  await assert.rejects(
    () =>
      controls.withTransientHighlightsSuspended({
        run: async () => {
          throw callbackError;
        },
        isCurrent: () => true,
        viewerDocumentId: documentId,
      }),
    (error) => {
      assert.equal(error, callbackError);
      return true;
    },
  );

  assert.equal(consoleErrors.length, 1);
  assert.equal(consoleErrors[0][0], "Failed to restore transient highlights");
});

test("transient highlight suspension surfaces restore failure after successful callback", async () => {
  const documentId = "backend-doc";
  const restoreError = new Error("restore failed");
  let failCreate = false;
  let controls!: ReturnType<typeof useTransientHighlights>;

  function Harness() {
    const viewerState = viewerStateFixture(documentId);
    controls = useTransientHighlights({
      annotationPort: {
        createAnnotation: () => {
          if (failCreate) {
            throw restoreError;
          }
          return true;
        },
        purgeAnnotation: () => true,
      },
      viewerIdentity: createViewerIdentityTestResolver({
        getViewerState: () => viewerState,
      }),
      viewerState,
    });
    return null;
  }

  render(createElement(Harness));
  seedTransientHighlights(controls, documentId);
  failCreate = true;

  await assert.rejects(
    () =>
      controls.withTransientHighlightsSuspended({
        run: async () => "saved",
        isCurrent: () => true,
        viewerDocumentId: documentId,
      }),
    (error) => {
      assert.equal(error, restoreError);
      return true;
    },
  );
});

test("transient highlight suspension tracks restored refs when a later restore create throws", async () => {
  const documentId = "backend-doc";
  const restoreError = new Error("restore failed");
  const restoredAnnotations: Array<{
    annotationId?: string;
    pageIndex: number;
  }> = [];
  const purgedAnnotations: string[] = [];
  let failRestorePageIndex: number | null = null;
  let controls!: ReturnType<typeof useTransientHighlights>;

  function Harness() {
    const viewerState = viewerStateFixture(documentId);
    controls = useTransientHighlights({
      annotationPort: {
        createAnnotation: (_targetDocumentId, pageIndex, annotation) => {
          if (failRestorePageIndex === pageIndex) {
            throw restoreError;
          }
          if (failRestorePageIndex !== null) {
            restoredAnnotations.push({
              annotationId: (annotation as { id?: string }).id,
              pageIndex,
            });
          }
          return true;
        },
        purgeAnnotation: (_targetDocumentId, _pageIndex, annotationId) => {
          purgedAnnotations.push(annotationId);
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
  const [refA, refB] = seedTransientHighlights(controls, documentId, [0, 1]);
  failRestorePageIndex = 1;
  purgedAnnotations.length = 0;

  await assert.rejects(
    () =>
      controls.withTransientHighlightsSuspended({
        run: async () => "saved",
        isCurrent: () => true,
        viewerDocumentId: documentId,
      }),
    (error) => {
      assert.equal(error, restoreError);
      return true;
    },
  );

  assert.deepEqual([...purgedAnnotations].sort(), [refA.id, refB.id].sort());
  assert.deepEqual(restoredAnnotations, [
    {
      annotationId: refA.id,
      pageIndex: refA.pageIndex,
    },
  ]);
  assert.deepEqual(
    controls.getTransientHighlightRefs(documentId).map((ref) => ref.id),
    [refA.id],
  );

  purgedAnnotations.length = 0;
  assert.equal(
    controls.clearDocumentHighlights({
      type: "viewer",
      viewerDocumentId: documentId,
    }),
    true,
  );
  assert.deepEqual(purgedAnnotations, [refA.id]);
  assert.deepEqual(controls.getTransientHighlightRefs(documentId), []);
});

test("transient highlight suspension skips restore when save is stale", async () => {
  const documentId = "backend-doc";
  const purgedAnnotations: string[] = [];
  const createdAnnotations: unknown[] = [];
  let callbackObservedEmptyInventory = false;
  let controls!: ReturnType<typeof useTransientHighlights>;

  function Harness() {
    const viewerState = viewerStateFixture(documentId);
    controls = useTransientHighlights({
      annotationPort: {
        createAnnotation: (_targetDocumentId, _pageIndex, annotation) => {
          createdAnnotations.push(annotation);
          return true;
        },
        purgeAnnotation: (_targetDocumentId, _pageIndex, annotationId) => {
          purgedAnnotations.push(annotationId);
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
  createdAnnotations.length = 0;

  await controls.withTransientHighlightsSuspended({
    run: async () => {
      callbackObservedEmptyInventory =
        controls.getTransientHighlightRefs(documentId).length === 0;
    },
    isCurrent: () => false,
    viewerDocumentId: documentId,
  });

  assert.deepEqual(purgedAnnotations, [originalRef.id]);
  assert.equal(callbackObservedEmptyInventory, true);
  assert.equal(createdAnnotations.length, 0);
  assert.deepEqual(controls.getTransientHighlightRefs(documentId), []);
});

test("transient highlight suspension does not purge or restore without refs", async () => {
  const documentId = "backend-doc";
  let runCalled = false;
  let controls!: ReturnType<typeof useTransientHighlights>;

  function Harness() {
    const viewerState = viewerStateFixture(documentId);
    controls = useTransientHighlights({
      annotationPort: {
        createAnnotation: () => {
          throw new Error("restore should not run without refs");
        },
        purgeAnnotation: () => {
          throw new Error("purge should not run without refs");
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

  const result = await controls.withTransientHighlightsSuspended({
    run: async () => {
      runCalled = true;
      return "saved";
    },
    isCurrent: () => true,
    viewerDocumentId: documentId,
  });

  assert.equal(result, "saved");
  assert.equal(runCalled, true);
});
