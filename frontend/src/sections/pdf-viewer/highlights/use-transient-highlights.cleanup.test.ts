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

function highlightRefFixture(id: string): ViewerHighlightAnnotationRef {
  return {
    id,
    pageIndex: 0,
    rect: {
      origin: { x: 1, y: 2 },
      size: { width: 3, height: 4 },
    },
    segmentRects: [],
    contents: "Selected text",
  };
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

function seedTrackedHighlightRef(
  controls: ReturnType<typeof useTransientHighlights>,
  documentId: string,
  ref: ViewerHighlightAnnotationRef,
): void {
  controls.highlightRefs.current[documentId] = [
    ...(controls.highlightRefs.current[documentId] ?? []),
    ref,
  ];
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
  let highlightRefs: Record<string, ViewerHighlightAnnotationRef[]> = {};
  let seeded = false;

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
    highlightRefs = transientHighlights.highlightRefs.current;

    useEffect(() => {
      if (seeded) return;
      seeded = true;
      seedTrackedHighlightRef(
        transientHighlights,
        documentId,
        highlightRefFixture("highlight-1"),
      );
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
    assert.equal(highlightRefs[documentId]?.length, 1);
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
      { annotationId: "highlight-1", documentId, pageIndex: 0 },
    ]);
  });
  assert.equal(highlightRefs[documentId], undefined);
});

test("expanded selection highlights keep successful creates tracked after a later create failure", () => {
  const documentId = "backend-doc";
  const createdAnnotations: Array<{
    annotation: { id?: string };
    documentId: string;
    pageIndex: number;
  }> = [];
  const purgedAnnotations: Array<{
    annotationId: string;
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
            annotation: annotation as { id?: string },
            documentId: targetDocumentId,
            pageIndex,
          });
          return createdAnnotations.length === 1;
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

  controls.highlightOpenDocumentRegions(documentId, [
    { page_index: 0, bbox_2d: [1, 2, 3, 4] },
    { page_index: 1, bbox_2d: [5, 6, 7, 8] },
  ]);

  assert.equal(createdAnnotations.length, 2);
  const trackedRefs = controls.highlightRefs.current[documentId] ?? [];
  assert.equal(trackedRefs.length, 1);
  assert.equal(trackedRefs[0].id, createdAnnotations[0].annotation.id);

  controls.clearDocumentHighlights({
    type: "viewer",
    viewerDocumentId: documentId,
  });

  assert.deepEqual(purgedAnnotations, [
    {
      annotationId: trackedRefs[0].id,
      documentId,
      pageIndex: trackedRefs[0].pageIndex,
    },
  ]);
  assert.equal(controls.highlightRefs.current[documentId], undefined);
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
        purgeAnnotation: (_targetDocumentId, _pageIndex, annotationId) => {
          purgedAnnotations.push(annotationId);
          return annotationId !== "highlight-b";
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
  seedTrackedHighlightRef(
    controls,
    documentId,
    highlightRefFixture("highlight-a"),
  );
  seedTrackedHighlightRef(
    controls,
    documentId,
    highlightRefFixture("highlight-b"),
  );
  seedTrackedHighlightRef(
    controls,
    documentId,
    highlightRefFixture("highlight-c"),
  );

  const cleared = controls.clearDocumentHighlights({
    type: "viewer",
    viewerDocumentId: documentId,
  });

  assert.equal(cleared, false);
  assert.deepEqual(
    [...purgedAnnotations].sort(),
    ["highlight-a", "highlight-b", "highlight-c"].sort(),
  );
  assert.deepEqual(
    controls.highlightRefs.current[documentId]?.map((ref) => ref.id),
    ["highlight-b"],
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

  assert.equal(controls.highlightRefs.current[documentId], undefined);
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
  const originalRef = highlightRefFixture("highlight-1");
  seedTrackedHighlightRef(controls, documentId, originalRef);
  createdAnnotations.length = 0;

  const result = await controls.withTransientHighlightsSuspended({
    run: async () => {
      assert.deepEqual(purgedAnnotations, [
        { annotationId: "highlight-1", documentId, pageIndex: 0 },
      ]);
      assert.equal(controls.highlightRefs.current[documentId], undefined);
      return "saved";
    },
    shouldRestore: () => true,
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
  assert.notEqual(createdAnnotations[0].annotation.id, originalRef.id);
  const trackedRefs = controls.highlightRefs.current[documentId] ?? [];
  assert.equal(trackedRefs.length, 1);
  assert.equal(trackedRefs[0].id, createdAnnotations[0].annotation.id);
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
  seedTrackedHighlightRef(
    controls,
    documentId,
    highlightRefFixture("highlight-1"),
  );
  createdAnnotations.length = 0;

  await assert.rejects(
    () =>
      controls.withTransientHighlightsSuspended({
        run: async () => {
          callbackObservedEmptyInventory =
            controls.highlightRefs.current[documentId] === undefined;
          throw new Error("save failed");
        },
        shouldRestore: () => true,
        viewerDocumentId: documentId,
      }),
    /save failed/,
  );

  assert.equal(callbackObservedEmptyInventory, true);
  assert.deepEqual(purgedAnnotations, [
    { annotationId: "highlight-1", documentId, pageIndex: 0 },
  ]);
  assert.equal(createdAnnotations.length, 1);
  assert.equal(createdAnnotations[0].documentId, documentId);
  assert.equal(createdAnnotations[0].pageIndex, 0);
  const trackedIds =
    controls.highlightRefs.current[documentId]?.map((ref) => ref.id) ?? [];
  assert.equal(trackedIds.length, 1);
  assert.equal(trackedIds.includes("highlight-1"), false);
  assert.equal(
    trackedIds.includes(createdAnnotations[0].annotation.id ?? ""),
    true,
  );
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
        purgeAnnotation: (_targetDocumentId, _pageIndex, annotationId) => {
          purgedAnnotations.push(annotationId);
          if (annotationId === "highlight-b") {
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
  const refA = {
    ...highlightRefFixture("highlight-a"),
    contents: "Selected text A",
  };
  const refB = {
    ...highlightRefFixture("highlight-b"),
    contents: "Selected text B",
    pageIndex: 1,
  };
  const refC = {
    ...highlightRefFixture("highlight-c"),
    contents: "Selected text C",
    pageIndex: 2,
  };
  seedTrackedHighlightRef(controls, documentId, refA);
  seedTrackedHighlightRef(controls, documentId, refB);
  seedTrackedHighlightRef(controls, documentId, refC);
  purgedAnnotations.length = 0;
  createdAnnotations.length = 0;

  await assert.rejects(
    () =>
      controls.withTransientHighlightsSuspended({
        run: async () => {
          runCalled = true;
        },
        shouldRestore: () => true,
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
  assert.notEqual(createdAnnotations[0].annotation.id, refA.id);
  assert.notEqual(createdAnnotations[0].annotation.id, refB.id);
  assert.equal(createdAnnotations[1].documentId, documentId);
  assert.equal(createdAnnotations[1].pageIndex, refC.pageIndex);
  assert.equal(createdAnnotations[1].annotation.contents, refC.contents);
  assert.notEqual(createdAnnotations[1].annotation.id, refA.id);
  assert.notEqual(createdAnnotations[1].annotation.id, refB.id);
  assert.notEqual(createdAnnotations[1].annotation.id, refC.id);

  const trackedIds =
    controls.highlightRefs.current[documentId]?.map((ref) => ref.id) ?? [];
  assert.equal(trackedIds.length, 3);
  assert.equal(trackedIds.includes(refA.id), false);
  assert.equal(trackedIds.includes(refB.id), true);
  assert.equal(trackedIds.includes(refC.id), false);
  assert.equal(
    trackedIds.includes(createdAnnotations[0].annotation.id ?? ""),
    true,
  );
  assert.equal(
    trackedIds.includes(createdAnnotations[1].annotation.id ?? ""),
    true,
  );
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
        purgeAnnotation: (_targetDocumentId, _pageIndex, annotationId) => {
          purgedAnnotations.push(annotationId);
          return annotationId !== "highlight-b";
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
  const refA = {
    ...highlightRefFixture("highlight-a"),
    contents: "Selected text A",
  };
  const refB = {
    ...highlightRefFixture("highlight-b"),
    contents: "Selected text B",
    pageIndex: 1,
  };
  const refC = {
    ...highlightRefFixture("highlight-c"),
    contents: "Selected text C",
    pageIndex: 2,
  };
  seedTrackedHighlightRef(controls, documentId, refA);
  seedTrackedHighlightRef(controls, documentId, refB);
  seedTrackedHighlightRef(controls, documentId, refC);
  purgedAnnotations.length = 0;
  createdAnnotations.length = 0;

  await assert.rejects(
    () =>
      controls.withTransientHighlightsSuspended({
        run: async () => {
          runCalled = true;
        },
        shouldRestore: () => true,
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
  assert.notEqual(createdAnnotations[0].annotation.id, refA.id);
  assert.notEqual(createdAnnotations[0].annotation.id, refB.id);
  assert.equal(createdAnnotations[1].documentId, documentId);
  assert.equal(createdAnnotations[1].pageIndex, refC.pageIndex);
  assert.equal(createdAnnotations[1].annotation.contents, refC.contents);
  assert.notEqual(createdAnnotations[1].annotation.id, refA.id);
  assert.notEqual(createdAnnotations[1].annotation.id, refB.id);
  assert.notEqual(createdAnnotations[1].annotation.id, refC.id);

  const trackedIds =
    controls.highlightRefs.current[documentId]?.map((ref) => ref.id) ?? [];
  assert.equal(trackedIds.length, 3);
  assert.equal(trackedIds.includes(refA.id), false);
  assert.equal(trackedIds.includes(refB.id), true);
  assert.equal(trackedIds.includes(refC.id), false);
  assert.equal(
    trackedIds.includes(createdAnnotations[0].annotation.id ?? ""),
    true,
  );
  assert.equal(
    trackedIds.includes(createdAnnotations[1].annotation.id ?? ""),
    true,
  );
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
        purgeAnnotation: (_targetDocumentId, _pageIndex, annotationId) => {
          if (annotationId === "highlight-b") {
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
  seedTrackedHighlightRef(
    controls,
    documentId,
    highlightRefFixture("highlight-a"),
  );
  seedTrackedHighlightRef(
    controls,
    documentId,
    highlightRefFixture("highlight-b"),
  );
  failCreate = true;

  await assert.rejects(
    () =>
      controls.withTransientHighlightsSuspended({
        run: async () => {
          throw new Error("run should not be called after purge failure");
        },
        shouldRestore: () => true,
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
  seedTrackedHighlightRef(
    controls,
    documentId,
    highlightRefFixture("highlight-1"),
  );
  failCreate = true;

  await assert.rejects(
    () =>
      controls.withTransientHighlightsSuspended({
        run: async () => {
          throw callbackError;
        },
        shouldRestore: () => true,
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
  seedTrackedHighlightRef(
    controls,
    documentId,
    highlightRefFixture("highlight-1"),
  );
  failCreate = true;

  await assert.rejects(
    () =>
      controls.withTransientHighlightsSuspended({
        run: async () => "saved",
        shouldRestore: () => true,
        viewerDocumentId: documentId,
      }),
    (error) => {
      assert.equal(error, restoreError);
      return true;
    },
  );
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
  seedTrackedHighlightRef(
    controls,
    documentId,
    highlightRefFixture("highlight-1"),
  );
  createdAnnotations.length = 0;

  await controls.withTransientHighlightsSuspended({
    run: async () => {
      callbackObservedEmptyInventory =
        controls.highlightRefs.current[documentId] === undefined;
    },
    shouldRestore: () => false,
    viewerDocumentId: documentId,
  });

  assert.deepEqual(purgedAnnotations, ["highlight-1"]);
  assert.equal(callbackObservedEmptyInventory, true);
  assert.equal(createdAnnotations.length, 0);
  assert.equal(controls.highlightRefs.current[documentId], undefined);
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
    shouldRestore: () => true,
    viewerDocumentId: documentId,
  });

  assert.equal(result, "saved");
  assert.equal(runCalled, true);
});
