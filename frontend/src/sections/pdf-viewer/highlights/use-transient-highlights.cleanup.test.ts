import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test, type TestContext } from "node:test";
import { createElement, useEffect } from "react";
import { render, waitFor } from "@testing-library/react";

import {
  createProjectViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import type { TransientAnnotationAdapterPort } from "@/sections/pdf-viewer/adapter/types";
import type { ViewerHighlightAnnotationRef } from "@/sections/pdf-viewer/pdf-viewer-facade-types";
import { createViewerIdentityTestResolver } from "@/sections/pdf-viewer/test-utils";
import { useTransientHighlights } from "./use-transient-highlights";

type AnnotationMutation = TransientAnnotationAdapterPort["createAnnotation"];
type AnnotationPurge = TransientAnnotationAdapterPort["purgeAnnotation"];

function cloneHighlightRef(
  ref: ViewerHighlightAnnotationRef,
): ViewerHighlightAnnotationRef {
  return {
    ...ref,
    rect: {
      origin: { ...ref.rect.origin },
      size: { ...ref.rect.size },
    },
    segmentRects: ref.segmentRects.map((rect) => ({
      origin: { ...rect.origin },
      size: { ...rect.size },
    })),
  };
}

function highlightRefFromAnnotation(
  pageIndex: number,
  annotation: unknown,
): ViewerHighlightAnnotationRef {
  const highlight = annotation as ViewerHighlightAnnotationRef;
  return cloneHighlightRef({
    contents: highlight.contents,
    id: highlight.id,
    pageIndex,
    rect: highlight.rect,
    segmentRects: highlight.segmentRects,
  });
}

function createVisibleAnnotationAdapter({
  createAnnotation = () => true,
  purgeAnnotation = () => true,
}: {
  createAnnotation?: AnnotationMutation;
  purgeAnnotation?: AnnotationPurge;
} = {}) {
  const visibleAnnotations = new Map<string, ViewerHighlightAnnotationRef>();
  const keyFor = (
    viewerDocumentId: string,
    pageIndex: number,
    annotationId: string,
  ) => `${viewerDocumentId}:${pageIndex}:${annotationId}`;

  const adapter: TransientAnnotationAdapterPort = {
    createAnnotation: (viewerDocumentId, pageIndex, annotation) => {
      const accepted = createAnnotation(viewerDocumentId, pageIndex, annotation);
      if (!accepted) return false;

      const ref = highlightRefFromAnnotation(pageIndex, annotation);
      visibleAnnotations.set(
        keyFor(viewerDocumentId, pageIndex, ref.id),
        cloneHighlightRef(ref),
      );
      return true;
    },
    purgeAnnotation: (viewerDocumentId, pageIndex, annotationId) => {
      const accepted = purgeAnnotation(
        viewerDocumentId,
        pageIndex,
        annotationId,
      );
      if (!accepted) return false;

      visibleAnnotations.delete(
        keyFor(viewerDocumentId, pageIndex, annotationId),
      );
      return true;
    },
  };

  return {
    adapter,
    visibleRefsFor(viewerDocumentId: string): ViewerHighlightAnnotationRef[] {
      return [...visibleAnnotations.entries()]
        .filter(([key]) => key.startsWith(`${viewerDocumentId}:`))
        .map(([, ref]) => cloneHighlightRef(ref));
    },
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

  controls.highlightOpenDocumentRegions(documentId, [
    { page_index: 0, bbox_2d: [1, 2, 3, 4] },
  ]);

  assert.deepEqual(controls.getTransientHighlightRefs(documentId), []);
});

test("transient highlight suspension purges before callback and restores after success", async () => {
  const documentId = "backend-doc";
  let callbackObservedEmptyInventory = false;
  let callbackObservedEmptyVisibleAnnotations = false;
  const visibleAnnotationAdapter = createVisibleAnnotationAdapter();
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
  const [originalRef] = seedTransientHighlights(controls, documentId);
  assert.deepEqual(visibleAnnotationAdapter.visibleRefsFor(documentId), [
    originalRef,
  ]);

  const result = await controls.withTransientHighlightsSuspended({
    run: async () => {
      callbackObservedEmptyInventory =
        controls.getTransientHighlightRefs(documentId).length === 0;
      callbackObservedEmptyVisibleAnnotations =
        visibleAnnotationAdapter.visibleRefsFor(documentId).length === 0;
      return "saved";
    },
    isCurrent: () => true,
    viewerDocumentId: documentId,
  });

  assert.equal(result, "saved");
  assert.equal(callbackObservedEmptyInventory, true);
  assert.equal(callbackObservedEmptyVisibleAnnotations, true);
  const trackedRefs = controls.getTransientHighlightRefs(documentId);
  assert.deepEqual(trackedRefs, [originalRef]);
  assert.deepEqual(visibleAnnotationAdapter.visibleRefsFor(documentId), [
    originalRef,
  ]);
});

test("transient highlight suspension restores after callback failure when current", async () => {
  const documentId = "backend-doc";
  let callbackObservedEmptyInventory = false;
  let callbackObservedEmptyVisibleAnnotations = false;
  const visibleAnnotationAdapter = createVisibleAnnotationAdapter();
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
  const [originalRef] = seedTransientHighlights(controls, documentId);
  assert.deepEqual(visibleAnnotationAdapter.visibleRefsFor(documentId), [
    originalRef,
  ]);

  await assert.rejects(
    () =>
      controls.withTransientHighlightsSuspended({
        run: async () => {
          callbackObservedEmptyInventory =
            controls.getTransientHighlightRefs(documentId).length === 0;
          callbackObservedEmptyVisibleAnnotations =
            visibleAnnotationAdapter.visibleRefsFor(documentId).length === 0;
          throw new Error("save failed");
        },
        isCurrent: () => true,
        viewerDocumentId: documentId,
      }),
    /save failed/,
  );

  assert.equal(callbackObservedEmptyInventory, true);
  assert.equal(callbackObservedEmptyVisibleAnnotations, true);
  assert.deepEqual(controls.getTransientHighlightRefs(documentId), [
    originalRef,
  ]);
  assert.deepEqual(visibleAnnotationAdapter.visibleRefsFor(documentId), [
    originalRef,
  ]);
});

test("transient highlight suspension restores only missing refs after partial purge failure", async () => {
  const documentId = "backend-doc";
  const purgeError = new Error("purge failed for B");
  let runCalled = false;
  let controls!: ReturnType<typeof useTransientHighlights>;

  function Harness() {
    const viewerState = viewerStateFixture(documentId);
    controls = useTransientHighlights({
      annotationPort: {
        createAnnotation: () => true,
        purgeAnnotation: (_targetDocumentId, pageIndex, annotationId) => {
          void annotationId;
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
  let runCalled = false;
  let controls!: ReturnType<typeof useTransientHighlights>;

  function Harness() {
    const viewerState = viewerStateFixture(documentId);
    controls = useTransientHighlights({
      annotationPort: {
        createAnnotation: () => true,
        purgeAnnotation: (_targetDocumentId, pageIndex, annotationId) => {
          void annotationId;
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
  let failCreatePageIndex: number | null = null;
  let controls!: ReturnType<typeof useTransientHighlights>;

  function Harness() {
    const viewerState = viewerStateFixture(documentId);
    controls = useTransientHighlights({
      annotationPort: {
        createAnnotation: (_targetDocumentId, pageIndex) => {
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
  const [, refB] = seedTransientHighlights(controls, documentId, [0, 1, 2]);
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
  let failRestorePageIndex: number | null = null;
  let controls!: ReturnType<typeof useTransientHighlights>;

  function Harness() {
    const viewerState = viewerStateFixture(documentId);
    controls = useTransientHighlights({
      annotationPort: {
        createAnnotation: (_targetDocumentId, pageIndex) => {
          if (failRestorePageIndex === pageIndex) {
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
  const [refA] = seedTransientHighlights(controls, documentId, [0, 1]);
  failRestorePageIndex = 1;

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

  assert.deepEqual(
    controls.getTransientHighlightRefs(documentId).map((ref) => ref.id),
    [refA.id],
  );

  assert.equal(
    controls.clearDocumentHighlights({
      type: "viewer",
      viewerDocumentId: documentId,
    }),
    true,
  );
  assert.deepEqual(controls.getTransientHighlightRefs(documentId), []);
});

test("transient highlight suspension skips restore when save is stale", async () => {
  const documentId = "backend-doc";
  let callbackObservedEmptyInventory = false;
  let callbackObservedEmptyVisibleAnnotations = false;
  let restoreCreateAttempts = 0;
  const visibleAnnotationAdapter = createVisibleAnnotationAdapter({
    createAnnotation: () => {
      restoreCreateAttempts += 1;
      return true;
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
  seedTransientHighlights(controls, documentId);
  restoreCreateAttempts = 0;

  await controls.withTransientHighlightsSuspended({
    run: async () => {
      callbackObservedEmptyInventory =
        controls.getTransientHighlightRefs(documentId).length === 0;
      callbackObservedEmptyVisibleAnnotations =
        visibleAnnotationAdapter.visibleRefsFor(documentId).length === 0;
    },
    isCurrent: () => false,
    viewerDocumentId: documentId,
  });

  assert.equal(callbackObservedEmptyInventory, true);
  assert.equal(callbackObservedEmptyVisibleAnnotations, true);
  assert.equal(restoreCreateAttempts, 0);
  assert.deepEqual(controls.getTransientHighlightRefs(documentId), []);
  assert.deepEqual(visibleAnnotationAdapter.visibleRefsFor(documentId), []);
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
