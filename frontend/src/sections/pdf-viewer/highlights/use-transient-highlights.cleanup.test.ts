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
        createAnnotation: () => {},
        purgeAnnotation: (targetDocumentId, pageIndex, annotationId) => {
          purgedAnnotations.push({
            annotationId,
            documentId: targetDocumentId,
            pageIndex,
          });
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
      transientHighlights.setDocumentHighlightRefs(documentId, [
        highlightRefFixture("highlight-1"),
      ]);
    }, [transientHighlights.setDocumentHighlightRefs]);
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

test("transient highlight suspension purges before callback and restores after success", async () => {
  const documentId = "backend-doc";
  const events: string[] = [];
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
          events.push("restore");
          createdAnnotations.push({
            annotation: annotation as (typeof createdAnnotations)[number]["annotation"],
            documentId: targetDocumentId,
            pageIndex,
          });
        },
        purgeAnnotation: (targetDocumentId, pageIndex, annotationId) => {
          events.push("purge");
          purgedAnnotations.push({
            annotationId,
            documentId: targetDocumentId,
            pageIndex,
          });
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
  controls.setDocumentHighlightRefs(documentId, [originalRef]);

  const result = await controls.withTransientHighlightsSuspended({
    assertCanSuspend: () => events.push("assert"),
    run: async () => {
      events.push("run");
      assert.deepEqual(purgedAnnotations, [
        { annotationId: "highlight-1", documentId, pageIndex: 0 },
      ]);
      return "saved";
    },
    shouldRestore: () => true,
    viewerDocumentId: documentId,
  });

  assert.equal(result, "saved");
  assert.deepEqual(events, ["assert", "purge", "run", "restore"]);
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
});

test("transient highlight suspension restores after callback failure when current", async () => {
  const documentId = "backend-doc";
  const events: string[] = [];
  let controls!: ReturnType<typeof useTransientHighlights>;

  function Harness() {
    const viewerState = viewerStateFixture(documentId);
    controls = useTransientHighlights({
      annotationPort: {
        createAnnotation: () => {
          events.push("restore");
        },
        purgeAnnotation: () => {
          events.push("purge");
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
  controls.setDocumentHighlightRefs(documentId, [
    highlightRefFixture("highlight-1"),
  ]);

  await assert.rejects(
    () =>
      controls.withTransientHighlightsSuspended({
        run: async () => {
          events.push("run");
          throw new Error("save failed");
        },
        shouldRestore: () => true,
        viewerDocumentId: documentId,
      }),
    /save failed/,
  );

  assert.deepEqual(events, ["purge", "run", "restore"]);
});

test("transient highlight suspension restores only missing refs after partial purge failure", async () => {
  const documentId = "backend-doc";
  const events: string[] = [];
  const purgeError = new Error("purge failed for B");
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
          events.push("restore");
          createdAnnotations.push({
            annotation: annotation as (typeof createdAnnotations)[number]["annotation"],
            documentId: targetDocumentId,
            pageIndex,
          });
        },
        purgeAnnotation: (_targetDocumentId, _pageIndex, annotationId) => {
          events.push("purge");
          if (annotationId === "highlight-b") {
            throw purgeError;
          }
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
  controls.setDocumentHighlightRefs(documentId, [refA, refB]);

  await assert.rejects(
    () =>
      controls.withTransientHighlightsSuspended({
        assertCanSuspend: () => events.push("assert"),
        run: async () => {
          runCalled = true;
          events.push("run");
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
  assert.deepEqual(events, ["assert", "purge", "purge", "restore"]);
  assert.equal(createdAnnotations.length, 1);
  assert.equal(createdAnnotations[0].documentId, documentId);
  assert.equal(createdAnnotations[0].pageIndex, refA.pageIndex);
  assert.equal(createdAnnotations[0].annotation.contents, refA.contents);
  assert.notEqual(createdAnnotations[0].annotation.id, refA.id);
  assert.notEqual(createdAnnotations[0].annotation.id, refB.id);

  const trackedIds =
    controls.highlightRefs.current[documentId]?.map((ref) => ref.id) ?? [];
  assert.equal(trackedIds.length, 2);
  assert.equal(trackedIds.includes(refA.id), false);
  assert.equal(trackedIds.includes(refB.id), true);
  assert.equal(
    trackedIds.includes(createdAnnotations[0].annotation.id ?? ""),
    true,
  );
});

test("transient highlight suspension preserves purge failure when restore also fails", async (t) => {
  const documentId = "backend-doc";
  const purgeError = new Error("purge failed for B");
  const restoreError = new Error("restore failed");
  const consoleErrors = captureConsoleError(t);
  let controls!: ReturnType<typeof useTransientHighlights>;

  function Harness() {
    const viewerState = viewerStateFixture(documentId);
    controls = useTransientHighlights({
      annotationPort: {
        createAnnotation: () => {
          throw restoreError;
        },
        purgeAnnotation: (_targetDocumentId, _pageIndex, annotationId) => {
          if (annotationId === "highlight-b") {
            throw purgeError;
          }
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
  controls.setDocumentHighlightRefs(documentId, [
    highlightRefFixture("highlight-a"),
    highlightRefFixture("highlight-b"),
  ]);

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
  let controls!: ReturnType<typeof useTransientHighlights>;

  function Harness() {
    const viewerState = viewerStateFixture(documentId);
    controls = useTransientHighlights({
      annotationPort: {
        createAnnotation: () => {
          throw restoreError;
        },
        purgeAnnotation: () => undefined,
      },
      viewerIdentity: createViewerIdentityTestResolver({
        getViewerState: () => viewerState,
      }),
      viewerState,
    });
    return null;
  }

  render(createElement(Harness));
  controls.setDocumentHighlightRefs(documentId, [
    highlightRefFixture("highlight-1"),
  ]);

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
  let controls!: ReturnType<typeof useTransientHighlights>;

  function Harness() {
    const viewerState = viewerStateFixture(documentId);
    controls = useTransientHighlights({
      annotationPort: {
        createAnnotation: () => {
          throw restoreError;
        },
        purgeAnnotation: () => undefined,
      },
      viewerIdentity: createViewerIdentityTestResolver({
        getViewerState: () => viewerState,
      }),
      viewerState,
    });
    return null;
  }

  render(createElement(Harness));
  controls.setDocumentHighlightRefs(documentId, [
    highlightRefFixture("highlight-1"),
  ]);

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
  const events: string[] = [];
  let controls!: ReturnType<typeof useTransientHighlights>;

  function Harness() {
    const viewerState = viewerStateFixture(documentId);
    controls = useTransientHighlights({
      annotationPort: {
        createAnnotation: () => {
          events.push("restore");
        },
        purgeAnnotation: () => {
          events.push("purge");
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
  controls.setDocumentHighlightRefs(documentId, [
    highlightRefFixture("highlight-1"),
  ]);

  await controls.withTransientHighlightsSuspended({
    run: async () => {
      events.push("run");
    },
    shouldRestore: () => false,
    viewerDocumentId: documentId,
  });

  assert.deepEqual(events, ["purge", "run"]);
});

test("transient highlight suspension does not purge or restore without refs", async () => {
  const documentId = "backend-doc";
  const events: string[] = [];
  let controls!: ReturnType<typeof useTransientHighlights>;

  function Harness() {
    const viewerState = viewerStateFixture(documentId);
    controls = useTransientHighlights({
      annotationPort: {
        createAnnotation: () => {
          events.push("restore");
        },
        purgeAnnotation: () => {
          events.push("purge");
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
    assertCanSuspend: () => {
      throw new Error("assertCanSuspend should not run without refs");
    },
    run: async () => {
      events.push("run");
      return "saved";
    },
    shouldRestore: () => {
      throw new Error("shouldRestore should not run without refs");
    },
    viewerDocumentId: documentId,
  });

  assert.equal(result, "saved");
  assert.deepEqual(events, ["run"]);
});
