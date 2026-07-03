import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test, type TestContext } from "node:test";
import { createElement } from "react";
import { render } from "@testing-library/react";

import {
  createProjectViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import type { TransientAnnotationAdapterPort } from "@/sections/pdf-viewer/adapter/types";
import { createViewerIdentityTestResolver } from "@/sections/pdf-viewer/test-utils";
import { useTransientHighlights } from "./use-transient-highlights";

interface CreatedAnnotation {
  annotation: { id?: string };
  documentId: string;
  pageIndex: number;
}

interface PurgedAnnotation {
  annotationId: string;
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
      throw new Error("successful replacement should not purge");
    },
  });

  const highlighted = controls.highlightOpenDocumentRegions(documentId, [
    { page_index: 0, bbox_2d: [1, 2, 3, 4] },
    { page_index: 1, bbox_2d: [5, 6, 7, 8] },
  ]);

  assert.equal(highlighted, true);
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
});

test("expanded selection highlights roll back successful creates after a later create failure", () => {
  const documentId = "backend-doc";
  const createdAnnotations: CreatedAnnotation[] = [];
  const purgedAnnotations: PurgedAnnotation[] = [];
  const controls = renderTransientHighlights({
    createAnnotation: (targetDocumentId, pageIndex, annotation) => {
      createdAnnotations.push({
        annotation: annotation as { id?: string },
        documentId: targetDocumentId,
        pageIndex,
      });
      return createdAnnotations.length < 3;
    },
    documentId,
    purgeAnnotation: (targetDocumentId, pageIndex, annotationId) => {
      purgedAnnotations.push({
        annotationId,
        documentId: targetDocumentId,
        pageIndex,
      });
      return true;
    },
  });

  const highlighted = controls.highlightOpenDocumentRegions(documentId, [
    { page_index: 0, bbox_2d: [1, 2, 3, 4] },
    { page_index: 1, bbox_2d: [5, 6, 7, 8] },
    { page_index: 2, bbox_2d: [9, 10, 11, 12] },
  ]);

  assert.equal(highlighted, false);
  assert.equal(createdAnnotations.length, 3);
  assert.deepEqual(purgedAnnotations, [
    {
      annotationId: createdAnnotations[0].annotation.id,
      documentId,
      pageIndex: 0,
    },
    {
      annotationId: createdAnnotations[1].annotation.id,
      documentId,
      pageIndex: 1,
    },
  ]);
  assert.deepEqual(controls.getTransientHighlightRefs(documentId), []);
});

test("expanded selection highlights roll back successful creates before rethrowing create errors", () => {
  const documentId = "backend-doc";
  const createError = new Error("create failed");
  const createdAnnotations: CreatedAnnotation[] = [];
  const purgedAnnotations: PurgedAnnotation[] = [];
  const controls = renderTransientHighlights({
    createAnnotation: (targetDocumentId, pageIndex, annotation) => {
      createdAnnotations.push({
        annotation: annotation as { id?: string },
        documentId: targetDocumentId,
        pageIndex,
      });
      if (createdAnnotations.length === 2) {
        throw createError;
      }
      return true;
    },
    documentId,
    purgeAnnotation: (targetDocumentId, pageIndex, annotationId) => {
      purgedAnnotations.push({
        annotationId,
        documentId: targetDocumentId,
        pageIndex,
      });
      return true;
    },
  });

  assert.throws(
    () =>
      controls.highlightOpenDocumentRegions(documentId, [
        { page_index: 0, bbox_2d: [1, 2, 3, 4] },
        { page_index: 1, bbox_2d: [5, 6, 7, 8] },
      ]),
    (error) => {
      assert.equal(error, createError);
      return true;
    },
  );

  assert.equal(createdAnnotations.length, 2);
  assert.deepEqual(purgedAnnotations, [
    {
      annotationId: createdAnnotations[0].annotation.id,
      documentId,
      pageIndex: 0,
    },
  ]);
  assert.deepEqual(controls.getTransientHighlightRefs(documentId), []);
});

test("replacement rollback throws and keeps inventory truthful when cleanup purge is refused", () => {
  const documentId = "backend-doc";
  const createdAnnotations: CreatedAnnotation[] = [];
  const purgedAnnotations: PurgedAnnotation[] = [];
  const controls = renderTransientHighlights({
    createAnnotation: (targetDocumentId, pageIndex, annotation) => {
      createdAnnotations.push({
        annotation: annotation as { id?: string },
        documentId: targetDocumentId,
        pageIndex,
      });
      return createdAnnotations.length === 1;
    },
    documentId,
    purgeAnnotation: (targetDocumentId, pageIndex, annotationId) => {
      purgedAnnotations.push({
        annotationId,
        documentId: targetDocumentId,
        pageIndex,
      });
      return false;
    },
  });

  assert.throws(
    () =>
      controls.highlightOpenDocumentRegions(documentId, [
        { page_index: 0, bbox_2d: [1, 2, 3, 4] },
        { page_index: 1, bbox_2d: [5, 6, 7, 8] },
      ]),
    /PDF annotations are still initializing/,
  );

  assert.equal(createdAnnotations.length, 2);
  assert.deepEqual(purgedAnnotations, [
    {
      annotationId: createdAnnotations[0].annotation.id,
      documentId,
      pageIndex: 0,
    },
  ]);
  assert.deepEqual(
    controls.getTransientHighlightRefs(documentId).map((ref) => ref.id),
    [createdAnnotations[0].annotation.id],
  );
});

test("replacement rollback throws and keeps inventory truthful when cleanup purge throws", (t) => {
  const documentId = "backend-doc";
  const purgeError = new Error("purge failed");
  const consoleErrors = captureConsoleError(t);
  const createdAnnotations: CreatedAnnotation[] = [];
  const purgedAnnotations: PurgedAnnotation[] = [];
  const controls = renderTransientHighlights({
    createAnnotation: (targetDocumentId, pageIndex, annotation) => {
      createdAnnotations.push({
        annotation: annotation as { id?: string },
        documentId: targetDocumentId,
        pageIndex,
      });
      return createdAnnotations.length === 1;
    },
    documentId,
    purgeAnnotation: (targetDocumentId, pageIndex, annotationId) => {
      purgedAnnotations.push({
        annotationId,
        documentId: targetDocumentId,
        pageIndex,
      });
      throw purgeError;
    },
  });

  assert.throws(
    () =>
      controls.highlightOpenDocumentRegions(documentId, [
        { page_index: 0, bbox_2d: [1, 2, 3, 4] },
        { page_index: 1, bbox_2d: [5, 6, 7, 8] },
      ]),
    /PDF annotations are still initializing/,
  );

  assert.equal(createdAnnotations.length, 2);
  assert.deepEqual(purgedAnnotations, [
    {
      annotationId: createdAnnotations[0].annotation.id,
      documentId,
      pageIndex: 0,
    },
  ]);
  assert.deepEqual(
    controls.getTransientHighlightRefs(documentId).map((ref) => ref.id),
    [createdAnnotations[0].annotation.id],
  );
  assert.equal(consoleErrors.length, 1);
  assert.equal(consoleErrors[0][0], "Failed to roll back transient highlights");
  const loggedError = consoleErrors[0][1] as {
    error_message?: string;
    error_name?: string;
  };
  assert.equal(loggedError.error_message, purgeError.message);
  assert.equal(loggedError.error_name, purgeError.name);
});
