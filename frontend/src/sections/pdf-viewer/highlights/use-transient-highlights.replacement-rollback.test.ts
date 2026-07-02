import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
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
    controls.highlightRefs.current[documentId]?.map((ref) => ref.id),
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
  assert.equal(controls.highlightRefs.current[documentId], undefined);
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
  assert.equal(controls.highlightRefs.current[documentId], undefined);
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
    controls.highlightRefs.current[documentId]?.map((ref) => ref.id),
    [createdAnnotations[0].annotation.id],
  );
});
