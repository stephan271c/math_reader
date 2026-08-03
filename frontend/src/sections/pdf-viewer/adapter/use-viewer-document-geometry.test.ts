import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { renderHook } from "@testing-library/react";
import type { ScrollCapability } from "@embedpdf/plugin-scroll";
import type { ViewportCapability } from "@embedpdf/plugin-viewport";

import { useViewerDocumentGeometry } from "./use-viewer-document-geometry";

test("projects EmbedPDF 2.14 visible-page metrics through the geometry port", () => {
  const requestedDocuments: string[] = [];
  const scroll = {
    forDocument: (documentId: string) => {
      requestedDocuments.push(documentId);
      return {
        getMetrics: () => ({ visiblePages: [2, 3, 4, 5] }),
      };
    },
  } as unknown as ScrollCapability;
  const { result } = renderHook(() =>
    useViewerDocumentGeometry({
      scrollRef: { current: scroll },
      viewerRef: { current: null },
      viewportRef: { current: null as ViewportCapability | null },
    }),
  );

  assert.deepEqual(
    result.current.getVisiblePageNumbers("viewer-document"),
    [2, 3, 4, 5],
  );
  assert.deepEqual(requestedDocuments, ["viewer-document"]);
});
