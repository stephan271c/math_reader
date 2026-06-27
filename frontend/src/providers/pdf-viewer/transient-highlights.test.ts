import assert from "node:assert/strict";
import test from "node:test";
import { PdfAnnotationSubtype } from "@embedpdf/models";

import type { RegionGeometry } from "@/lib/pdf-highlights";
import {
  buildRestoredTransientHighlight,
  buildTransientHighlightsFromRegions,
  TRANSIENT_HIGHLIGHT_CONTENTS,
} from "./transient-highlights";
import type { ViewerHighlightAnnotationRef } from "./types";

function sequenceIdFactory(...ids: string[]): () => string {
  let index = 0;
  return () => {
    const id = ids[index];
    assert.ok(id);
    index += 1;
    return id;
  };
}

test("transient region highlights group by first-seen page order and build the full annotation payload", () => {
  const regions: RegionGeometry[] = [
    { page_index: 2, bbox_2d: [10, 10, 20, 30] },
    { page_index: 1, bbox_2d: null },
    { page_index: -1, bbox_2d: [0, 0, 1, 1] },
    { page_index: 1.5, bbox_2d: [0, 0, 1, 1] },
    { page_index: 0 },
    { page_index: 0, bbox_2d: [5, 6, 8, 10] },
    { page_index: 2, bbox_2d: [15, 5, 30, 35] },
  ];

  const highlights = buildTransientHighlightsFromRegions(regions, {
    contents: TRANSIENT_HIGHLIGHT_CONTENTS.citation,
    idFactory: sequenceIdFactory("first", "second"),
  });

  assert.deepEqual(
    highlights.map((highlight) => highlight.pageIndex),
    [2, 0],
  );
  assert.deepEqual(highlights[0], {
    pageIndex: 2,
    annotation: {
      id: "math-reader-highlight-first",
      type: PdfAnnotationSubtype.HIGHLIGHT,
      pageIndex: 2,
      rect: { origin: { x: 10, y: 5 }, size: { width: 20, height: 30 } },
      segmentRects: [
        { origin: { x: 10, y: 10 }, size: { width: 10, height: 20 } },
        { origin: { x: 15, y: 5 }, size: { width: 15, height: 30 } },
      ],
      opacity: 0.32,
      strokeColor: "#f59e0b",
      contents: "Math Reader highlight",
      author: "Math Reader",
      custom: {
        source: "math-reader-highlight",
        transient: true,
      },
    },
    ref: {
      id: "math-reader-highlight-first",
      pageIndex: 2,
      rect: { origin: { x: 10, y: 5 }, size: { width: 20, height: 30 } },
      segmentRects: [
        { origin: { x: 10, y: 10 }, size: { width: 10, height: 20 } },
        { origin: { x: 15, y: 5 }, size: { width: 15, height: 30 } },
      ],
      contents: "Math Reader highlight",
    },
  });
  assert.deepEqual(highlights[1]?.annotation.custom, {
    source: "math-reader-highlight",
    transient: true,
  });
});

test("transient region highlights return empty results for invalid or missing geometry", () => {
  const highlights = buildTransientHighlightsFromRegions(
    [
      { page_index: 0 },
      { page_index: 1, bbox_2d: null },
      { page_index: -1, bbox_2d: [1, 2, 3, 4] },
      { page_index: 2.25, bbox_2d: [1, 2, 3, 4] },
    ],
    {
      contents: TRANSIENT_HIGHLIGHT_CONTENTS.citation,
      idFactory: sequenceIdFactory("unused"),
    },
  );

  assert.deepEqual(highlights, []);
});

test("restored transient highlights preserve contents while generating fresh ids", () => {
  const ref: ViewerHighlightAnnotationRef = {
    id: "math-reader-highlight-old",
    pageIndex: 3,
    rect: { origin: { x: 1, y: 2 }, size: { width: 30, height: 40 } },
    segmentRects: [
      { origin: { x: 1, y: 2 }, size: { width: 10, height: 12 } },
      { origin: { x: 20, y: 22 }, size: { width: 11, height: 20 } },
    ],
    contents: TRANSIENT_HIGHLIGHT_CONTENTS.expandedSelection,
  };

  const restored = buildRestoredTransientHighlight(ref, {
    idFactory: sequenceIdFactory("new"),
  });

  assert.notEqual(restored.ref.id, ref.id);
  assert.equal(restored.ref.id, "math-reader-highlight-new");
  assert.equal(restored.ref.contents, "Math Reader expanded selection");
  assert.deepEqual(restored.annotation, {
    id: "math-reader-highlight-new",
    type: PdfAnnotationSubtype.HIGHLIGHT,
    pageIndex: 3,
    rect: ref.rect,
    segmentRects: ref.segmentRects,
    opacity: 0.32,
    strokeColor: "#f59e0b",
    contents: "Math Reader expanded selection",
    author: "Math Reader",
    custom: {
      source: "math-reader-highlight",
      transient: true,
    },
  });
});
