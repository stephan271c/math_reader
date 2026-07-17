import assert from "node:assert/strict";
import test from "node:test";
import { PdfAnnotationSubtype } from "@embedpdf/models";
import type { PdfAnnotationFlagName } from "@embedpdf/models";

import type { DrawableHighlightRegion } from "@/lib/pdf/highlights";
import {
  buildTransientHighlightsFromRegions,
  CITATION_FOCUS_HIGHLIGHT_OWNER,
  SELECTION_PREVIEW_HIGHLIGHT_OWNER,
  TRANSIENT_HIGHLIGHT_CONTENTS,
  pendingSelectionHighlightOwnerKey,
} from "@/sections/pdf-viewer/highlights/transient-highlights";

const inertFlag: PdfAnnotationFlagName = "locked";

test("transient highlight owner keys are explicitly namespaced", () => {
  const firstPendingOwner = pendingSelectionHighlightOwnerKey("entry-1");
  const samePendingOwner = pendingSelectionHighlightOwnerKey("entry-1");
  const secondPendingOwner = pendingSelectionHighlightOwnerKey("entry-2");

  assert.equal(firstPendingOwner, samePendingOwner);
  assert.notEqual(firstPendingOwner, secondPendingOwner);
  assert.notEqual(firstPendingOwner, CITATION_FOCUS_HIGHLIGHT_OWNER);
  assert.notEqual(firstPendingOwner, SELECTION_PREVIEW_HIGHLIGHT_OWNER);
  assert.throws(() => pendingSelectionHighlightOwnerKey(""));
});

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
  const regions: DrawableHighlightRegion[] = [
    { page_index: 2, bbox_2d: [10, 10, 20, 30] },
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
  const firstHighlight = highlights[0];
  assert.ok(firstHighlight);
  const { flags: _flags, ...firstAnnotation } = firstHighlight.annotation;
  assert.deepEqual(
    { pageIndex: firstHighlight.pageIndex, annotation: firstAnnotation },
    {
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
    },
  );
  for (const highlight of highlights) {
    assert.equal(highlight.annotation.flags.includes(inertFlag), true);
    assert.deepEqual(highlight.annotation.custom, {
      source: "math-reader-highlight",
      transient: true,
    });
  }
});

test("citation and expanded-selection highlights share the inert transient policy", () => {
  const variants = [
    {
      contents: TRANSIENT_HIGHLIGHT_CONTENTS.citation,
      id: "citation",
    },
    {
      contents: TRANSIENT_HIGHLIGHT_CONTENTS.expandedSelection,
      id: "expanded-selection",
    },
  ];

  const highlights = variants.map(({ contents, id }) => {
    const [highlight] = buildTransientHighlightsFromRegions(
      [{ page_index: 0, bbox_2d: [1, 2, 3, 4] }],
      { contents, idFactory: sequenceIdFactory(id) },
    );
    assert.ok(highlight);
    return highlight;
  });

  assert.deepEqual(
    highlights.map((highlight) => highlight.annotation.contents),
    [
      TRANSIENT_HIGHLIGHT_CONTENTS.citation,
      TRANSIENT_HIGHLIGHT_CONTENTS.expandedSelection,
    ],
  );
  for (const highlight of highlights) {
    assert.equal(highlight.annotation.flags.includes(inertFlag), true);
    assert.deepEqual(highlight.annotation.custom, {
      source: "math-reader-highlight",
      transient: true,
    });
  }
});

test("transient region highlights return empty results for no drawable regions", () => {
  const highlights = buildTransientHighlightsFromRegions([], {
    contents: TRANSIENT_HIGHLIGHT_CONTENTS.citation,
    idFactory: sequenceIdFactory("unused"),
  });

  assert.deepEqual(highlights, []);
});
