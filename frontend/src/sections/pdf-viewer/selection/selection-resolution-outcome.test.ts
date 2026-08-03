import test from "node:test";
import assert from "node:assert/strict";

import type { ResolvedSelection } from "@/lib/api/backend";
import {
  createPendingSelection,
  type PendingSelection,
} from "@/lib/chat/scope";
import { resolvedSelectionData } from "./selection-resolution-outcome";

const rawSelection = createPendingSelection({
  identity: {
    type: "viewer",
    viewerDocumentId: "viewer-doc",
  },
  document_title: "Active Paper.pdf",
  pages: [{ page_index: 0, rects: [{ x0: 1, x1: 3, y0: 2, y1: 4 }] }],
  text: "Raw PDF text",
});

function resolvedSelection(
  overrides: Partial<ResolvedSelection> = {},
): ResolvedSelection {
  return {
    document_id: "backend-doc",
    pages: [
      {
        page_index: 1,
        rects: [{ x0: 11, x1: 13, y0: 12, y1: 14 }],
      },
    ],
    sentence_indices: [2],
    source_offsets: { end: 30, start: 10 },
    text: "Resolved markdown",
    ...overrides,
  };
}

test("resolved selection data returns pending selection and final highlight regions", () => {
  const data = resolvedSelectionData(
    rawSelection,
    "backend-doc",
    resolvedSelection(),
  );

  assert.deepEqual(data.highlightRegions, [
    { bbox_2d: [11, 12, 13, 14], page_index: 1 },
  ]);
  assert.deepEqual(data.pendingSelection.identity, {
    type: "backend",
    backendDocumentId: "backend-doc",
    viewerDocumentId: "viewer-doc",
  });
  assert.equal(data.pendingSelection.text, "Resolved markdown");
  assert.deepEqual(data.pendingSelection.pages, [
    {
      page_index: 1,
      rects: [{ x0: 11, x1: 13, y0: 12, y1: 14 }],
    },
  ]);
});

test("resolved selection data rejects a mismatched backend document identity", () => {
  assert.throws(
    () =>
      resolvedSelectionData(
        rawSelection,
        "backend-doc",
        resolvedSelection({ document_id: "different-backend-doc" }),
      ),
    /document identity mismatch: expected backend-doc, received different-backend-doc/,
  );
});

test("resolved selection data ignores non-contract fields on the raw selection", () => {
  const extendedRawSelection = {
    ...rawSelection,
    unexpected_field: true,
  } as unknown as PendingSelection;

  const data = resolvedSelectionData(
    extendedRawSelection,
    "backend-doc",
    resolvedSelection(),
  );

  assert.equal(data.pendingSelection.text, "Resolved markdown");
  assert.equal("unexpected_field" in data.pendingSelection, false);
});
