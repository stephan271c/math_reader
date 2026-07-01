import test from "node:test";
import assert from "node:assert/strict";

import type { ResolvedSelection } from "@/lib/backend-api";
import { createPendingSelection, type PendingSelection } from "@/lib/chat-scope";
import {
  fallbackSelectionData,
  resolvedSelectionData,
} from "./selection-resolution-outcome";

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
    line_regions: [],
    matched_blocks_by_page: [],
    matched_page_indices: [0],
    raw_pdf_text: "Raw PDF text",
    resolution_method: "selection_alignment",
    sentence_indices: [2],
    source_offsets: { end: 30, start: 10 },
    text: "Resolved markdown",
    text_match_score: 0.95,
    ...overrides,
  };
}

test("resolved selection data returns pending selection and normalized highlight regions", () => {
  const data = resolvedSelectionData(
    rawSelection,
    "backend-doc",
    resolvedSelection({
      line_regions: [
        { bbox_2d: [11, 12, 13, 14], page_index: 1 },
        { bbox_2d: null, page_index: 1 },
      ],
      selection_expansion: {
        expanded_offsets: { end: 60, start: 10 },
        expanded_statement_indices: [2],
        original_offsets: { end: 30, start: 10 },
        threshold: 0.5,
      },
    }),
  );

  assert.deepEqual(data.expansionHighlightRegions, [
    { bbox_2d: [11, 12, 13, 14], page_index: 1 },
  ]);
  assert.deepEqual(data.pendingSelection.identity, {
    type: "backend",
    backendDocumentId: "backend-doc",
    viewerDocumentId: "viewer-doc",
  });
  assert.equal(data.pendingSelection.text, "Resolved markdown");
  assert.deepEqual(data.pendingSelection.selection_expansion, {
    expanded_offsets: { end: 60, start: 10 },
    expanded_statement_indices: [2],
    original_offsets: { end: 30, start: 10 },
    threshold: 0.5,
  });
});

test("resolved selection data preserves empty highlight regions when expansion has no drawable regions", () => {
  const data = resolvedSelectionData(
    rawSelection,
    "backend-doc",
    resolvedSelection({
      line_regions: [{ bbox_2d: null, page_index: 1 }],
      selection_expansion: {
        expanded_offsets: { end: 60, start: 10 },
        expanded_statement_indices: [2],
        original_offsets: { end: 30, start: 10 },
        threshold: 0.5,
      },
    }),
  );

  assert.deepEqual(data.expansionHighlightRegions, []);
});

test("resolved selection data without expansion has no expansion highlight regions", () => {
  const data = resolvedSelectionData(
    rawSelection,
    "backend-doc",
    resolvedSelection(),
  );

  assert.equal(data.expansionHighlightRegions, null);
  assert.deepEqual(data.pendingSelection.identity, {
    type: "backend",
    backendDocumentId: "backend-doc",
    viewerDocumentId: "viewer-doc",
  });
  assert.equal(data.pendingSelection.text, "Resolved markdown");
});

test("invalid resolved pending-selection payload can be converted to fallback data", () => {
  let validationError: unknown = null;
  let threwValidationError = false;
  try {
    resolvedSelectionData(
      rawSelection,
      "backend-doc",
      resolvedSelection({
        resolved_pages: [
          { page_index: 1, rects: [{ x0: 4, x1: 4, y0: 5, y1: 7 }] },
        ],
        selection_expansion: {
          expanded_offsets: { end: 60, start: 10 },
          expanded_statement_indices: [2],
          original_offsets: { end: 30, start: 10 },
          threshold: 0.5,
        },
      }),
    );
  } catch (error) {
    threwValidationError = true;
    validationError = error;
  }

  assert.equal(threwValidationError, true);
  assert.ok(validationError instanceof Error);
  const data = fallbackSelectionData(rawSelection, "backend-doc");

  assert.deepEqual(data, {
    identity: {
      type: "backend",
      backendDocumentId: "backend-doc",
      viewerDocumentId: "viewer-doc",
    },
    document_title: "Active Paper.pdf",
    pages: rawSelection.pages,
    text: "Raw PDF text",
  });
});

test("fallback selection data returns raw backend-identified selection", () => {
  const data = fallbackSelectionData(rawSelection, "backend-doc");

  assert.deepEqual(data, {
    identity: {
      type: "backend",
      backendDocumentId: "backend-doc",
      viewerDocumentId: "viewer-doc",
    },
    document_title: "Active Paper.pdf",
    pages: rawSelection.pages,
    text: "Raw PDF text",
  });
});

test("unexpected non-validation errors are not swallowed", () => {
  const malformedRawSelection = {
    ...rawSelection,
    unexpected_field: true,
  } as unknown as PendingSelection;

  assert.throws(
    () =>
      resolvedSelectionData(
        malformedRawSelection,
        "backend-doc",
        resolvedSelection(),
      ),
    /Unexpected pending selection field: unexpected_field/,
  );
});
