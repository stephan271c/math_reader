import test from "node:test";
import assert from "node:assert/strict";

import type { ResolvedSelection } from "@/lib/backend-api";
import { createPendingSelection, type PendingSelection } from "@/lib/chat-scope";
import {
  selectionResolutionFailureOutcome,
  selectionResolutionSuccessOutcome,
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

test("success outcome returns resolved pending selection and normalized highlight regions", () => {
  const outcome = selectionResolutionSuccessOutcome(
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

  assert.deepEqual(outcome.highlightRegions, [
    { bbox_2d: [11, 12, 13, 14], page_index: 1 },
  ]);
  assert.equal(outcome.fallbackError, null);
  assert.deepEqual(outcome.pendingSelection.identity, {
    type: "backend",
    backendDocumentId: "backend-doc",
    viewerDocumentId: "viewer-doc",
  });
  assert.equal(outcome.pendingSelection.text, "Resolved markdown");
  assert.deepEqual(outcome.pendingSelection.selection_expansion, {
    expanded_offsets: { end: 60, start: 10 },
    expanded_statement_indices: [2],
    original_offsets: { end: 30, start: 10 },
    threshold: 0.5,
  });
});

test("success outcome preserves empty highlight regions when expansion has no drawable regions", () => {
  const outcome = selectionResolutionSuccessOutcome(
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

  assert.deepEqual(outcome.highlightRegions, []);
});

test("success outcome without expansion clears transient highlight regions", () => {
  const outcome = selectionResolutionSuccessOutcome(
    rawSelection,
    "backend-doc",
    resolvedSelection(),
  );

  assert.equal(outcome.highlightRegions, null);
  assert.equal(outcome.fallbackError, null);
  assert.deepEqual(outcome.pendingSelection.identity, {
    type: "backend",
    backendDocumentId: "backend-doc",
    viewerDocumentId: "viewer-doc",
  });
  assert.equal(outcome.pendingSelection.text, "Resolved markdown");
});

test("invalid resolved pending-selection payload falls back to raw selection", () => {
  const outcome = selectionResolutionSuccessOutcome(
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

  assert.equal(outcome.highlightRegions, null);
  assert.ok(outcome.fallbackError instanceof Error);
  assert.deepEqual(outcome.pendingSelection, {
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

test("failure outcome returns raw backend-identified selection and preserves error", () => {
  const error = new Error("Backend unavailable");
  const outcome = selectionResolutionFailureOutcome(
    rawSelection,
    "backend-doc",
    error,
  );

  assert.equal(outcome.highlightRegions, null);
  assert.equal(outcome.fallbackError, error);
  assert.deepEqual(outcome.pendingSelection, {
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
      selectionResolutionSuccessOutcome(
        malformedRawSelection,
        "backend-doc",
        resolvedSelection(),
      ),
    /Unexpected pending selection field: unexpected_field/,
  );
});
