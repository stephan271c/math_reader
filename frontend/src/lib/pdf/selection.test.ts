import test from "node:test";
import assert from "node:assert/strict";

import { createPendingSelection } from "@/lib/chat/scope";
import {
  buildPendingSelectionFromEmbedPdf,
  pendingSelectionFromResolutionFailure,
  pendingSelectionFromResolvedSelection,
} from "@/lib/pdf/selection";

test("maps EmbedPDF selection geometry and selected text into chat payload", () => {
  assert.deepEqual(
    buildPendingSelectionFromEmbedPdf(
      "doc-1",
      [
        {
          pageIndex: 2,
          rect: {
            origin: { x: 4, y: 8 },
            size: { width: 20, height: 10 },
          },
          segmentRects: [
            {
              origin: { x: 4, y: 8 },
              size: { width: 12, height: 10 },
            },
            {
              origin: { x: 18, y: 8 },
              size: { width: 6, height: 10 },
            },
          ],
        },
      ],
      ["First line", "Second line"],
      "Active Paper.pdf",
    ),
    {
      identity: {
        type: "viewer",
        viewerDocumentId: "doc-1",
      },
      document_title: "Active Paper.pdf",
      pages: [
        {
          page_index: 2,
          rects: [
            { x0: 4, y0: 8, x1: 16, y1: 18 },
            { x0: 18, y0: 8, x1: 24, y1: 18 },
          ],
        },
      ],
      text: "First line\nSecond line",
    },
  );
});

test("omits blank EmbedPDF document titles", () => {
  assert.deepEqual(
    buildPendingSelectionFromEmbedPdf(
      "doc-blank-title",
      [
        {
          pageIndex: 0,
          rect: {
            x: 1,
            y: 2,
            width: 3,
            height: 4,
          },
          segmentRects: [],
        },
      ],
      ["Selected text"],
      " \n\t ",
    ),
    {
      identity: {
        type: "viewer",
        viewerDocumentId: "doc-blank-title",
      },
      pages: [{ page_index: 0, rects: [{ x0: 1, y0: 2, x1: 4, y1: 6 }] }],
      text: "Selected text",
    },
  );
});

test("pending selections do not expose ambiguous API document_id", () => {
  const selection = buildPendingSelectionFromEmbedPdf(
    "viewer-doc",
    [
      {
        pageIndex: 0,
        rect: { x: 1, y: 2, width: 3, height: 4 },
        segmentRects: [],
      },
    ],
    ["Selected text"],
  );

  assert.ok(selection);
  assert.equal("document_id" in selection, false);
  assert.deepEqual(selection.identity, {
    type: "viewer",
    viewerDocumentId: "viewer-doc",
  });
});

test("falls back to the selection bounding rect when segment rects are unavailable", () => {
  assert.deepEqual(
    buildPendingSelectionFromEmbedPdf(
      "doc-2",
      [
        {
          pageIndex: 0,
          rect: {
            x: 10,
            y: 20,
            width: 30,
            height: 12,
          },
          segmentRects: [],
        },
      ],
      ["  A selected theorem statement.  "],
    ),
    {
      identity: {
        type: "viewer",
        viewerDocumentId: "doc-2",
      },
      pages: [{ page_index: 0, rects: [{ x0: 10, y0: 20, x1: 40, y1: 32 }] }],
      text: "A selected theorem statement.",
    },
  );
});

test("trims only the whole selected text instead of each text segment", () => {
  assert.deepEqual(
    buildPendingSelectionFromEmbedPdf(
      "doc-segments",
      [
        {
          pageIndex: 0,
          rect: {
            x: 10,
            y: 20,
            width: 30,
            height: 12,
          },
          segmentRects: [],
        },
      ],
      ["  exhibit strong ", " generalization to unseen data.  "],
    )?.text,
    "exhibit strong \n generalization to unseen data.",
  );
});

test("preserves geometry across multiple selected pages", () => {
  assert.deepEqual(
    buildPendingSelectionFromEmbedPdf(
      "doc-4",
      [
        {
          pageIndex: 3,
          rect: {
            origin: { x: 1, y: 2 },
            size: { width: 8, height: 5 },
          },
          segmentRects: [],
        },
        {
          pageIndex: 1,
          rect: {
            origin: { x: 2, y: 4 },
            size: { width: 10, height: 6 },
          },
          segmentRects: [],
        },
      ],
      ["Across", "pages"],
    ),
    {
      identity: {
        type: "viewer",
        viewerDocumentId: "doc-4",
      },
      pages: [
        { page_index: 1, rects: [{ x0: 2, y0: 4, x1: 12, y1: 10 }] },
        { page_index: 3, rects: [{ x0: 1, y0: 2, x1: 9, y1: 7 }] },
      ],
      text: "Across\npages",
    },
  );
});

test("returns null for malformed EmbedPDF selection data", () => {
  const invalidSelectionCases: Array<{
    documentId: string;
    name: string;
    selections: Parameters<typeof buildPendingSelectionFromEmbedPdf>[1];
    textSegments: string[];
  }> = [
    {
      name: "malformed segment rect",
      documentId: "doc-malformed-segment",
      selections: [
        {
          pageIndex: 0,
          rect: { x: 1, y: 2, width: 10, height: 4 },
          segmentRects: [
            { x: 1, y: 2, width: 5, height: 4 },
            { x: 6, y: 2, width: 0, height: 4 },
          ],
        },
      ],
      textSegments: ["Selected text"],
    },
    {
      name: "malformed selected page rect",
      documentId: "doc-malformed-page",
      selections: [
        {
          pageIndex: 0,
          rect: { x: 1, y: 2, width: 3, height: 4 },
          segmentRects: [],
        },
        {
          pageIndex: 1,
          rect: {},
          segmentRects: [],
        },
      ],
      textSegments: ["Selected text"],
    },
    {
      name: "zero-width rect",
      documentId: "doc-zero-width",
      selections: [
        {
          pageIndex: 0,
          rect: { x: 1, y: 2, width: 0, height: 4 },
          segmentRects: [],
        },
      ],
      textSegments: ["Selected text"],
    },
    {
      name: "zero-height rect",
      documentId: "doc-zero-height",
      selections: [
        {
          pageIndex: 0,
          rect: { x: 1, y: 2, width: 3, height: 0 },
          segmentRects: [],
        },
      ],
      textSegments: ["Selected text"],
    },
    {
      name: "non-finite x coordinate",
      documentId: "doc-non-finite-x",
      selections: [
        {
          pageIndex: 0,
          rect: { x: Number.NaN, y: 2, width: 3, height: 4 },
          segmentRects: [],
        },
      ],
      textSegments: ["Selected text"],
    },
    {
      name: "non-finite y coordinate",
      documentId: "doc-non-finite-y",
      selections: [
        {
          pageIndex: 0,
          rect: { x: 1, y: Number.POSITIVE_INFINITY, width: 3, height: 4 },
          segmentRects: [],
        },
      ],
      textSegments: ["Selected text"],
    },
    {
      name: "non-finite width",
      documentId: "doc-non-finite-width",
      selections: [
        {
          pageIndex: 0,
          rect: { x: 1, y: 2, width: Number.NEGATIVE_INFINITY, height: 4 },
          segmentRects: [],
        },
      ],
      textSegments: ["Selected text"],
    },
    {
      name: "non-finite height",
      documentId: "doc-non-finite-height",
      selections: [
        {
          pageIndex: 0,
          rect: { x: 1, y: 2, width: 3, height: Number.NaN },
          segmentRects: [],
        },
      ],
      textSegments: ["Selected text"],
    },
    {
      name: "negative page index",
      documentId: "doc-negative-page-index",
      selections: [
        {
          pageIndex: -1,
          rect: { x: 1, y: 2, width: 3, height: 4 },
          segmentRects: [],
        },
      ],
      textSegments: ["Selected text"],
    },
    {
      name: "non-integer page index",
      documentId: "doc-non-integer-page-index",
      selections: [
        {
          pageIndex: 0.5,
          rect: { x: 1, y: 2, width: 3, height: 4 },
          segmentRects: [],
        },
      ],
      textSegments: ["Selected text"],
    },
    {
      name: "missing rect source",
      documentId: "doc-no-rect-source",
      selections: [{ pageIndex: 0, segmentRects: [] }],
      textSegments: ["Selected text"],
    },
    {
      name: "blank selected text",
      documentId: "doc-blank-text",
      selections: [
        {
          pageIndex: 0,
          rect: { x: 1, y: 2, width: 3, height: 4 },
          segmentRects: [],
        },
      ],
      textSegments: [""],
    },
  ];

  for (const testCase of invalidSelectionCases) {
    assert.equal(
      buildPendingSelectionFromEmbedPdf(
        testCase.documentId,
        testCase.selections,
        testCase.textSegments,
      ),
      null,
      testCase.name,
    );
  }
});

test("builds pending selection from resolved OCR markdown", () => {
  const rawSelection = createPendingSelection({
    identity: {
      type: "viewer" as const,
      viewerDocumentId: "viewer-doc",
    },
    document_title: "Active Paper.pdf",
    pages: [{ page_index: 0, rects: [{ x0: 1, y0: 2, x1: 3, y1: 4 }] }],
    text: "raw pdf text",
  });

  assert.deepEqual(
    pendingSelectionFromResolvedSelection(rawSelection, "doc-1", {
      document_id: "doc-1",
      text: "resolved markdown",
      raw_pdf_text: "raw pdf text",
      sentence_indices: [2],
      source_offsets: { start: 10, end: 30 },
      resolved_pages: [
        { page_index: 1, rects: [{ x0: 4, y0: 5, x1: 6, y1: 7 }] },
      ],
      statements: [
        {
          statement_index: 2,
          name: "Theorem 2",
          references: [1],
          used_by: [3],
          reference_names: ["Lemma 1"],
          used_by_names: ["Corollary 3"],
          matched_parts: ["statement"],
          coverage: 0.75,
        },
      ],
      selection_expansion: {
        original_offsets: { start: 10, end: 30 },
        expanded_offsets: { start: 10, end: 60 },
        threshold: 0.5,
        expanded_statement_indices: [2],
        expanded_statement_names: ["Theorem 2"],
      },
      matched_page_indices: [0],
      line_regions: [],
      matched_blocks_by_page: [],
      text_match_score: 0.95,
      resolution_method: "alignment",
      debug_metrics: {
        resolution_method: "alignment",
        text_match_score: 0.95,
      },
    }),
    {
      identity: {
        type: "backend",
        backendDocumentId: "doc-1",
        viewerDocumentId: "viewer-doc",
      },
      document_title: "Active Paper.pdf",
      pages: [{ page_index: 1, rects: [{ x0: 4, y0: 5, x1: 6, y1: 7 }] }],
      text: "resolved markdown",
      raw_pdf_text: "raw pdf text",
      sentence_indices: [2],
      source_offsets: { start: 10, end: 30 },
      statements: [
        {
          statement_index: 2,
          name: "Theorem 2",
          references: [1],
          used_by: [3],
          reference_names: ["Lemma 1"],
          used_by_names: ["Corollary 3"],
          matched_parts: ["statement"],
          coverage: 0.75,
        },
      ],
      selection_expansion: {
        original_offsets: { start: 10, end: 30 },
        expanded_offsets: { start: 10, end: 60 },
        threshold: 0.5,
        expanded_statement_indices: [2],
        expanded_statement_names: ["Theorem 2"],
      },
      debug_metrics: {
        resolution_method: "alignment",
        text_match_score: 0.95,
      },
    },
  );
});

test("applies explicit empty and null resolved OCR metadata", () => {
  const rawSelection = createPendingSelection({
    identity: {
      type: "viewer" as const,
      viewerDocumentId: "viewer-doc",
    },
    document_title: "Active Paper.pdf",
    pages: [{ page_index: 0, rects: [{ x0: 1, y0: 2, x1: 3, y1: 4 }] }],
    raw_pdf_text: "raw pdf text",
    selection_expansion: {
      original_offsets: { start: 1, end: 3 },
      expanded_offsets: { start: 0, end: 5 },
      threshold: 0.5,
      expanded_statement_indices: [1],
    },
    text: "raw pdf text",
    sentence_indices: [1],
    source_offsets: { start: 0, end: 12 },
    statements: [
      {
        statement_index: 1,
        name: "Lemma 1",
        references: [],
        used_by: [],
        reference_names: [],
        used_by_names: [],
        matched_parts: ["statement"],
        coverage: 1,
      },
    ],
    debug_metrics: {
      resolution_method: "alignment",
      text_match_score: 0.8,
    },
  });

  assert.deepEqual(
    pendingSelectionFromResolvedSelection(rawSelection, "doc-1", {
      document_id: "doc-1",
      text: "resolved markdown",
      raw_pdf_text: "raw pdf text",
      sentence_indices: [],
      source_offsets: { start: null, end: null },
      resolved_pages: null,
      statements: [],
      selection_expansion: null,
      matched_page_indices: [0],
      line_regions: [],
      matched_blocks_by_page: [],
      text_match_score: 0.95,
      resolution_method: "alignment",
      debug_metrics: null,
    }),
    {
      identity: {
        type: "backend",
        backendDocumentId: "doc-1",
        viewerDocumentId: "viewer-doc",
      },
      document_title: "Active Paper.pdf",
      pages: rawSelection.pages,
      text: "resolved markdown",
      raw_pdf_text: "raw pdf text",
      sentence_indices: [],
      source_offsets: { start: null, end: null },
      statements: [],
      selection_expansion: null,
      debug_metrics: null,
    },
  );
});

test("rejects invalid resolved OCR pending selection payloads", () => {
  const rawSelection = createPendingSelection({
    identity: {
      type: "viewer" as const,
      viewerDocumentId: "viewer-doc",
    },
    document_title: "Active Paper.pdf",
    pages: [{ page_index: 0, rects: [{ x0: 1, y0: 2, x1: 3, y1: 4 }] }],
    text: "raw pdf text",
  });
  const validResolved = {
    document_id: "doc-1",
    text: "resolved markdown",
    raw_pdf_text: "raw pdf text",
    sentence_indices: [],
    source_offsets: { start: null, end: null },
    resolved_pages: [
      { page_index: 1, rects: [{ x0: 4, y0: 5, x1: 6, y1: 7 }] },
    ],
    statements: [],
    selection_expansion: null,
    matched_page_indices: [0],
    line_regions: [],
    matched_blocks_by_page: [],
    text_match_score: 0.95,
    resolution_method: "alignment",
    debug_metrics: null,
  };

  assert.throws(
    () =>
      pendingSelectionFromResolvedSelection(rawSelection, "doc-1", {
        ...validResolved,
        text: " \n\t ",
      }),
    /Pending selection text must contain non-whitespace characters/,
  );
  assert.throws(
    () =>
      pendingSelectionFromResolvedSelection(rawSelection, "doc-1", {
        ...validResolved,
        resolved_pages: [
          { page_index: 1, rects: [{ x0: 4, y0: 5, x1: 4, y1: 7 }] },
        ],
      }),
    /Pending selection rect 0 on page 1 must have finite positive dimensions/,
  );
});

test("falls back to raw pending selection when resolution fails", () => {
  const rawSelection = createPendingSelection({
    identity: {
      type: "backend" as const,
      backendDocumentId: "doc-1",
      viewerDocumentId: "viewer-doc",
    },
    pages: [{ page_index: 0, rects: [{ x0: 1, y0: 2, x1: 3, y1: 4 }] }],
    text: "raw pdf text",
  });

  assert.deepEqual(
    pendingSelectionFromResolutionFailure(rawSelection, "doc-1"),
    rawSelection,
  );
});

test("falls back to raw pending selection with a resolved backend document id", () => {
  const rawSelection = createPendingSelection({
    identity: {
      type: "viewer" as const,
      viewerDocumentId: "viewer-doc",
    },
    document_title: "Active Paper.pdf",
    pages: [{ page_index: 0, rects: [{ x0: 1, y0: 2, x1: 3, y1: 4 }] }],
    raw_pdf_text: "raw pdf text",
    selection_expansion: null,
    text: "raw pdf text",
    sentence_indices: [],
    source_offsets: { start: null, end: 12 },
    statements: [],
    debug_metrics: null,
  });

  assert.deepEqual(
    pendingSelectionFromResolutionFailure(rawSelection, "doc-1"),
    {
      identity: {
        type: "backend",
        backendDocumentId: "doc-1",
        viewerDocumentId: "viewer-doc",
      },
      document_title: "Active Paper.pdf",
      pages: rawSelection.pages,
      raw_pdf_text: "raw pdf text",
      selection_expansion: null,
      text: "raw pdf text",
      sentence_indices: [],
      source_offsets: { start: null, end: 12 },
      statements: [],
      debug_metrics: null,
    },
  );
});
