import test from "node:test";
import assert from "node:assert/strict";

import {
  extractHighlightTargetsFromToolPayload,
  highlightScrollTargetFromRegions,
  normalizeRegions,
  preferRegions,
} from "@/lib/pdf-highlights";

test("preferRegions chooses line regions before bbox regions", () => {
  const regions = preferRegions({
    line_regions: [
      {
        page_index: 2,
        bbox_2d: [1, 2, 3, 4],
      },
    ],
    pdf_regions: [{ page_index: 2, bbox_2d: [9, 9, 10, 10] }],
  });

  assert.deepEqual(regions, [{ page_index: 2, bbox_2d: [1, 2, 3, 4] }]);
});

test("preferRegions falls back when line regions are not drawable", () => {
  const regions = preferRegions({
    line_regions: [
      {
        page_index: 2,
        bbox_2d: null,
        global_line_index: 10,
      },
    ],
    pdf_regions: [{ page_index: 4, bbox_2d: [9, 9, 10, 10] }],
  });

  assert.deepEqual(regions, [{ page_index: 4, bbox_2d: [9, 9, 10, 10] }]);
});

test("normalizeRegions filters raw payloads to drawable regions", () => {
  const regions = normalizeRegions([
    { page_index: 0, bbox_2d: ["1", "2", "3", "4"] },
    { page_index: -1, bbox_2d: [1, 2, 3, 4] },
    { page_index: 1, bbox_2d: [3, 2, 1, 4] },
    { page_index: 2, bbox_2d: [1, 2, 1, 4] },
    { page_index: 3, bbox_2d: [1, 2, Number.NaN, 4] },
    { page_index: 4, bbox_2d: null },
  ]);

  assert.deepEqual(regions, [{ page_index: 0, bbox_2d: [1, 2, 3, 4] }]);
});

test("extractHighlightTargetsFromToolPayload supports direct chunk regions and previews", () => {
  const direct = extractHighlightTargetsFromToolPayload({
    document_id: "doc-1",
    chunk_id: "chunk_001",
    line_regions: [{ page_index: 0, bbox_2d: [10, 20, 30, 40] }],
  });
  assert.deepEqual(direct, [
    {
      documentId: "doc-1",
      chunkId: "chunk_001",
      label: "Highlight chunk_001",
      regions: [{ page_index: 0, bbox_2d: [10, 20, 30, 40] }],
    },
  ]);

  const preview = extractHighlightTargetsFromToolPayload({
    document_id: "doc-1",
    chunks: [
      {
        chunk_id: "chunk_002",
        pdf_regions: [{ page_index: 1, bbox_2d: [4, 5, 6, 7] }],
      },
      {
        chunk_id: "chunk_003",
        line_regions: [{ page_index: 2, bbox_2d: [8, 9, 10, 11] }],
      },
    ],
  });

  assert.deepEqual(preview, [
    {
      documentId: "doc-1",
      chunkId: "chunk_002",
      label: "Highlight chunk_002",
      regions: [{ page_index: 1, bbox_2d: [4, 5, 6, 7] }],
    },
    {
      documentId: "doc-1",
      chunkId: "chunk_003",
      label: "Highlight chunk_003",
      regions: [{ page_index: 2, bbox_2d: [8, 9, 10, 11] }],
    },
  ]);
});

test("highlightScrollTargetFromRegions returns null without valid geometry", () => {
  assert.equal(highlightScrollTargetFromRegions([]), null);
});

test("highlightScrollTargetFromRegions targets the first valid geometry page", () => {
  const target = highlightScrollTargetFromRegions([
    { page_index: 2, bbox_2d: [10, 20, 30, 40] },
    { page_index: 3, bbox_2d: [100, 200, 120, 240] },
  ]);

  assert.deepEqual(target, {
    pageIndex: 2,
    pageCoordinates: { x: 20, y: 20 },
  });
});

test("highlightScrollTargetFromRegions uses the union of rects on the selected page", () => {
  const target = highlightScrollTargetFromRegions([
    { page_index: 4, bbox_2d: [10, 50, 20, 70] },
    { page_index: 4, bbox_2d: [30, 20, 50, 60] },
    { page_index: 5, bbox_2d: [0, 0, 200, 200] },
  ]);

  assert.deepEqual(target, {
    pageIndex: 4,
    pageCoordinates: { x: 30, y: 20 },
  });
});
