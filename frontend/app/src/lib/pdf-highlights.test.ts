import test from "node:test";
import assert from "node:assert/strict";

import {
  extractHighlightTargetsFromToolPayload,
  preferRegions,
} from "@/lib/pdf-highlights";

test("preferRegions chooses line regions before bbox regions", () => {
  const regions = preferRegions({
    line_regions: [
      {
        page_index: 2,
        page_number: 3,
        bbox_2d: [1, 2, 3, 4],
        source: "alignment",
      },
    ],
    pdf_regions: [{ page_index: 2, bbox_2d: [9, 9, 9, 9] }],
  });

  assert.deepEqual(regions, [{ page_index: 2, bbox_2d: [1, 2, 3, 4] }]);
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
