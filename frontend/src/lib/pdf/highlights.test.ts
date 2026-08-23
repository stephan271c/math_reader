import test from "node:test";
import assert from "node:assert/strict";

import { highlightScrollTargetFromRegions } from "@/lib/pdf/highlights";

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
