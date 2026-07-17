import assert from "node:assert/strict";
import test from "node:test";

import type { SelectionPage } from "@/lib/chat/scope";
import { buildAddToContextPosition } from "./add-to-context-positioning";

const viewportBounds = { left: 0, top: 0, width: 500, height: 500 };

function page(rects: SelectionPage["rects"]): SelectionPage {
  return { page_index: 0, rects };
}

test("positions above the topmost visible rect union and clamps horizontally", () => {
  const position = buildAddToContextPosition({
    contentOrigin: { left: 0, top: 0 },
    getPageRectContentPosition: (_pageIndex, rect) => rect,
    pages: [
      page([
        { x0: 100, y0: 100, x1: 150, y1: 120 },
        { x0: 160, y0: 105, x1: 200, y1: 125 },
        { x0: 300, y0: 200, x1: 350, y1: 220 },
      ]),
    ],
    viewportBounds,
  });
  assert.deepEqual(position, { left: 84, top: 56 });

  assert.deepEqual(
    buildAddToContextPosition({
      contentOrigin: { left: 0, top: 0 },
      getPageRectContentPosition: (_pageIndex, rect) => rect,
      pages: [page([{ x0: 0, y0: 100, x1: 10, y1: 120 }])],
      viewportBounds,
    }),
    { left: 6, top: 56 },
  );
});

test("scroll/zoom projections recompute and hidden or insufficient-above-space rects return null", () => {
  const pages = [page([{ x0: 10, y0: 20, x1: 30, y1: 40 }])];
  const project = (top: number, scale: number) =>
    buildAddToContextPosition({
      contentOrigin: { left: 0, top: 0 },
      getPageRectContentPosition: (_pageIndex, rect) => ({
        origin: { x: rect.origin.x * scale, y: top },
        size: {
          width: rect.size.width * scale,
          height: rect.size.height * scale,
        },
      }),
      pages,
      viewportBounds,
    });

  assert.deepEqual(project(100, 1), { left: 6, top: 56 });
  assert.deepEqual(project(160, 4), { left: 14, top: 116 });
  assert.equal(project(40, 1), null, "button never flips below selection");
  assert.equal(project(600, 1), null, "offscreen selections are hidden");
});
