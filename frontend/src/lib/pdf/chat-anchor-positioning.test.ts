import test from "node:test";
import assert from "node:assert/strict";

import type { DocumentChatAnchorRead } from "@/lib/api/backend";
import {
  buildChatAnchorPositions,
  toChatAnchorViewportRect,
} from "@/lib/pdf/chat-anchor-positioning";

function chatAnchor(
  id: string,
  pages: DocumentChatAnchorRead["pages"],
): DocumentChatAnchorRead {
  return {
    id,
    document_id: "doc-1",
    thread_id: `thread-${id}`,
    message_id: null,
    pages,
    selected_text: "A selected theorem statement",
    selection_index: 0,
    sentence_indices: null,
    source_offsets: null,
    created_at: "2026-05-25T00:00:00Z",
    updated_at: "2026-05-25T00:00:00Z",
  };
}

test("ignores invalid chat anchor rects", () => {
  assert.equal(
    toChatAnchorViewportRect({ x0: 1, y0: 2, x1: Number.NaN, y1: 4 }),
    null,
  );
  assert.equal(toChatAnchorViewportRect({ x0: 1, y0: 2, x1: 1, y1: 4 }), null);
  assert.equal(toChatAnchorViewportRect({ x0: 1, y0: 2, x1: 3, y1: 2 }), null);
});

test("uses unique positioned ids for multi-page anchors", () => {
  const positions = buildChatAnchorPositions({
    anchors: [
      chatAnchor("anchor-1", [
        { page_index: 0, rects: [{ x0: 5, y0: 5, x1: 15, y1: 15 }] },
        { page_index: 1, rects: [{ x0: 8, y0: 8, x1: 18, y1: 18 }] },
      ]),
    ],
    viewportBounds: { left: 0, top: 0, width: 200, height: 200 },
    contentOrigin: { left: 0, top: 0 },
    getPageRectContentPosition: (pageIndex, rect) => ({
      ...rect,
      origin: { x: rect.origin.x, y: rect.origin.y + pageIndex * 40 },
    }),
  });

  assert.deepEqual(
    positions.map((position) => position.id),
    ["anchor-1:0", "anchor-1:1"],
  );
});

test("positions anchors in overlay coordinates and clamps them inside viewport bounds", () => {
  const positions = buildChatAnchorPositions({
    anchors: [
      chatAnchor("anchor-1", [
        { page_index: 0, rects: [{ x0: 1, y0: 1, x1: 5, y1: 5 }] },
      ]),
    ],
    viewportBounds: { left: 10, top: 20, width: 100, height: 80 },
    contentOrigin: { left: 10, top: 20 },
    getPageRectContentPosition: () => ({
      origin: { x: 70, y: 60 },
      size: { width: 20, height: 20 },
    }),
  });

  assert.equal(positions.length, 1);
  assert.equal(positions[0].left, 82);
  assert.equal(positions[0].top, 72);
});

test("positions anchors from the union of page selection rects", () => {
  const positions = buildChatAnchorPositions({
    anchors: [
      chatAnchor("anchor-1", [
        {
          page_index: 0,
          rects: [
            { x0: 10, y0: 10, x1: 20, y1: 20 },
            { x0: 100, y0: 30, x1: 110, y1: 40 },
          ],
        },
      ]),
    ],
    viewportBounds: { left: 0, top: 0, width: 200, height: 200 },
    contentOrigin: { left: 0, top: 0 },
    getPageRectContentPosition: (_pageIndex, rect) => rect,
  });

  assert.equal(positions.length, 1);
  assert.equal(positions[0].left, 116);
});

test("uses the page margin when page bounds are available", () => {
  const positions = buildChatAnchorPositions({
    anchors: [
      chatAnchor("anchor-1", [
        { page_index: 0, rects: [{ x0: 50, y0: 60, x1: 110, y1: 75 }] },
      ]),
    ],
    viewportBounds: { left: 0, top: 0, width: 260, height: 260 },
    contentOrigin: { left: 0, top: 0 },
    getPageRectContentPosition: (_pageIndex, rect) => rect,
    getPageContentBounds: () => ({
      origin: { x: 20, y: 10 },
      size: { width: 200, height: 240 },
    }),
  });

  assert.equal(positions.length, 1);
  assert.equal(positions[0].left, 188);
  assert.equal(positions[0].top, 60);
});

test("filters anchors whose viewport rect is fully offscreen", () => {
  const positions = buildChatAnchorPositions({
    anchors: [
      chatAnchor("anchor-1", [
        { page_index: 0, rects: [{ x0: 1, y0: 1, x1: 5, y1: 5 }] },
      ]),
    ],
    viewportBounds: { left: 0, top: 0, width: 100, height: 100 },
    contentOrigin: { left: 0, top: 0 },
    getPageRectContentPosition: () => ({
      origin: { x: -50, y: 10 },
      size: { width: 10, height: 10 },
    }),
  });

  assert.deepEqual(positions, []);
});

test("moves anchors when the scroller origin moves inside the viewport", () => {
  const anchors = [
    chatAnchor("anchor-1", [
      { page_index: 0, rects: [{ x0: 1, y0: 1, x1: 5, y1: 5 }] },
    ]),
  ];
  const viewportBounds = { left: 0, top: 0, width: 300, height: 200 };
  const getPageRectContentPosition = () => ({
    origin: { x: 70, y: 60 },
    size: { width: 20, height: 20 },
  });

  const before = buildChatAnchorPositions({
    anchors,
    viewportBounds,
    contentOrigin: { left: 10, top: 20 },
    getPageRectContentPosition,
  });
  const after = buildChatAnchorPositions({
    anchors,
    viewportBounds,
    contentOrigin: { left: 42, top: 20 },
    getPageRectContentPosition,
  });

  assert.equal(before.length, 1);
  assert.equal(after.length, 1);
  assert.equal(after[0].left - before[0].left, 32);
  assert.equal(after[0].top, before[0].top);
});
