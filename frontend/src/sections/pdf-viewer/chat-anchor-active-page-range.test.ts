import assert from "node:assert/strict";
import test from "node:test";

import {
  CHAT_ANCHOR_ACTIVE_PAGE_RADIUS,
  CHAT_ANCHOR_ACTIVE_PAGE_RANGE_MAX,
  chatAnchorActivePageRange,
} from "./chat-anchor-active-page-range";

test("uses one nine-page window for viewer page five", () => {
  assert.equal(CHAT_ANCHOR_ACTIVE_PAGE_RADIUS, 4);
  assert.equal(CHAT_ANCHOR_ACTIVE_PAGE_RANGE_MAX, 9);
  assert.deepEqual(chatAnchorActivePageRange(5), {
    pageStart: 0,
    pageEnd: 8,
  });
});

test("keeps four page indexes on either side of a later active page", () => {
  assert.deepEqual(chatAnchorActivePageRange(12), {
    pageStart: 7,
    pageEnd: 15,
  });
});

test("shifts the full window forward at the beginning of a document", () => {
  assert.deepEqual(chatAnchorActivePageRange(1), {
    pageStart: 0,
    pageEnd: 8,
  });
});

test("uses viewer page one for invalid or non-integral current pages", () => {
  for (const currentPageNumber of [Number.NaN, -1, 0, 1.5]) {
    assert.deepEqual(chatAnchorActivePageRange(currentPageNumber), {
      pageStart: 0,
      pageEnd: 8,
    });
  }
});
