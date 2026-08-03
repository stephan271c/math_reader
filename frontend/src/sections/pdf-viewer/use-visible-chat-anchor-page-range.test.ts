import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { act, renderHook } from "@testing-library/react";

import {
  normalizeChatAnchorVisiblePageRanges,
  useVisibleChatAnchorPageRanges,
} from "./use-visible-chat-anchor-page-range";

test("converts contiguous EmbedPDF page numbers to one zero-based range", () => {
  assert.deepEqual(normalizeChatAnchorVisiblePageRanges([1, 2, 3, 4], 1), [
    { pageStart: 0, pageEnd: 3 },
  ]);
  assert.deepEqual(normalizeChatAnchorVisiblePageRanges([7, 4, 6, 5], 5), [
    { pageStart: 3, pageEnd: 6 },
  ]);
});

test("covers every sparse reported page with bounded contiguous ranges", () => {
  assert.deepEqual(normalizeChatAnchorVisiblePageRanges([1, 3, 5, 7, 9], 5), [
    { pageStart: 0, pageEnd: 0 },
    { pageStart: 2, pageEnd: 2 },
    { pageStart: 4, pageEnd: 4 },
    { pageStart: 6, pageEnd: 6 },
    { pageStart: 8, pageEnd: 8 },
  ]);
  assert.deepEqual(
    normalizeChatAnchorVisiblePageRanges([1, 10, 20, 30, 40, 50, 60, 70], 30),
    [
      { pageStart: 0, pageEnd: 0 },
      { pageStart: 9, pageEnd: 9 },
      { pageStart: 19, pageEnd: 19 },
      { pageStart: 29, pageEnd: 29 },
      { pageStart: 39, pageEnd: 39 },
      { pageStart: 49, pageEnd: 49 },
      { pageStart: 59, pageEnd: 59 },
      { pageStart: 69, pageEnd: 69 },
    ],
  );
});

test("normalizes invalid and duplicate viewer pages before zero-based conversion", () => {
  assert.deepEqual(
    normalizeChatAnchorVisiblePageRanges([Number.NaN, -1, 0, 1, 1, 2.5], 1),
    [{ pageStart: 0, pageEnd: 0 }],
  );
});

test("selects at most eight actual reported pages nearest the active page", () => {
  assert.deepEqual(
    normalizeChatAnchorVisiblePageRanges(
      Array.from({ length: 12 }, (_, index) => index + 1),
      6,
    ),
    [{ pageStart: 2, pageEnd: 9 }],
  );
  assert.deepEqual(
    normalizeChatAnchorVisiblePageRanges(
      Array.from({ length: 11 }, (_, index) => index * 2 + 1),
      11,
    ),
    [
      { pageStart: 4, pageEnd: 4 },
      { pageStart: 6, pageEnd: 6 },
      { pageStart: 8, pageEnd: 8 },
      { pageStart: 10, pageEnd: 10 },
      { pageStart: 12, pageEnd: 12 },
      { pageStart: 14, pageEnd: 14 },
      { pageStart: 16, pageEnd: 16 },
      { pageStart: 18, pageEnd: 18 },
    ],
  );
});

test("observes the active document's live EmbedPDF visible-page metrics", () => {
  let visiblePages = [3, 4, 5, 6];
  let viewportListener: () => void = () => undefined;
  const subscriptions: string[] = [];
  const getVisiblePageNumbers = () => visiblePages;
  const subscribeToPdfViewportChanges = (
    documentId: string,
    listener: () => void,
  ) => {
    subscriptions.push(documentId);
    viewportListener = listener;
    return () => undefined;
  };
  const { result } = renderHook(() =>
    useVisibleChatAnchorPageRanges({
      activeViewerDocumentId: "viewer-document",
      currentPageNumber: 4,
      getVisiblePageNumbers,
      subscribeToPdfViewportChanges,
    }),
  );

  assert.deepEqual(result.current, [{ pageStart: 2, pageEnd: 5 }]);
  visiblePages = [8, 9, 10, 11, 12];
  act(() => viewportListener());
  assert.deepEqual(result.current, [{ pageStart: 7, pageEnd: 11 }]);
  assert.deepEqual(subscriptions, ["viewer-document"]);
});
