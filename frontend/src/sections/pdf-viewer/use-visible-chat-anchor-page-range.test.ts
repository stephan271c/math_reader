import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { act, renderHook } from "@testing-library/react";

import {
  normalizeChatAnchorVisiblePageRange,
  useVisibleChatAnchorPageRange,
} from "./use-visible-chat-anchor-page-range";

test("converts EmbedPDF page numbers to one zero-based visible range", () => {
  assert.deepEqual(normalizeChatAnchorVisiblePageRange([1, 2, 3, 4], 1), {
    pageStart: 0,
    pageEnd: 3,
  });
  assert.deepEqual(normalizeChatAnchorVisiblePageRange([7, 4, 6, 5], 5), {
    pageStart: 3,
    pageEnd: 6,
  });
});

test("selects an eight-page contiguous window nearest the active page", () => {
  assert.deepEqual(
    normalizeChatAnchorVisiblePageRange(
      Array.from({ length: 12 }, (_, index) => index + 1),
      6,
    ),
    { pageStart: 2, pageEnd: 9 },
  );
  assert.deepEqual(
    normalizeChatAnchorVisiblePageRange(
      Array.from({ length: 12 }, (_, index) => index + 1),
      1,
    ),
    { pageStart: 0, pageEnd: 7 },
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
    useVisibleChatAnchorPageRange({
      activeViewerDocumentId: "viewer-document",
      currentPageNumber: 4,
      getVisiblePageNumbers,
      subscribeToPdfViewportChanges,
    }),
  );

  assert.deepEqual(result.current, { pageStart: 2, pageEnd: 5 });
  visiblePages = [8, 9, 10, 11, 12];
  act(() => viewportListener());
  assert.deepEqual(result.current, { pageStart: 7, pageEnd: 11 });
  assert.deepEqual(subscriptions, ["viewer-document"]);
});
