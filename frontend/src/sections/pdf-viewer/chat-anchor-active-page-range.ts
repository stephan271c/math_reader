export const CHAT_ANCHOR_ACTIVE_PAGE_RADIUS = 4;
export const CHAT_ANCHOR_ACTIVE_PAGE_RANGE_MAX =
  CHAT_ANCHOR_ACTIVE_PAGE_RADIUS * 2 + 1;

export interface ChatAnchorActivePageRange {
  pageStart: number;
  pageEnd: number;
}

export function chatAnchorActivePageRange(
  currentPageNumber: number,
): ChatAnchorActivePageRange {
  const validCurrentPageNumber =
    Number.isInteger(currentPageNumber) && currentPageNumber >= 1
      ? currentPageNumber
      : 1;
  const currentPageIndex = validCurrentPageNumber - 1;
  const pageStart = Math.max(
    0,
    currentPageIndex - CHAT_ANCHOR_ACTIVE_PAGE_RADIUS,
  );
  return {
    pageStart,
    pageEnd: pageStart + CHAT_ANCHOR_ACTIVE_PAGE_RANGE_MAX - 1,
  };
}
