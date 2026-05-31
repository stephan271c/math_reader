import type { DocumentChatAnchorRead } from "@/lib/backend-api";

export const CHAT_ANCHOR_BUTTON_SIZE = 24;
export const CHAT_ANCHOR_BUTTON_MARGIN = 4;
export const CHAT_ANCHOR_GAP = 6;
export const CHAT_ANCHOR_PAGE_MARGIN = 8;
export const CHAT_ANCHOR_STAGGER_SIZE = 18;

export interface ChatAnchorViewportRect {
  origin: {
    x: number;
    y: number;
  };
  size: {
    width: number;
    height: number;
  };
}

export interface ChatAnchorOverlayBounds {
  left: number;
  top: number;
  width: number;
  height: number;
}

export interface ChatAnchorContentOrigin {
  left: number;
  top: number;
}

export interface PositionedChatAnchor {
  id: string;
  threadId: string;
  preview: string;
  left: number;
  top: number;
}

type BackendAnchorRect =
  DocumentChatAnchorRead["pages"][number]["rects"][number];

function unionViewportRects(
  rects: ChatAnchorViewportRect[],
): ChatAnchorViewportRect | null {
  if (!rects.length) {
    return null;
  }

  const left = Math.min(...rects.map((rect) => rect.origin.x));
  const top = Math.min(...rects.map((rect) => rect.origin.y));
  const right = Math.max(
    ...rects.map((rect) => rect.origin.x + rect.size.width),
  );
  const bottom = Math.max(
    ...rects.map((rect) => rect.origin.y + rect.size.height),
  );

  return {
    origin: { x: left, y: top },
    size: { width: right - left, height: bottom - top },
  };
}

export function toChatAnchorViewportRect(
  rect: BackendAnchorRect,
): ChatAnchorViewportRect | null {
  const values = [rect.x0, rect.y0, rect.x1, rect.y1];
  if (values.some((value) => !Number.isFinite(value))) {
    return null;
  }

  const left = Math.min(rect.x0, rect.x1);
  const top = Math.min(rect.y0, rect.y1);
  const right = Math.max(rect.x0, rect.x1);
  const bottom = Math.max(rect.y0, rect.y1);
  const width = right - left;
  const height = bottom - top;
  if (width <= 0 || height <= 0) {
    return null;
  }

  return {
    origin: { x: left, y: top },
    size: { width, height },
  };
}

export function buildChatAnchorPositions({
  anchors,
  viewportBounds,
  contentOrigin,
  getPageRectContentPosition,
  getPageContentBounds,
}: {
  anchors: DocumentChatAnchorRead[];
  viewportBounds: ChatAnchorOverlayBounds;
  contentOrigin: ChatAnchorContentOrigin;
  getPageRectContentPosition: (
    pageIndex: number,
    rect: ChatAnchorViewportRect,
  ) => ChatAnchorViewportRect | null;
  getPageContentBounds?: (
    pageIndex: number,
  ) => ChatAnchorViewportRect | null;
}): PositionedChatAnchor[] {
  const viewportRight = viewportBounds.left + viewportBounds.width;
  const viewportBottom = viewportBounds.top + viewportBounds.height;
  const minLeft = viewportBounds.left + CHAT_ANCHOR_BUTTON_MARGIN;
  const minTop = viewportBounds.top + CHAT_ANCHOR_BUTTON_MARGIN;
  const maxLeft =
    viewportRight - CHAT_ANCHOR_BUTTON_SIZE - CHAT_ANCHOR_BUTTON_MARGIN;
  const maxTop =
    viewportBottom - CHAT_ANCHOR_BUTTON_SIZE - CHAT_ANCHOR_BUTTON_MARGIN;

  if (maxLeft < minLeft || maxTop < minTop) {
    return [];
  }

  return anchors.flatMap((anchor, index) =>
    anchor.pages.flatMap((page) => {
      const pageRect = unionViewportRects(
        page.rects
          .map(toChatAnchorViewportRect)
          .filter((rect): rect is ChatAnchorViewportRect => rect !== null),
      );
      if (!pageRect) return [];

      const contentRect = getPageRectContentPosition(
        page.page_index,
        pageRect,
      );
      if (!contentRect) return [];

      const rectLeft = contentOrigin.left + contentRect.origin.x;
      const rectTop = contentOrigin.top + contentRect.origin.y;
      const rectRight = rectLeft + contentRect.size.width;
      const rectBottom = rectTop + contentRect.size.height;
      if (
        rectRight < viewportBounds.left ||
        rectLeft > viewportRight ||
        rectBottom < viewportBounds.top ||
        rectTop > viewportBottom
      ) {
        return [];
      }

      const pageBounds = getPageContentBounds?.(page.page_index);
      let rawLeft =
        rectRight + CHAT_ANCHOR_GAP + (index % 3) * CHAT_ANCHOR_STAGGER_SIZE;
      if (pageBounds) {
        const pageLeft = contentOrigin.left + pageBounds.origin.x;
        const pageRight = pageLeft + pageBounds.size.width;
        const pageLeftAnchor = pageLeft + CHAT_ANCHOR_PAGE_MARGIN;
        const pageRightAnchor =
          pageRight - CHAT_ANCHOR_BUTTON_SIZE - CHAT_ANCHOR_PAGE_MARGIN;
        const leftMarginSpace = rectLeft - pageLeft;
        const rightMarginSpace = pageRight - rectRight;

        rawLeft =
          rightMarginSpace >= leftMarginSpace
            ? pageRightAnchor
            : pageLeftAnchor;
      }
      const rawTop = rectTop + Math.floor(index / 3) * CHAT_ANCHOR_STAGGER_SIZE;
      const left = Math.max(minLeft, Math.min(rawLeft, maxLeft));
      const top = Math.max(minTop, Math.min(rawTop, maxTop));
      const preview = anchor.selected_text
        ? anchor.selected_text.slice(0, 80)
        : "Open conversation";

      return [
        {
          id: `${anchor.id}:${page.page_index}`,
          threadId: anchor.thread_id,
          preview,
          left,
          top,
        },
      ];
    }),
  );
}
