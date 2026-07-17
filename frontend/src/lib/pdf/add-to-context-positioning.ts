import type { SelectionPage, SelectionRect } from "@/lib/chat/scope";
import type { PdfViewportRect } from "@/sections/pdf-viewer/pdf-viewer-geometry-types";

export const ADD_TO_CONTEXT_WIDTH = 132;
export const ADD_TO_CONTEXT_HEIGHT = 36;
export const ADD_TO_CONTEXT_GAP = 8;
export const ADD_TO_CONTEXT_MARGIN = 6;

export interface AddToContextPosition {
  left: number;
  top: number;
}

interface OverlayBounds {
  left: number;
  top: number;
  width: number;
  height: number;
}

function selectionRectToViewportRect(rect: SelectionRect): PdfViewportRect {
  return {
    origin: { x: rect.x0, y: rect.y0 },
    size: { width: rect.x1 - rect.x0, height: rect.y1 - rect.y0 },
  };
}

export function buildAddToContextPosition({
  contentOrigin,
  getPageRectContentPosition,
  pages,
  viewportBounds,
}: {
  contentOrigin: { left: number; top: number };
  getPageRectContentPosition: (
    pageIndex: number,
    rect: PdfViewportRect,
  ) => PdfViewportRect | null;
  pages: SelectionPage[];
  viewportBounds: OverlayBounds;
}): AddToContextPosition | null {
  const viewportRight = viewportBounds.left + viewportBounds.width;
  const viewportBottom = viewportBounds.top + viewportBounds.height;
  const visibleRects = pages.flatMap((page) =>
    page.rects.flatMap((rect) => {
      const contentRect = getPageRectContentPosition(
        page.page_index,
        selectionRectToViewportRect(rect),
      );
      if (!contentRect) return [];
      const left = contentOrigin.left + contentRect.origin.x;
      const top = contentOrigin.top + contentRect.origin.y;
      const right = left + contentRect.size.width;
      const bottom = top + contentRect.size.height;
      if (
        right <= viewportBounds.left ||
        left >= viewportRight ||
        bottom <= viewportBounds.top ||
        top >= viewportBottom
      ) {
        return [];
      }
      return [{ left, top, right, bottom }];
    }),
  );
  if (visibleRects.length === 0) return null;

  const topmost = visibleRects.reduce((best, rect) =>
    rect.top < best.top ? rect : best,
  );
  const topBand = visibleRects.filter(
    (rect) => rect.top < topmost.bottom && rect.bottom > topmost.top,
  );
  const unionLeft = Math.min(...topBand.map((rect) => rect.left));
  const unionRight = Math.max(...topBand.map((rect) => rect.right));
  const unionTop = Math.min(...topBand.map((rect) => rect.top));
  const top = unionTop - ADD_TO_CONTEXT_GAP - ADD_TO_CONTEXT_HEIGHT;
  const minTop = viewportBounds.top + ADD_TO_CONTEXT_MARGIN;
  if (top < minTop) return null;

  const minLeft = viewportBounds.left + ADD_TO_CONTEXT_MARGIN;
  const maxLeft = viewportRight - ADD_TO_CONTEXT_MARGIN - ADD_TO_CONTEXT_WIDTH;
  if (maxLeft < minLeft) return null;
  const centeredLeft = (unionLeft + unionRight) / 2 - ADD_TO_CONTEXT_WIDTH / 2;

  return {
    left: Math.max(minLeft, Math.min(centeredLeft, maxLeft)),
    top,
  };
}
