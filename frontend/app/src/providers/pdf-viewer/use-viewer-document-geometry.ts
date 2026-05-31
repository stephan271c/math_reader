import { useCallback, type RefObject } from "react";

import type { ScrollCapability } from "@embedpdf/plugin-scroll";
import type { ViewportCapability } from "@embedpdf/plugin-viewport";
import type { ScopedScrollCapability } from "./embedpdf-capabilities";
import type { PdfViewportRect } from "./types";

interface UseViewerDocumentGeometryOptions {
  scrollRef: RefObject<ScrollCapability | null>;
  viewportRef: RefObject<ViewportCapability | null>;
}

export function useViewerDocumentGeometry({
  scrollRef,
  viewportRef,
}: UseViewerDocumentGeometryOptions) {
  const getPageRectContentPosition = useCallback(
    (
      documentId: string,
      pageIndex: number,
      rect: PdfViewportRect,
    ): PdfViewportRect | null => {
      if (!Number.isInteger(pageIndex) || pageIndex < 0) {
        return null;
      }
      const scroll = scrollRef.current;
      if (!scroll) {
        return null;
      }

      try {
        const scrollScope = scroll.forDocument(
          documentId,
        ) as ScopedScrollCapability;
        const position = scrollScope.getRectPositionForPage(pageIndex, rect);
        if (!position) {
          return null;
        }
        return position;
      } catch {
        return null;
      }
    },
    [scrollRef],
  );

  const getPageContentBounds = useCallback(
    (documentId: string, pageIndex: number): PdfViewportRect | null => {
      if (!Number.isInteger(pageIndex) || pageIndex < 0) {
        return null;
      }
      const scroll = scrollRef.current;
      if (!scroll) {
        return null;
      }

      try {
        const scrollScope = scroll.forDocument(
          documentId,
        ) as ScopedScrollCapability;
        const pages = scrollScope.getSpreadPagesWithRotatedSize?.().flat();
        const page = pages?.find((candidate) => candidate.index === pageIndex);
        if (!page) {
          return null;
        }

        return scrollScope.getRectPositionForPage(pageIndex, {
          origin: { x: 0, y: 0 },
          size: page.size,
        });
      } catch {
        return null;
      }
    },
    [scrollRef],
  );

  const subscribeToPdfViewportChanges = useCallback(
    (documentId: string, listener: () => void): (() => void) => {
      const subscriptions: Array<() => void> = [];
      const scroll = scrollRef.current;
      const viewport = viewportRef.current;

      const subscribe = (unsubscribe: (() => void) | undefined) => {
        if (unsubscribe) {
          subscriptions.push(unsubscribe);
        }
      };

      const notifyIfMatchingDocument = (event: { documentId: string }) => {
        if (event.documentId === documentId) {
          listener();
        }
      };

      subscribe(scroll?.onScroll?.(notifyIfMatchingDocument));
      subscribe(scroll?.onLayoutChange?.(notifyIfMatchingDocument));
      subscribe(scroll?.onLayoutReady?.(notifyIfMatchingDocument));
      subscribe(viewport?.onViewportChange?.(notifyIfMatchingDocument));
      subscribe(viewport?.onScrollChange?.(notifyIfMatchingDocument));
      subscribe(viewport?.onViewportResize?.(notifyIfMatchingDocument));

      return () => {
        subscriptions.forEach((unsubscribe) => unsubscribe());
      };
    },
    [scrollRef, viewportRef],
  );

  return {
    getPageContentBounds,
    getPageRectContentPosition,
    subscribeToPdfViewportChanges,
  };
}
