"use client";

import { useCallback, useEffect, useRef, useState } from "react";

import type { DocumentChatAnchorRead } from "@/lib/api/backend";
import {
  buildChatAnchorPositions,
  type ChatAnchorViewportRect,
  type PositionedChatAnchor,
} from "@/lib/pdf/chat-anchor-positioning";
import type {
  PdfViewerLayoutElementOptions,
  PdfViewerLayoutElements,
} from "@/sections/pdf-viewer/pdf-viewer-geometry-types";

export interface UseChatAnchorPositionsOptions {
  activeBackendDocumentId: string | null;
  activeViewerDocumentId: string | null;
  anchors: DocumentChatAnchorRead[];
  getPageRectContentPosition: (
    documentId: string,
    pageIndex: number,
    rect: ChatAnchorViewportRect,
  ) => ChatAnchorViewportRect | null;
  getPageContentBounds: (
    documentId: string,
    pageIndex: number,
  ) => ChatAnchorViewportRect | null;
  subscribeToPdfViewportChanges: (
    documentId: string,
    listener: () => void,
  ) => () => void;
  getViewerLayoutElements: (
    options?: PdfViewerLayoutElementOptions,
  ) => PdfViewerLayoutElements | null;
  getViewerLayoutMutationTarget: () => Node | null;
}

type ScopedChatAnchorPositions = {
  documentId: string | null;
  positions: PositionedChatAnchor[];
};

const EMPTY_CHAT_ANCHOR_POSITIONS: PositionedChatAnchor[] = [];

export function useChatAnchorPositions({
  activeBackendDocumentId,
  activeViewerDocumentId,
  anchors,
  getPageRectContentPosition,
  getPageContentBounds,
  getViewerLayoutElements,
  getViewerLayoutMutationTarget,
  subscribeToPdfViewportChanges,
}: UseChatAnchorPositionsOptions) {
  const overlayRef = useRef<HTMLDivElement | null>(null);
  const layoutElementsRef = useRef<PdfViewerLayoutElements | null>(null);
  const missingViewportWarnedRef = useRef(false);
  const [scopedPositions, setScopedPositions] =
    useState<ScopedChatAnchorPositions>(() => ({
      documentId: activeBackendDocumentId,
      positions: EMPTY_CHAT_ANCHOR_POSITIONS,
    }));

  const publishPositions = useCallback(
    (nextPositions: PositionedChatAnchor[]) => {
      setScopedPositions((current) => {
        if (
          nextPositions.length === 0 &&
          current.documentId === activeBackendDocumentId &&
          current.positions.length === 0
        ) {
          return current;
        }
        return {
          documentId: activeBackendDocumentId,
          positions:
            nextPositions.length === 0
              ? EMPTY_CHAT_ANCHOR_POSITIONS
              : nextPositions,
        };
      });
    },
    [activeBackendDocumentId],
  );

  const recomputePositions = useCallback(() => {
    const overlayElement = overlayRef.current;
    if (
      !activeBackendDocumentId ||
      !activeViewerDocumentId ||
      !overlayElement ||
      anchors.length === 0
    ) {
      publishPositions(EMPTY_CHAT_ANCHOR_POSITIONS);
      return;
    }

    const layoutElements = getViewerLayoutElements({
      cachedElements: layoutElementsRef.current,
    });
    if (!layoutElements) {
      layoutElementsRef.current = null;
      publishPositions(EMPTY_CHAT_ANCHOR_POSITIONS);
      if (
        process.env.NODE_ENV !== "production" &&
        !missingViewportWarnedRef.current
      ) {
        missingViewportWarnedRef.current = true;
        console.warn(
          "PDF chat anchors are hidden because the PDF viewer viewport or scroller element is unavailable.",
        );
      }
      return;
    }

    missingViewportWarnedRef.current = false;
    layoutElementsRef.current = layoutElements;
    const { viewportElement, scrollerElement } = layoutElements;
    const overlayRect = overlayElement.getBoundingClientRect();
    const viewportRect = viewportElement.getBoundingClientRect();
    const scrollerRect = scrollerElement.getBoundingClientRect();
    const viewportBounds = {
      left: viewportRect.left - overlayRect.left,
      top: viewportRect.top - overlayRect.top,
      width: viewportRect.width,
      height: viewportRect.height,
    };
    const contentOrigin = {
      left: scrollerRect.left - overlayRect.left,
      top: scrollerRect.top - overlayRect.top,
    };

    const nextPositions = buildChatAnchorPositions({
      anchors,
      viewportBounds,
      contentOrigin,
      getPageRectContentPosition: (pageIndex, pageRect) =>
        getPageRectContentPosition(activeViewerDocumentId, pageIndex, pageRect),
      getPageContentBounds: (pageIndex) =>
        getPageContentBounds(activeViewerDocumentId, pageIndex),
    });

    publishPositions(nextPositions);
  }, [
    activeBackendDocumentId,
    activeViewerDocumentId,
    anchors,
    getPageContentBounds,
    getPageRectContentPosition,
    getViewerLayoutElements,
    publishPositions,
  ]);

  useEffect(() => {
    if (!activeViewerDocumentId) {
      // Persist the empty scope so reopening the same document cannot revive
      // positions calculated before the viewer was inactive.
      // eslint-disable-next-line react-hooks/set-state-in-effect
      publishPositions(EMPTY_CHAT_ANCHOR_POSITIONS);
      return;
    }

    let animationFrame: number | null = null;
    let resizeObserver: ResizeObserver | null = null;
    let mutationObserver: MutationObserver | null = null;
    let mutationObserverTarget: Node | null = null;

    const scheduleRecompute = () => {
      if (animationFrame !== null) {
        window.cancelAnimationFrame(animationFrame);
      }
      animationFrame = window.requestAnimationFrame(() => {
        animationFrame = null;
        recomputePositions();
      });
    };

    const observeLayoutElements = (forceRescan = false) => {
      resizeObserver?.disconnect();
      if (typeof ResizeObserver === "undefined") {
        return;
      }

      resizeObserver = new ResizeObserver(scheduleRecompute);
      if (overlayRef.current) {
        resizeObserver.observe(overlayRef.current);
      }
      const layoutElements = getViewerLayoutElements({
        cachedElements: layoutElementsRef.current,
        forceRescan,
      });
      layoutElementsRef.current = layoutElements;
      if (layoutElements) {
        resizeObserver.observe(layoutElements.viewportElement);
        resizeObserver.observe(layoutElements.scrollerElement);
      }
    };

    const observeLayoutMutations = () => {
      if (typeof MutationObserver === "undefined") {
        return;
      }

      const nextTarget = getViewerLayoutMutationTarget();
      if (nextTarget === mutationObserverTarget) {
        return;
      }

      mutationObserver?.disconnect();
      mutationObserver = null;
      mutationObserverTarget = nextTarget;

      if (!nextTarget) {
        return;
      }

      mutationObserver = new MutationObserver(() => {
        observeLayoutElements(true);
        observeLayoutMutations();
        scheduleRecompute();
      });
      mutationObserver.observe(nextTarget, {
        attributes: true,
        childList: true,
        subtree: true,
      });
    };

    observeLayoutElements();
    observeLayoutMutations();
    scheduleRecompute();
    const unsubscribe = subscribeToPdfViewportChanges(
      activeViewerDocumentId,
      scheduleRecompute,
    );

    window.addEventListener("resize", scheduleRecompute);

    return () => {
      if (animationFrame !== null) {
        window.cancelAnimationFrame(animationFrame);
      }
      resizeObserver?.disconnect();
      mutationObserver?.disconnect();
      window.removeEventListener("resize", scheduleRecompute);
      unsubscribe();
    };
  }, [
    activeViewerDocumentId,
    getViewerLayoutElements,
    getViewerLayoutMutationTarget,
    publishPositions,
    recomputePositions,
    subscribeToPdfViewportChanges,
  ]);

  const positions =
    scopedPositions.documentId === activeBackendDocumentId
      ? scopedPositions.positions
      : EMPTY_CHAT_ANCHOR_POSITIONS;

  return { overlayRef, positions };
}
