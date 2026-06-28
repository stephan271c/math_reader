"use client";

import { useCallback, useEffect, useRef, useState, type RefObject } from "react";

import type { DocumentChatAnchorRead } from "@/lib/backend-api";
import {
  buildChatAnchorPositions,
  type ChatAnchorViewportRect,
  type PositionedChatAnchor,
} from "@/lib/pdf-chat-anchor-positioning";
import {
  getEmbedPdfLayoutElements,
  getEmbedPdfLayoutMutationTarget,
  type EmbedPdfLayoutElements,
} from "@/lib/embedpdf-layout-elements";

type ChatAnchorViewerRef = {
  container?: HTMLElement | null;
};

export interface UseChatAnchorPositionsOptions {
  activeDocumentId: string | null;
  anchors: DocumentChatAnchorRead[];
  viewerRef: RefObject<ChatAnchorViewerRef | null>;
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
}

export function useChatAnchorPositions({
  activeDocumentId,
  anchors,
  viewerRef,
  getPageRectContentPosition,
  getPageContentBounds,
  subscribeToPdfViewportChanges,
}: UseChatAnchorPositionsOptions) {
  const overlayRef = useRef<HTMLDivElement | null>(null);
  const layoutElementsRef = useRef<EmbedPdfLayoutElements | null>(null);
  const missingViewportWarnedRef = useRef(false);
  const [positions, setPositions] = useState<PositionedChatAnchor[]>([]);

  const recomputePositions = useCallback(() => {
    const overlayElement = overlayRef.current;
    if (!activeDocumentId || !overlayElement || anchors.length === 0) {
      setPositions([]);
      return;
    }

    const layoutElements = getEmbedPdfLayoutElements(
      viewerRef.current?.container,
      {
        cachedElements: layoutElementsRef.current,
      },
    );
    if (!layoutElements) {
      layoutElementsRef.current = null;
      setPositions([]);
      if (
        process.env.NODE_ENV !== "production" &&
        !missingViewportWarnedRef.current
      ) {
        missingViewportWarnedRef.current = true;
        console.warn(
          "PDF chat anchors are hidden because the EmbedPDF viewport or scroller element is unavailable.",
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
        getPageRectContentPosition(activeDocumentId, pageIndex, pageRect),
      getPageContentBounds: (pageIndex) =>
        getPageContentBounds(activeDocumentId, pageIndex),
    });

    setPositions(nextPositions);
  }, [
    activeDocumentId,
    anchors,
    getPageContentBounds,
    getPageRectContentPosition,
    viewerRef,
  ]);

  useEffect(() => {
    if (!activeDocumentId) {
      setPositions([]);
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
      const layoutElements = getEmbedPdfLayoutElements(
        viewerRef.current?.container,
        {
          cachedElements: layoutElementsRef.current,
          forceRescan,
        },
      );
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

      const nextTarget = getEmbedPdfLayoutMutationTarget(
        viewerRef.current?.container,
      );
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
      activeDocumentId,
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
    activeDocumentId,
    recomputePositions,
    subscribeToPdfViewportChanges,
    viewerRef,
  ]);

  return { overlayRef, positions };
}
