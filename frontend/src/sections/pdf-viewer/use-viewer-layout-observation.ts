"use client";

import { useEffect, useRef } from "react";

import type {
  PdfViewerLayoutElementOptions,
  PdfViewerLayoutElements,
} from "./pdf-viewer-geometry-types";

export type ViewerLayoutObservation = Readonly<{
  layoutElements: PdfViewerLayoutElements | null;
  overlayElement: HTMLDivElement | null;
}>;

export function useViewerLayoutObservation({
  activeViewerDocumentId,
  getViewerLayoutElements,
  getViewerLayoutMutationTarget,
  onLayoutChange,
  subscribeToPdfViewportChanges,
}: {
  activeViewerDocumentId: string | null;
  getViewerLayoutElements: (
    options?: PdfViewerLayoutElementOptions,
  ) => PdfViewerLayoutElements | null;
  getViewerLayoutMutationTarget: () => Node | null;
  onLayoutChange: (observation: ViewerLayoutObservation) => void;
  subscribeToPdfViewportChanges: (
    documentId: string,
    listener: () => void,
  ) => () => void;
}) {
  const overlayRef = useRef<HTMLDivElement | null>(null);
  const layoutElementsRef = useRef<PdfViewerLayoutElements | null>(null);

  useEffect(() => {
    if (!activeViewerDocumentId) return;

    let animationFrame: number | null = null;
    let resizeObserver: ResizeObserver | null = null;
    let mutationObserver: MutationObserver | null = null;
    let mutationObserverTarget: Node | null = null;
    let mutationObserverParent: Node | null = null;

    const readLayoutElements = (forceRescan = false) => {
      const layoutElements = getViewerLayoutElements({
        cachedElements: layoutElementsRef.current,
        forceRescan,
      });
      layoutElementsRef.current = layoutElements;
      return layoutElements;
    };

    const scheduleLayoutChange = () => {
      if (animationFrame !== null) {
        window.cancelAnimationFrame(animationFrame);
      }
      animationFrame = window.requestAnimationFrame(() => {
        animationFrame = null;
        onLayoutChange({
          layoutElements: readLayoutElements(),
          overlayElement: overlayRef.current,
        });
      });
    };

    const observeLayoutElements = (forceRescan = false) => {
      resizeObserver?.disconnect();
      const layoutElements = readLayoutElements(forceRescan);
      if (typeof ResizeObserver === "undefined") return;

      resizeObserver = new ResizeObserver(scheduleLayoutChange);
      if (overlayRef.current) resizeObserver.observe(overlayRef.current);
      if (layoutElements) {
        resizeObserver.observe(layoutElements.viewportElement);
        resizeObserver.observe(layoutElements.scrollerElement);
      }
    };

    const observeLayoutMutations = () => {
      if (typeof MutationObserver === "undefined") return;
      const nextTarget = getViewerLayoutMutationTarget();
      const nextParent = nextTarget?.parentNode ?? null;
      if (
        nextTarget === mutationObserverTarget &&
        nextParent === mutationObserverParent
      ) {
        return;
      }

      mutationObserver?.disconnect();
      mutationObserver = null;
      mutationObserverTarget = nextTarget;
      mutationObserverParent = nextParent;
      if (!nextTarget) return;

      mutationObserver = new MutationObserver(() => {
        observeLayoutElements(true);
        observeLayoutMutations();
        scheduleLayoutChange();
      });
      mutationObserver.observe(nextTarget, {
        attributes: true,
        childList: true,
        subtree: true,
      });
      if (nextParent) {
        mutationObserver.observe(nextParent, { childList: true });
      }
    };

    observeLayoutElements();
    observeLayoutMutations();
    scheduleLayoutChange();
    const unsubscribe = subscribeToPdfViewportChanges(
      activeViewerDocumentId,
      scheduleLayoutChange,
    );
    window.addEventListener("resize", scheduleLayoutChange);

    return () => {
      if (animationFrame !== null) {
        window.cancelAnimationFrame(animationFrame);
      }
      resizeObserver?.disconnect();
      mutationObserver?.disconnect();
      unsubscribe();
      window.removeEventListener("resize", scheduleLayoutChange);
    };
  }, [
    activeViewerDocumentId,
    getViewerLayoutElements,
    getViewerLayoutMutationTarget,
    onLayoutChange,
    subscribeToPdfViewportChanges,
  ]);

  return overlayRef;
}
