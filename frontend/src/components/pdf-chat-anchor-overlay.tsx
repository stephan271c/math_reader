"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { MessageCircle } from "lucide-react";
import { useQueryState } from "nuqs";

import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { usePdfViewer } from "@/providers/PdfViewer";
import {
  buildChatAnchorPositions,
  type PositionedChatAnchor,
} from "@/lib/pdf-chat-anchor-positioning";
import {
  getEmbedPdfLayoutElements,
  getEmbedPdfLayoutMutationTarget,
  type EmbedPdfLayoutElements,
} from "@/lib/embedpdf-layout-elements";

export function ChatAnchorOverlay() {
  const [, setThreadId] = useQueryState("threadId");
  const {
    viewerRef,
    viewerState,
    chatAnchorsByDocument,
    backendDocumentIdForViewerId,
    getPageRectContentPosition,
    getPageContentBounds,
    subscribeToPdfViewportChanges,
  } = usePdfViewer();
  const overlayRef = useRef<HTMLDivElement | null>(null);
  const layoutElementsRef = useRef<EmbedPdfLayoutElements | null>(null);
  const missingViewportWarnedRef = useRef(false);
  const [positions, setPositions] = useState<PositionedChatAnchor[]>([]);

  const activeDocumentId = viewerState.activeDocumentId;
  const backendDocumentId = activeDocumentId
    ? backendDocumentIdForViewerId(activeDocumentId)
    : null;
  const anchors = useMemo(
    () =>
      backendDocumentId ? (chatAnchorsByDocument[backendDocumentId] ?? []) : [],
    [backendDocumentId, chatAnchorsByDocument],
  );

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

  return (
    <div ref={overlayRef} className="pointer-events-none absolute inset-0 z-20">
      {positions.map((anchor) => (
        <Tooltip key={anchor.id}>
          <TooltipTrigger asChild>
            <button
              type="button"
              className="pointer-events-auto absolute flex size-6 items-center justify-center rounded-full border border-[#2F6868]/30 bg-white text-[#2F6868] shadow-sm hover:bg-[#2F6868] hover:text-white"
              style={{ left: anchor.left, top: anchor.top }}
              onClick={() => {
                void setThreadId(anchor.threadId);
              }}
            >
              <MessageCircle className="size-3.5" />
              <span className="sr-only">{anchor.preview}</span>
            </button>
          </TooltipTrigger>
          <TooltipContent>{anchor.preview}</TooltipContent>
        </Tooltip>
      ))}
    </div>
  );
}
