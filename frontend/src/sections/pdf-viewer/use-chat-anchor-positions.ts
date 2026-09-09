"use client";

import { useCallback, useEffect, useState } from "react";

import type { ChatAnchorOverlayRead } from "@/lib/api/backend";
import {
  buildChatAnchorPositions,
  type ChatAnchorViewportRect,
  type PositionedChatAnchor,
} from "@/lib/pdf/chat-anchor-positioning";
import type {
  PdfViewerLayoutElementOptions,
  PdfViewerLayoutElements,
} from "@/sections/pdf-viewer/pdf-viewer-geometry-types";
import { useViewerLayoutObservation } from "@/sections/pdf-viewer/use-viewer-layout-observation";

export interface UseChatAnchorPositionsOptions {
  activeBackendDocumentId: string | null;
  activeViewerDocumentId: string | null;
  anchors: ChatAnchorOverlayRead[];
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
  backendDocumentId: string | null;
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
  const [scopedPositions, setScopedPositions] =
    useState<ScopedChatAnchorPositions>(() => ({
      backendDocumentId: activeBackendDocumentId,
      positions: EMPTY_CHAT_ANCHOR_POSITIONS,
    }));

  const publishPositions = useCallback(
    (nextPositions: PositionedChatAnchor[]) => {
      setScopedPositions((current) => {
        if (
          nextPositions.length === 0 &&
          current.backendDocumentId === activeBackendDocumentId &&
          current.positions.length === 0
        ) {
          return current;
        }
        return {
          backendDocumentId: activeBackendDocumentId,
          positions:
            nextPositions.length === 0
              ? EMPTY_CHAT_ANCHOR_POSITIONS
              : nextPositions,
        };
      });
    },
    [activeBackendDocumentId],
  );

  const recomputePositions = useCallback(
    ({
      layoutElements,
      overlayElement,
    }: {
      layoutElements: PdfViewerLayoutElements | null;
      overlayElement: HTMLDivElement | null;
    }) => {
      if (
        !activeBackendDocumentId ||
        !activeViewerDocumentId ||
        !overlayElement ||
        anchors.length === 0
      ) {
        publishPositions(EMPTY_CHAT_ANCHOR_POSITIONS);
        return;
      }

      if (!layoutElements) {
        publishPositions(EMPTY_CHAT_ANCHOR_POSITIONS);
        return;
      }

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
          getPageRectContentPosition(
            activeViewerDocumentId,
            pageIndex,
            pageRect,
          ),
        getPageContentBounds: (pageIndex) =>
          getPageContentBounds(activeViewerDocumentId, pageIndex),
      });

      publishPositions(nextPositions);
    },
    [
      activeBackendDocumentId,
      activeViewerDocumentId,
      anchors,
      getPageContentBounds,
      getPageRectContentPosition,
      publishPositions,
    ],
  );

  useEffect(() => {
    if (!activeViewerDocumentId) {
      // Persist the empty scope so reopening the same document cannot revive
      // positions calculated before the viewer was inactive.
      // eslint-disable-next-line react-hooks/set-state-in-effect
      publishPositions(EMPTY_CHAT_ANCHOR_POSITIONS);
    }
  }, [activeViewerDocumentId, publishPositions]);

  const overlayRef = useViewerLayoutObservation({
    activeViewerDocumentId,
    getViewerLayoutElements,
    getViewerLayoutMutationTarget,
    onLayoutChange: recomputePositions,
    subscribeToPdfViewportChanges,
  });

  const positions =
    scopedPositions.backendDocumentId === activeBackendDocumentId
      ? scopedPositions.positions
      : EMPTY_CHAT_ANCHOR_POSITIONS;

  return { overlayRef, positions };
}
