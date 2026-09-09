"use client";

import { useCallback, useEffect, useState } from "react";

import {
  buildAddToContextPosition,
  type AddToContextPosition,
} from "@/lib/pdf/add-to-context-positioning";
import type { ViewerSelectionDraft } from "./selection-resolution-controller";
import type {
  PdfViewerLayoutElementOptions,
  PdfViewerLayoutElements,
  PdfViewportRect,
} from "@/sections/pdf-viewer/pdf-viewer-geometry-types";
import { useViewerLayoutObservation } from "@/sections/pdf-viewer/use-viewer-layout-observation";

type ScopedAddToContextPosition = {
  viewerDocumentId: string;
  position: AddToContextPosition | null;
  revision: number;
};

export function useAddToContextPosition({
  activeViewerDocumentId,
  draft,
  getPageRectContentPosition,
  getViewerLayoutElements,
  getViewerLayoutMutationTarget,
  subscribeToPdfViewportChanges,
}: {
  activeViewerDocumentId: string | null;
  draft: ViewerSelectionDraft | null;
  getPageRectContentPosition: (
    documentId: string,
    pageIndex: number,
    rect: PdfViewportRect,
  ) => PdfViewportRect | null;
  getViewerLayoutElements: (
    options?: PdfViewerLayoutElementOptions,
  ) => PdfViewerLayoutElements | null;
  getViewerLayoutMutationTarget: () => Node | null;
  subscribeToPdfViewportChanges: (
    documentId: string,
    listener: () => void,
  ) => () => void;
}) {
  const [scopedPosition, setScopedPosition] =
    useState<ScopedAddToContextPosition | null>(null);

  const recompute = useCallback(
    ({
      layoutElements: layout,
      overlayElement: overlay,
    }: {
      layoutElements: PdfViewerLayoutElements | null;
      overlayElement: HTMLDivElement | null;
    }) => {
      if (
        !overlay ||
        !draft ||
        activeViewerDocumentId !== draft.viewerDocumentId
      ) {
        setScopedPosition(null);
        return;
      }
      if (!layout) {
        setScopedPosition(null);
        return;
      }
      const overlayRect = overlay.getBoundingClientRect();
      const viewportRect = layout.viewportElement.getBoundingClientRect();
      const scrollerRect = layout.scrollerElement.getBoundingClientRect();
      setScopedPosition({
        viewerDocumentId: draft.viewerDocumentId,
        position: buildAddToContextPosition({
          contentOrigin: {
            left: scrollerRect.left - overlayRect.left,
            top: scrollerRect.top - overlayRect.top,
          },
          getPageRectContentPosition: (pageIndex, rect) =>
            getPageRectContentPosition(draft.viewerDocumentId, pageIndex, rect),
          pages: draft.rawSelection.pages,
          viewportBounds: {
            left: viewportRect.left - overlayRect.left,
            top: viewportRect.top - overlayRect.top,
            width: viewportRect.width,
            height: viewportRect.height,
          },
        }),
        revision: draft.revision,
      });
    },
    [activeViewerDocumentId, draft, getPageRectContentPosition],
  );

  useEffect(() => {
    if (!draft || activeViewerDocumentId !== draft.viewerDocumentId) {
      // Persist the hidden scope so a previous document cannot flash its popup.
      // eslint-disable-next-line react-hooks/set-state-in-effect
      setScopedPosition(null);
    }
  }, [activeViewerDocumentId, draft]);

  const observedDocumentId =
    draft && activeViewerDocumentId === draft.viewerDocumentId
      ? draft.viewerDocumentId
      : null;
  const overlayRef = useViewerLayoutObservation({
    activeViewerDocumentId: observedDocumentId,
    getViewerLayoutElements,
    getViewerLayoutMutationTarget,
    onLayoutChange: recompute,
    subscribeToPdfViewportChanges,
  });

  const position =
    draft &&
    activeViewerDocumentId === draft.viewerDocumentId &&
    scopedPosition?.viewerDocumentId === draft.viewerDocumentId &&
    scopedPosition.revision === draft.revision
      ? scopedPosition.position
      : null;

  return { overlayRef, position };
}
