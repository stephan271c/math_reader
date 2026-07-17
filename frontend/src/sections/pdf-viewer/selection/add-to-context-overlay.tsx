"use client";

import { Button } from "@/components/ui/button";
import {
  ADD_TO_CONTEXT_HEIGHT,
  ADD_TO_CONTEXT_WIDTH,
} from "@/lib/pdf/add-to-context-positioning";
import { usePdfViewerGeometry } from "@/sections/pdf-viewer/pdf-viewer-geometry-context";
import { usePdfViewerSelection } from "./pdf-viewer-selection-context";
import { useAddToContextPosition } from "./use-add-to-context-position";

export function AddToContextOverlay() {
  const { addDraftToContext, viewerSelectionDraft: draft } =
    usePdfViewerSelection();
  const geometry = usePdfViewerGeometry();
  const { overlayRef, position } = useAddToContextPosition({
    activeViewerDocumentId: geometry.activeViewerDocumentId,
    draft,
    getPageRectContentPosition: geometry.getPageRectContentPosition,
    getViewerLayoutElements: geometry.getViewerLayoutElements,
    getViewerLayoutMutationTarget: geometry.getViewerLayoutMutationTarget,
    subscribeToPdfViewportChanges: geometry.subscribeToPdfViewportChanges,
  });

  return (
    <div
      ref={overlayRef}
      className="pointer-events-none absolute inset-0 z-30"
      data-active-viewer-document-id={geometry.activeViewerDocumentId ?? ""}
      data-draft-viewer-document-id={draft?.viewerDocumentId ?? ""}
      data-testid="add-to-context-overlay"
    >
      {draft && position ? (
        draft.backendDocumentId ? (
          <Button
            type="button"
            aria-label="Add to context"
            className="pointer-events-auto absolute shadow-md"
            style={{
              height: ADD_TO_CONTEXT_HEIGHT,
              left: position.left,
              top: position.top,
              width: ADD_TO_CONTEXT_WIDTH,
            }}
            onPointerDown={(event) => {
              event.preventDefault();
              event.stopPropagation();
            }}
            onClick={() => addDraftToContext(draft.revision)}
          >
            Add to context
          </Button>
        ) : (
          <div
            role="status"
            className="absolute rounded-md border border-slate-200 bg-white px-3 py-2 text-xs text-slate-700 shadow-md"
            style={{
              left: position.left,
              minHeight: ADD_TO_CONTEXT_HEIGHT,
              top: position.top,
              width: ADD_TO_CONTEXT_WIDTH,
            }}
          >
            Sync this PDF to add context
          </div>
        )
      ) : null}
    </div>
  );
}
