import type { RefObject } from "react";

import type { ViewerState } from "@/lib/pdf-viewer-state";
import { useSelection } from "@/providers/selection";
import type { PdfSelectionChange } from "@/sections/pdf-viewer/adapter/types";
import type { ClearDocumentHighlightsTarget } from "@/sections/pdf-viewer/pdf-viewer-facade-types";
import type { ViewerDocumentIdentityResolver } from "@/sections/pdf-viewer/pdf-viewer-document-identity";
import type { DrawableHighlightRegion } from "@/lib/pdf-highlights";
import { usePendingSelectionDocumentCleanup } from "./use-pending-selection-document-cleanup";
import { useSelectionResolution } from "./use-selection-resolution";

export function usePdfViewerSelectionController({
  apiUrl,
  clearDocumentHighlights,
  getViewerDocuments,
  highlightOpenDocumentRegions,
  syncPendingSelectionRef,
  viewerIdentity,
  viewerState,
}: {
  apiUrl: string;
  clearDocumentHighlights: (target: ClearDocumentHighlightsTarget) => void;
  getViewerDocuments: () => ViewerState["documents"];
  highlightOpenDocumentRegions: (
    documentId: string,
    regions: DrawableHighlightRegion[],
  ) => void;
  syncPendingSelectionRef: RefObject<
    (change: PdfSelectionChange) => Promise<void>
  >;
  viewerIdentity: ViewerDocumentIdentityResolver;
  viewerState: ViewerState;
}) {
  const {
    clearPendingSelection,
    clearPendingSelectionForDocument,
    pendingSelection,
    setPendingSelection,
  } = useSelection();

  usePendingSelectionDocumentCleanup({
    clearPendingSelection,
    pendingSelection,
    viewerIdentity,
    viewerState,
  });

  const { syncPendingSelection } = useSelectionResolution({
    apiUrl,
    clearDocumentHighlights,
    clearPendingSelectionForDocument,
    getViewerDocuments,
    highlightOpenDocumentRegions,
    setPendingSelection,
    viewerIdentity,
    viewerState,
  });

  syncPendingSelectionRef.current = syncPendingSelection;
}
