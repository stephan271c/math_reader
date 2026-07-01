import type { RefObject } from "react";
import type { Dispatch, SetStateAction } from "react";

import type { PendingSelection } from "@/lib/chat-scope";
import type { ViewerState } from "@/lib/pdf-viewer-state";
import type { ClearPendingSelectionDocumentIdentity } from "@/providers/selection";
import type { PdfSelectionChange } from "@/sections/pdf-viewer/adapter/types";
import type { ClearDocumentHighlightsTarget } from "@/sections/pdf-viewer/pdf-viewer-facade-types";
import type { ViewerDocumentIdentityResolver } from "@/sections/pdf-viewer/pdf-viewer-document-identity";
import type { DrawableHighlightRegion } from "@/lib/pdf-highlights";
import { useSelectionResolution } from "./use-selection-resolution";

export function usePdfViewerSelectionController({
  apiUrl,
  clearDocumentHighlights,
  clearPendingSelectionForDocument,
  getViewerDocuments,
  highlightOpenDocumentRegions,
  setPendingSelection,
  syncPendingSelectionRef,
  viewerIdentity,
  viewerState,
}: {
  apiUrl: string;
  clearDocumentHighlights: (target: ClearDocumentHighlightsTarget) => void;
  clearPendingSelectionForDocument: (
    identity: ClearPendingSelectionDocumentIdentity,
  ) => void;
  getViewerDocuments: () => ViewerState["documents"];
  highlightOpenDocumentRegions: (
    documentId: string,
    regions: DrawableHighlightRegion[],
  ) => void;
  setPendingSelection: Dispatch<SetStateAction<PendingSelection | null>>;
  syncPendingSelectionRef: RefObject<
    (change: PdfSelectionChange) => Promise<void>
  >;
  viewerIdentity: ViewerDocumentIdentityResolver;
  viewerState: ViewerState;
}) {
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
