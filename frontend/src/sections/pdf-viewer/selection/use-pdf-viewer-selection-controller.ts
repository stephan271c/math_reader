import type { RefObject } from "react";
import type { Dispatch, SetStateAction } from "react";

import type { PendingSelection } from "@/lib/chat-scope";
import type { ViewerState } from "@/lib/pdf-viewer-state";
import type { ClearPendingSelectionDocumentIdentity } from "@/providers/selection";
import type { PdfSelectionChange } from "@/sections/pdf-viewer/adapter/types";
import type { ClearDocumentHighlightsTarget } from "@/sections/pdf-viewer/pdf-viewer-facade-types";
import type { DrawableHighlightRegion } from "@/lib/pdf-highlights";
import { useSelectionResolution } from "./use-selection-resolution";

export function usePdfViewerSelectionController({
  apiUrl,
  clearDocumentHighlights,
  clearPendingSelectionForDocument,
  getViewerDocuments,
  highlightOpenDocumentRegions,
  localUploadBackendDocumentIdsRef,
  setPendingSelection,
  syncPendingSelectionRef,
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
  localUploadBackendDocumentIdsRef: RefObject<Record<string, string>>;
  setPendingSelection: Dispatch<SetStateAction<PendingSelection | null>>;
  syncPendingSelectionRef: RefObject<
    (change: PdfSelectionChange) => Promise<void>
  >;
  viewerState: ViewerState;
}) {
  const { syncPendingSelection } = useSelectionResolution({
    apiUrl,
    clearDocumentHighlights,
    clearPendingSelectionForDocument,
    getViewerDocuments,
    highlightOpenDocumentRegions,
    localUploadBackendDocumentIdsRef,
    setPendingSelection,
    viewerState,
  });

  syncPendingSelectionRef.current = syncPendingSelection;
}
