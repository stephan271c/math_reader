import {
  backendDocumentIdForViewerId,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import type { ClearDocumentHighlightsTarget } from "./types";

export type NormalizedDocumentClose = {
  viewerDocumentId: string;
  backendDocumentId: string | null;
};

export function normalizedDocumentClose({
  localUploadBackendDocumentIds = {},
  viewerDocumentId,
  viewerDocuments,
}: {
  localUploadBackendDocumentIds?: Record<string, string>;
  viewerDocumentId: string;
  viewerDocuments: ViewerState["documents"];
}): NormalizedDocumentClose {
  return {
    viewerDocumentId,
    backendDocumentId: backendDocumentIdForViewerId(
      { documents: viewerDocuments },
      viewerDocumentId,
      { localUploadBackendDocumentIds },
    ),
  };
}

interface ViewerCloseCleanupOptions {
  cancelPendingSelectionRequestForDocument: (
    identity: NormalizedDocumentClose,
  ) => void;
  clearAnnotationAutosaveState: (documentId: string) => void;
  clearDocumentHighlights: (target: ClearDocumentHighlightsTarget) => void;
  clearDocumentPageRestoreRuntime: (documentId: string) => void;
  clearLocalUploadForDocument: (identity: NormalizedDocumentClose) => void;
  clearPendingSelectionForDocument: (identity: NormalizedDocumentClose) => void;
  identity: NormalizedDocumentClose;
  removeClosedViewerDocument: (documentId: string) => void;
}

export function runViewerCloseCleanup({
  cancelPendingSelectionRequestForDocument,
  clearAnnotationAutosaveState,
  clearDocumentHighlights,
  clearDocumentPageRestoreRuntime,
  clearLocalUploadForDocument,
  clearPendingSelectionForDocument,
  identity,
  removeClosedViewerDocument,
}: ViewerCloseCleanupOptions) {
  const { viewerDocumentId } = identity;
  clearDocumentHighlights({
    type: "viewer",
    viewerDocumentId,
  });
  clearAnnotationAutosaveState(viewerDocumentId);
  clearDocumentPageRestoreRuntime(viewerDocumentId);
  clearPendingSelectionForDocument(identity);
  cancelPendingSelectionRequestForDocument(identity);
  clearLocalUploadForDocument(identity);
  removeClosedViewerDocument(viewerDocumentId);
}
