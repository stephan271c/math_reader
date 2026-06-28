import {
  backendDocumentIdForViewerId,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import { useWorkspaceStateStore } from "@/lib/workspace-state-store";
import type { ClearDocumentHighlightsTarget } from "./types";

export type ClosedViewerDocumentIdentity = {
  viewerDocumentId: string;
  backendDocumentId: string | null;
};

export function closedViewerDocumentIdentity({
  viewerDocumentId,
  viewerDocuments,
}: {
  viewerDocumentId: string;
  viewerDocuments: ViewerState["documents"];
}): ClosedViewerDocumentIdentity {
  return {
    viewerDocumentId,
    backendDocumentId: backendDocumentIdForViewerId(
      { documents: viewerDocuments },
      viewerDocumentId,
    ),
  };
}

interface CleanupClosedViewerDocumentOptions {
  clearAnnotationAutosaveState: (documentId: string) => void;
  clearDocumentHighlights: (target: ClearDocumentHighlightsTarget) => void;
  clearDocumentPageRestoreRuntime: (documentId: string) => void;
  identity: ClosedViewerDocumentIdentity;
  projectId: string;
  syncViewerStoreRefs: () => void;
}

export function cleanupClosedViewerDocument({
  clearAnnotationAutosaveState,
  clearDocumentHighlights,
  clearDocumentPageRestoreRuntime,
  identity,
  projectId,
  syncViewerStoreRefs,
}: CleanupClosedViewerDocumentOptions) {
  const { backendDocumentId, viewerDocumentId } = identity;
  clearDocumentHighlights({
    type: "viewer",
    viewerDocumentId,
  });
  clearAnnotationAutosaveState(viewerDocumentId);
  clearDocumentPageRestoreRuntime(viewerDocumentId);
  useWorkspaceStateStore.getState().cleanupClosedViewerDocument({
    projectId,
    viewerDocumentId,
    backendDocumentId,
  });
  syncViewerStoreRefs();
}
