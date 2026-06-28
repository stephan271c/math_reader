import {
  backendDocumentIdForViewerId,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import { useWorkspaceStateStore } from "@/lib/workspace-state-store";
import type { ClearDocumentHighlightsTarget } from "./types";

export type ClosedViewerDocumentCleanupVersions = Map<string, number>;

interface CleanupClosedViewerDocumentOptions {
  clearAnnotationAutosaveState: (documentId: string) => void;
  clearDocumentHighlights: (target: ClearDocumentHighlightsTarget) => void;
  clearDocumentPageRestoreRuntime: (documentId: string) => void;
  projectId: string;
  syncViewerStoreRefs: () => void;
  viewerDocumentId: string;
  viewerDocuments: ViewerState["documents"];
}

export function cleanupClosedViewerDocument({
  clearAnnotationAutosaveState,
  clearDocumentHighlights,
  clearDocumentPageRestoreRuntime,
  projectId,
  syncViewerStoreRefs,
  viewerDocumentId,
  viewerDocuments,
}: CleanupClosedViewerDocumentOptions) {
  const backendDocumentId = backendDocumentIdForViewerId(
    { documents: viewerDocuments },
    viewerDocumentId,
  );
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

export function closedViewerDocumentCleanupVersion(
  cleanupVersions: ClosedViewerDocumentCleanupVersions,
  viewerDocumentId: string,
): number {
  return cleanupVersions.get(viewerDocumentId) ?? 0;
}

export function recordClosedViewerDocumentCleanup(
  cleanupVersions: ClosedViewerDocumentCleanupVersions,
  viewerDocumentId: string,
): void {
  cleanupVersions.set(
    viewerDocumentId,
    closedViewerDocumentCleanupVersion(cleanupVersions, viewerDocumentId) + 1,
  );
}
