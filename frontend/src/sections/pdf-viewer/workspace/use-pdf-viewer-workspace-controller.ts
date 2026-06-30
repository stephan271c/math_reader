import type { DocumentRead } from "@/lib/backend-api";
import type { ViewerState } from "@/lib/pdf-viewer-state";
import type { PendingSelection } from "@/lib/chat-scope";
import { usePendingSelectionDocumentCleanup } from "../selection/use-pending-selection-document-cleanup";
import type { OpenDocumentOptions } from "../pdf-viewer-facade-types";
import { usePdfWorkspaceSync } from "./use-pdf-workspace-sync";

export function usePdfViewerWorkspaceController({
  activateDocument,
  clearPendingSelection,
  currentPageByDocument,
  hydrationScopeKey,
  isReady,
  localUploadBackendDocumentIds,
  openDocument,
  pendingSelection,
  projectDocuments,
  projectDocumentsLoaded,
  projectId,
  selectedDocumentIds,
  setSelectedDocumentIds,
  viewerState,
}: {
  activateDocument: (documentId: string) => void;
  clearPendingSelection: () => void;
  currentPageByDocument: Record<string, number>;
  hydrationScopeKey: string;
  isReady: boolean;
  localUploadBackendDocumentIds: Record<string, string>;
  openDocument: (
    document: DocumentRead,
    options?: OpenDocumentOptions,
  ) => Promise<void>;
  pendingSelection: PendingSelection | null;
  projectDocuments: DocumentRead[];
  projectDocumentsLoaded: boolean;
  projectId: string;
  selectedDocumentIds: string[];
  setSelectedDocumentIds: (documentIds: string[]) => void;
  viewerState: ViewerState;
}) {
  usePdfWorkspaceSync({
    activateDocument,
    currentPageByDocument,
    hydrationScopeKey,
    isReady,
    localUploadBackendDocumentIds,
    openDocument,
    projectDocuments,
    projectDocumentsLoaded,
    projectId,
    selectedDocumentIds,
    setSelectedDocumentIds,
    viewerState,
  });

  usePendingSelectionDocumentCleanup({
    clearPendingSelection,
    localUploadBackendDocumentIds,
    pendingSelection,
    viewerState,
  });
}
