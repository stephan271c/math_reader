import type { DocumentRead } from "@/lib/backend-api";
import type { ViewerState } from "@/lib/pdf-viewer-state";
import type { ViewerDocumentIdentityResolver } from "@/sections/pdf-viewer/pdf-viewer-document-identity";
import type { OpenDocumentOptions } from "../pdf-viewer-facade-types";
import { usePdfWorkspaceSync } from "./use-pdf-workspace-sync";

export function usePdfViewerWorkspaceController({
  activateDocument,
  currentPageByDocument,
  hydrationScopeKey,
  isReady,
  openDocument,
  projectDocuments,
  projectDocumentsLoaded,
  projectId,
  selectedDocumentIds,
  setSelectedDocumentIds,
  viewerIdentity,
  viewerState,
}: {
  activateDocument: (documentId: string) => void;
  currentPageByDocument: Record<string, number>;
  hydrationScopeKey: string;
  isReady: boolean;
  openDocument: (
    document: DocumentRead,
    options?: OpenDocumentOptions,
  ) => Promise<void>;
  projectDocuments: DocumentRead[];
  projectDocumentsLoaded: boolean;
  projectId: string;
  selectedDocumentIds: string[];
  setSelectedDocumentIds: (documentIds: string[]) => void;
  viewerIdentity: ViewerDocumentIdentityResolver;
  viewerState: ViewerState;
}) {
  usePdfWorkspaceSync({
    activateDocument,
    currentPageByDocument,
    hydrationScopeKey,
    isReady,
    openDocument,
    projectDocuments,
    projectDocumentsLoaded,
    projectId,
    selectedDocumentIds,
    setSelectedDocumentIds,
    viewerIdentity,
    viewerState,
  });
}
