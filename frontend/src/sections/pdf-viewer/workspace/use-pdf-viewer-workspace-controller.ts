import type { DocumentRead } from "@/lib/backend-api";
import type { ChatThreadWorkspaceStateForApi } from "@/lib/chat-api";
import type { ViewerState } from "@/lib/pdf-viewer-state";
import type { ViewerDocumentIdentityResolver } from "@/sections/pdf-viewer/pdf-viewer-document-identity";
import type { OpenDocumentOptions } from "../pdf-viewer-facade-types";
import { usePdfWorkspaceSync } from "./use-pdf-workspace-sync";

export function usePdfViewerWorkspaceController({
  activateDocument,
  apiUrl,
  closeDocument,
  currentPageByDocument,
  hasDocumentIdsQuery,
  hydrationScopeKey,
  isReady,
  openDocument,
  projectDocuments,
  projectDocumentsReadyForWorkspaceSync,
  projectId,
  selectedDocumentIds,
  setSelectedDocumentIds,
  threadId,
  threadWorkspace,
  threadWorkspaceLoaded,
  viewerIdentity,
  viewerState,
}: {
  activateDocument: (documentId: string) => void;
  apiUrl: string;
  closeDocument: (documentId: string) => Promise<void>;
  currentPageByDocument: Record<string, number>;
  hasDocumentIdsQuery: boolean;
  hydrationScopeKey: string;
  isReady: boolean;
  openDocument: (
    document: DocumentRead,
    options?: OpenDocumentOptions,
  ) => Promise<void>;
  projectDocuments: DocumentRead[];
  projectDocumentsReadyForWorkspaceSync: boolean;
  projectId: string;
  selectedDocumentIds: string[];
  setSelectedDocumentIds: (documentIds: string[]) => void;
  threadId: string | null;
  threadWorkspace: ChatThreadWorkspaceStateForApi | null;
  threadWorkspaceLoaded: boolean;
  viewerIdentity: ViewerDocumentIdentityResolver;
  viewerState: ViewerState;
}) {
  usePdfWorkspaceSync({
    activateDocument,
    apiUrl,
    closeDocument,
    currentPageByDocument,
    hasDocumentIdsQuery,
    hydrationScopeKey,
    isReady,
    openDocument,
    projectDocuments,
    projectDocumentsReadyForWorkspaceSync,
    projectId,
    selectedDocumentIds,
    setSelectedDocumentIds,
    threadId,
    threadWorkspace,
    threadWorkspaceLoaded,
    viewerIdentity,
    viewerState,
  });
}
