import { useSearchParams } from "next/navigation";
import { useState } from "react";

import type { DocumentRead } from "@/lib/backend-api";
import type { ViewerState } from "@/lib/pdf-viewer-state";
import { useWorkspaceStateStore } from "@/lib/workspace-state-store";
import type { ViewerDocumentIdentityResolver } from "@/sections/pdf-viewer/pdf-viewer-document-identity";
import type { OpenDocumentOptions } from "@/sections/pdf-viewer/pdf-viewer-facade-types";
import { useProjectDocumentHydration } from "./use-project-document-hydration";
import { useSelectedDocumentIdsSync } from "./use-selected-document-ids-sync";
import { useWorkspacePersistence } from "./use-workspace-persistence";

interface UsePdfWorkspaceSyncOptions {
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
}

export function usePdfWorkspaceSync({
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
}: UsePdfWorkspaceSyncOptions) {
  const searchParams = useSearchParams();
  const [hydratedScopeKey, setHydratedScopeKey] = useState<string | null>(null);
  const isWorkspaceHydrated = hydratedScopeKey === hydrationScopeKey;
  const hasDocumentIdsQuery = searchParams.has("documentIds");
  const persistedWorkspace = useWorkspaceStateStore((state) =>
    projectId ? state.projects[projectId] : undefined,
  );

  useProjectDocumentHydration({
    activateDocument,
    hasDocumentIdsQuery,
    hydratedScopeKey,
    hydrationScopeKey,
    isReady,
    markHydrated: setHydratedScopeKey,
    openDocument,
    persistedWorkspace,
    projectDocuments,
    projectDocumentsLoaded,
    projectId,
    selectedDocumentIds,
  });

  useWorkspacePersistence({
    currentPageByDocument,
    isWorkspaceHydrated,
    projectDocuments,
    projectId,
    viewerIdentity,
    viewerState,
  });

  useSelectedDocumentIdsSync({
    isWorkspaceHydrated,
    selectedDocumentIds,
    setSelectedDocumentIds,
    viewerIdentity,
    viewerState,
  });
}
