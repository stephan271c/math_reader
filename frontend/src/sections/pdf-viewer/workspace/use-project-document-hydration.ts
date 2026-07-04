import { useEffect, useRef } from "react";

import type { DocumentRead } from "@/lib/backend-api";
import {
  filterProjectWorkspaceDocuments,
  type PersistedProjectWorkspaceState,
} from "@/lib/workspace-state-store";
import type { OpenDocumentOptions } from "@/sections/pdf-viewer/pdf-viewer-facade-types";

interface UseProjectDocumentHydrationOptions {
  activateDocument: (documentId: string) => void;
  closeDocument: (documentId: string) => Promise<void>;
  hasDocumentIdsQuery: boolean;
  hydratedScopeKey: string | null;
  hydrationScopeKey: string;
  isReady: boolean;
  markHydrated: (scopeKey: string) => void;
  openDocument: (
    document: DocumentRead,
    options?: OpenDocumentOptions,
  ) => Promise<void>;
  persistedWorkspace: PersistedProjectWorkspaceState | undefined;
  projectDocuments: DocumentRead[];
  projectDocumentsLoaded: boolean;
  projectId: string;
  reconcileOpenDocuments: boolean;
  selectedDocumentIds: string[];
  viewerIdentity: {
    backendDocumentIdForViewerId: (viewerDocumentId: string) => string | null;
    openViewerDocumentIdForBackendId: (backendDocumentId: string) => string | null;
  };
  viewerState: {
    openDocumentIds: string[];
  };
}

export function useProjectDocumentHydration({
  activateDocument,
  closeDocument,
  hasDocumentIdsQuery,
  hydratedScopeKey,
  hydrationScopeKey,
  isReady,
  markHydrated,
  openDocument,
  persistedWorkspace,
  projectDocuments,
  projectDocumentsLoaded,
  projectId,
  reconcileOpenDocuments,
  selectedDocumentIds,
  viewerIdentity,
  viewerState,
}: UseProjectDocumentHydrationOptions) {
  const hydratingProjectRef = useRef<string | null>(null);

  useEffect(() => {
    if (
      !isReady ||
      !projectDocumentsLoaded ||
      hydratedScopeKey === hydrationScopeKey ||
      hydratingProjectRef.current === hydrationScopeKey
    ) {
      return;
    }

    let cancelled = false;
    const validWorkspace = filterProjectWorkspaceDocuments(
      persistedWorkspace,
      projectDocuments.map((document) => document.id),
    );
    const documentIdsToOpen = hasDocumentIdsQuery
      ? selectedDocumentIds
      : validWorkspace.openDocumentIds;

    const documentsById = new Map(
      projectDocuments.map((document) => [document.id, document]),
    );
    const bootstrapDocuments = documentIdsToOpen
      .map((documentId) => documentsById.get(documentId))
      .filter((document): document is DocumentRead => Boolean(document));
    if (
      !reconcileOpenDocuments &&
      (documentIdsToOpen.length === 0 || bootstrapDocuments.length === 0)
    ) {
      markHydrated(hydrationScopeKey);
      return;
    }

    hydratingProjectRef.current = hydrationScopeKey;
    void (async () => {
      try {
        const targetDocumentIdSet = new Set(documentIdsToOpen);
        if (reconcileOpenDocuments) {
          for (const viewerDocumentId of viewerState.openDocumentIds) {
            if (cancelled) {
              return;
            }
            const backendDocumentId =
              viewerIdentity.backendDocumentIdForViewerId(viewerDocumentId);
            if (
              !backendDocumentId ||
              !targetDocumentIdSet.has(backendDocumentId)
            ) {
              await closeDocument(viewerDocumentId);
            }
          }
        }

        for (const document of bootstrapDocuments) {
          if (cancelled) {
            return;
          }
          const pageNumber = hasDocumentIdsQuery
            ? undefined
            : validWorkspace.pageByDocumentId[document.id];
          const openOptions = hasDocumentIdsQuery
            ? undefined
            : ({
                autoActivate: false,
                ...(pageNumber ? { initialPageNumber: pageNumber } : {}),
              } satisfies OpenDocumentOptions);
          // Hydrate selected documents back into viewer tabs on initial load.
          await openDocument(document, openOptions);
        }

        if (
          !cancelled &&
          !hasDocumentIdsQuery &&
          validWorkspace.activeDocumentId
        ) {
          activateDocument(
            viewerIdentity.openViewerDocumentIdForBackendId(
              validWorkspace.activeDocumentId,
            ) ?? validWorkspace.activeDocumentId,
          );
        }
      } finally {
        if (!cancelled) {
          markHydrated(hydrationScopeKey);
          hydratingProjectRef.current = null;
        }
      }
    })();

    return () => {
      cancelled = true;
      if (hydratingProjectRef.current === hydrationScopeKey) {
        hydratingProjectRef.current = null;
      }
    };
  }, [
    activateDocument,
    closeDocument,
    hasDocumentIdsQuery,
    hydratedScopeKey,
    hydrationScopeKey,
    isReady,
    markHydrated,
    openDocument,
    persistedWorkspace,
    projectDocuments,
    projectDocumentsLoaded,
    projectId,
    reconcileOpenDocuments,
    selectedDocumentIds,
    viewerIdentity,
    viewerState.openDocumentIds,
  ]);
}
