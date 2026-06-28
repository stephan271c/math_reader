import { useEffect, useRef, type RefObject } from "react";

import type { DocumentRead } from "@/lib/backend-api";
import {
  filterProjectWorkspaceDocuments,
  type PersistedProjectWorkspaceState,
} from "@/lib/workspace-state-store";
import type { OpenDocumentOptions } from "./types";

interface UseProjectDocumentHydrationOptions {
  activateDocument: (documentId: string) => void;
  hasDocumentIdsQuery: boolean;
  hydratedProjectRef: RefObject<string | null>;
  getAdapterGeneration: () => number;
  isAdapterGenerationCurrent: (generation: number) => boolean;
  isReady: boolean;
  openDocument: (
    document: DocumentRead,
    options?: OpenDocumentOptions,
  ) => Promise<void>;
  persistedWorkspace: PersistedProjectWorkspaceState | undefined;
  projectDocuments: DocumentRead[];
  projectDocumentsLoaded: boolean;
  projectId: string;
  restoreDocumentPage: (documentId: string, pageNumber: number) => void;
  selectedDocumentIds: string[];
}

export function useProjectDocumentHydration({
  activateDocument,
  hasDocumentIdsQuery,
  hydratedProjectRef,
  getAdapterGeneration,
  isAdapterGenerationCurrent,
  isReady,
  openDocument,
  persistedWorkspace,
  projectDocuments,
  projectDocumentsLoaded,
  projectId,
  restoreDocumentPage,
  selectedDocumentIds,
}: UseProjectDocumentHydrationOptions) {
  const hydratingProjectRef = useRef<string | null>(null);

  useEffect(() => {
    if (
      !isReady ||
      !projectDocumentsLoaded ||
      hydratedProjectRef.current === projectId ||
      hydratingProjectRef.current === projectId
    ) {
      return;
    }

    const generation = getAdapterGeneration();
    let cancelled = false;
    const validWorkspace = filterProjectWorkspaceDocuments(
      persistedWorkspace,
      projectDocuments.map((document) => document.id),
    );
    const documentIdsToOpen = hasDocumentIdsQuery
      ? selectedDocumentIds
      : validWorkspace.openDocumentIds;

    if (!documentIdsToOpen.length) {
      hydratedProjectRef.current = projectId;
      return;
    }

    const documentsById = new Map(
      projectDocuments.map((document) => [document.id, document]),
    );
    const bootstrapDocuments = documentIdsToOpen
      .map((documentId) => documentsById.get(documentId))
      .filter((document): document is DocumentRead => Boolean(document));
    if (!bootstrapDocuments.length) {
      hydratedProjectRef.current = projectId;
      return;
    }

    hydratingProjectRef.current = projectId;
    void (async () => {
      try {
        for (const document of bootstrapDocuments) {
          if (cancelled || !isAdapterGenerationCurrent(generation)) {
            return;
          }
          const pageNumber = hasDocumentIdsQuery
            ? undefined
            : validWorkspace.pageByDocumentId[document.id];
          if (pageNumber) {
            restoreDocumentPage(document.id, pageNumber);
          }
          // Hydrate selected documents back into viewer tabs on initial load.
          await openDocument(
            document,
            hasDocumentIdsQuery
              ? undefined
              : ({ autoActivate: false } satisfies OpenDocumentOptions),
          );
        }

        if (
          !cancelled &&
          isAdapterGenerationCurrent(generation) &&
          !hasDocumentIdsQuery &&
          validWorkspace.activeDocumentId
        ) {
          activateDocument(validWorkspace.activeDocumentId);
        }
      } finally {
        if (!cancelled && isAdapterGenerationCurrent(generation)) {
          hydratedProjectRef.current = projectId;
          hydratingProjectRef.current = null;
        }
      }
    })();

    return () => {
      cancelled = true;
      if (hydratingProjectRef.current === projectId) {
        hydratingProjectRef.current = null;
      }
    };
  }, [
    activateDocument,
    getAdapterGeneration,
    hasDocumentIdsQuery,
    hydratedProjectRef,
    isAdapterGenerationCurrent,
    isReady,
    openDocument,
    persistedWorkspace,
    projectDocuments,
    projectDocumentsLoaded,
    projectId,
    restoreDocumentPage,
    selectedDocumentIds,
  ]);
}
