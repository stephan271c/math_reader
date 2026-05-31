import { useEffect, type RefObject } from "react";

import type { DocumentRead } from "@/lib/backend-api";

interface UseProjectDocumentHydrationOptions {
  hydratedProjectRef: RefObject<string | null>;
  isReady: boolean;
  openDocument: (document: DocumentRead) => Promise<void>;
  projectDocuments: DocumentRead[];
  projectId: string;
  selectedDocumentIds: string[];
}

export function useProjectDocumentHydration({
  hydratedProjectRef,
  isReady,
  openDocument,
  projectDocuments,
  projectId,
  selectedDocumentIds,
}: UseProjectDocumentHydrationOptions) {
  useEffect(() => {
    if (!isReady || hydratedProjectRef.current === projectId) {
      return;
    }
    if (!selectedDocumentIds.length) {
      hydratedProjectRef.current = projectId;
      return;
    }

    const bootstrapDocuments = projectDocuments.filter((document) =>
      selectedDocumentIds.includes(document.id),
    );
    if (!bootstrapDocuments.length) {
      return;
    }

    hydratedProjectRef.current = projectId;
    void (async () => {
      for (const document of bootstrapDocuments) {
        // Hydrate URL-selected documents back into viewer tabs on initial load.
        await openDocument(document);
      }
    })();
  }, [
    hydratedProjectRef,
    isReady,
    openDocument,
    projectDocuments,
    projectId,
    selectedDocumentIds,
  ]);
}
