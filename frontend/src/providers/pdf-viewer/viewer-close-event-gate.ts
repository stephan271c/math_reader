import type { NormalizedDocumentClose } from "./viewer-close-cleanup";

export interface ViewerCloseEventGate {
  beginManualClose: (identity: NormalizedDocumentClose) => void;
  cancelManualClose: (identity: NormalizedDocumentClose) => void;
  completeManualCloseFallback: (
    identity: NormalizedDocumentClose,
  ) => NormalizedDocumentClose | null;
  consumeAdapterClose: (input: {
    documentId: string;
    hasViewerDocument: boolean;
    isDocumentOpen: boolean;
    normalizeClose: () => NormalizedDocumentClose;
  }) => NormalizedDocumentClose | null;
  documentOpened: (documentId: string) => void;
}

export function createViewerCloseEventGate(): ViewerCloseEventGate {
  const pendingManualCloses = new Map<string, NormalizedDocumentClose>();
  const completedDocumentIds = new Set<string>();

  return {
    beginManualClose: (identity) => {
      pendingManualCloses.set(identity.viewerDocumentId, identity);
      completedDocumentIds.delete(identity.viewerDocumentId);
    },
    cancelManualClose: (identity) => {
      if (pendingManualCloses.get(identity.viewerDocumentId) === identity) {
        pendingManualCloses.delete(identity.viewerDocumentId);
      }
    },
    completeManualCloseFallback: (identity) => {
      if (pendingManualCloses.get(identity.viewerDocumentId) !== identity) {
        return null;
      }
      pendingManualCloses.delete(identity.viewerDocumentId);
      completedDocumentIds.add(identity.viewerDocumentId);
      return identity;
    },
    consumeAdapterClose: ({
      documentId,
      hasViewerDocument,
      isDocumentOpen,
      normalizeClose,
    }) => {
      const pendingManualClose = pendingManualCloses.get(documentId);
      if (!pendingManualClose) {
        if (
          completedDocumentIds.has(documentId) ||
          !hasViewerDocument ||
          isDocumentOpen
        ) {
          return null;
        }
      }

      const identity = pendingManualClose ?? normalizeClose();
      pendingManualCloses.delete(documentId);
      completedDocumentIds.add(documentId);
      return identity;
    },
    documentOpened: (documentId) => {
      pendingManualCloses.delete(documentId);
      completedDocumentIds.delete(documentId);
    },
  };
}
