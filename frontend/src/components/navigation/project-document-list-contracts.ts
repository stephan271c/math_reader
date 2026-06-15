import type { DocumentRead } from "@/lib/backend-api";
import type {
  ViewerDocumentSnapshot,
  ViewerState,
} from "@/lib/pdf-viewer-state";

export function getLocalViewerDocuments(options: {
  projectDocuments: DocumentRead[];
  viewerState: ViewerState;
  resolveDocumentId: (viewerId: string) => string;
}): ViewerDocumentSnapshot[] {
  const projectDocumentIds = new Set(
    options.projectDocuments.map((document) => document.id),
  );

  return options.viewerState.openDocumentIds
    .map((documentId) => {
      const document = options.viewerState.documents[documentId];
      if (!document) {
        throw new Error(
          `Viewer state invariant violated: open document "${documentId}" has no document snapshot.`,
        );
      }
      return {
        document,
        resolvedDocumentId: options.resolveDocumentId(documentId),
      };
    })
    .filter(
      ({ resolvedDocumentId }) => !projectDocumentIds.has(resolvedDocumentId),
    )
    .map(({ document }) => document);
}
