import type {
  LocalViewerDocumentSession,
  ViewerState,
} from "@/lib/pdf-viewer-state";

export function requireLocalUploadDocument(
  state: Pick<ViewerState, "documents">,
  viewerDocumentId: string,
  transitionName: string,
): LocalViewerDocumentSession {
  const current = state.documents[viewerDocumentId];
  if (!current) {
    throw new Error(
      `Viewer state invariant violated: ${transitionName} for document "${viewerDocumentId}" requires an existing local upload session.`,
    );
  }
  if (current.source !== "local-upload") {
    throw new Error(
      `Viewer state invariant violated: ${transitionName} for document "${viewerDocumentId}" requires a local upload session.`,
    );
  }
  return current;
}
