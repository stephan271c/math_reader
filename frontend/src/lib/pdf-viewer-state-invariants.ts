import type {
  LocalViewerDocumentSession,
  UploadingLocalViewerDocumentSession,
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

function isUploadingLocalUploadDocument(
  document: LocalViewerDocumentSession,
): document is UploadingLocalViewerDocumentSession {
  return document.upload.status === "uploading";
}

export function requireCurrentLocalUploadAttempt(
  state: Pick<ViewerState, "documents">,
  viewerDocumentId: string,
  uploadAttemptId: string,
  transitionName: string,
): UploadingLocalViewerDocumentSession {
  const current = requireLocalUploadDocument(
    state,
    viewerDocumentId,
    transitionName,
  );
  if (isUploadingLocalUploadDocument(current)) {
    if (current.upload.attemptId !== uploadAttemptId) {
      throw new Error(
        `Viewer state invariant violated: ${transitionName} for document "${viewerDocumentId}" requires the current local upload attempt.`,
      );
    }
    return current;
  }

  throw new Error(
    `Viewer state invariant violated: ${transitionName} for document "${viewerDocumentId}" requires an uploading local upload session.`,
  );
}
