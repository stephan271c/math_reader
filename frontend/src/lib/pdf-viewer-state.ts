export type ViewerDocumentStatus = "loading" | "loaded" | "error";

export interface ViewerDocumentSnapshot {
  id: string;
  name?: string;
  status: ViewerDocumentStatus;
  error: string | null;
  uploadStatus?: "uploading" | "synced" | "error";
  annotationSaveStatus?: "idle" | "saving" | "saved" | "error";
  annotationRevision?: number;
}

export interface ViewerState {
  openDocumentIds: string[];
  activeDocumentId: string | null;
  documents: Record<string, ViewerDocumentSnapshot>;
}

export function createViewerState(): ViewerState {
  return {
    openDocumentIds: [],
    activeDocumentId: null,
    documents: {},
  };
}

export function upsertViewerDocument(
  state: ViewerState,
  document: ViewerDocumentSnapshot,
): ViewerState {
  return {
    ...state,
    documents: {
      ...state.documents,
      [document.id]: document,
    },
  };
}

export function applyViewerDocumentOrder(
  state: ViewerState,
  openDocumentIds: string[],
): ViewerState {
  return {
    ...state,
    openDocumentIds: [...new Set(openDocumentIds)],
  };
}

export function applyViewerActiveDocument(
  state: ViewerState,
  activeDocumentId: string | null,
): ViewerState {
  return {
    ...state,
    activeDocumentId,
  };
}

export function applyViewerClosedDocument(
  state: ViewerState,
  documentId: string,
): ViewerState {
  const nextDocuments = { ...state.documents };
  delete nextDocuments[documentId];

  const nextOpenIds = state.openDocumentIds.filter((id) => id !== documentId);
  return {
    openDocumentIds: nextOpenIds,
    activeDocumentId:
      state.activeDocumentId === documentId ? null : state.activeDocumentId,
    documents: nextDocuments,
  };
}

export function viewerDocumentIdMatches(
  leftDocumentId: string,
  rightDocumentId: string,
  resolvedDocumentIds: ReadonlyMap<string, string>,
): boolean {
  return (
    leftDocumentId === rightDocumentId ||
    resolvedDocumentIds.get(leftDocumentId) === rightDocumentId ||
    resolvedDocumentIds.get(rightDocumentId) === leftDocumentId
  );
}

export function matchingViewerDocumentIds(
  documentId: string,
  candidateDocumentIds: Iterable<string>,
  resolvedDocumentIds: ReadonlyMap<string, string>,
): string[] {
  const matches: string[] = [];
  for (const candidateDocumentId of candidateDocumentIds) {
    if (
      viewerDocumentIdMatches(
        candidateDocumentId,
        documentId,
        resolvedDocumentIds,
      )
    ) {
      matches.push(candidateDocumentId);
    }
  }
  return [...new Set(matches)];
}

export function hasOpenViewerDocument(
  openDocumentIds: string[],
  documentId: string,
  resolvedDocumentIds: ReadonlyMap<string, string>,
): boolean {
  return openDocumentIds.some((openDocumentId) =>
    viewerDocumentIdMatches(openDocumentId, documentId, resolvedDocumentIds),
  );
}
