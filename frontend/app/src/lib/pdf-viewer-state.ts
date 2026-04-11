export type ViewerDocumentStatus = "loading" | "loaded" | "error";

export interface ViewerDocumentSnapshot {
  id: string;
  name?: string;
  status: ViewerDocumentStatus;
  error: string | null;
  uploadStatus?: "uploading" | "synced" | "error";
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
