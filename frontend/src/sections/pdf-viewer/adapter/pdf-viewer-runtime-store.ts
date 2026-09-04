import {
  applyViewerActiveDocument,
  applyViewerClosedDocument,
  applyViewerDocumentOrder,
  createLocalUploadViewerDocumentSnapshot,
  createViewerDocumentFromLoadSnapshot,
  createViewerState,
  upsertViewerDocument,
  type ViewerDocumentLoadSnapshot,
  type ViewerDocumentSnapshot,
  type ViewerDocumentSession,
  type ViewerState,
} from "@/lib/pdf/viewer-state";
import { isValidWorkspacePageNumber } from "@/lib/workspace/state-transitions";

export type PdfViewerRuntimeSnapshot = Readonly<{
  viewerState: ViewerState;
  currentPageByDocument: Readonly<Record<string, number>>;
}>;

export type PdfViewerManagerSnapshot = Readonly<{
  activeDocumentId: string | null;
  documentOrder: readonly string[];
  openDocuments: readonly ViewerDocumentLoadSnapshot[];
}>;

export type OpenLocalPreviewDocumentInput = Readonly<{
  viewerDocumentId: string;
  fileName: string;
}>;

export type PdfViewerRuntimeStore = {
  clearDocumentCurrentPage(documentId: string): void;
  closeDocument(documentId: string): void;
  getSnapshot(): PdfViewerRuntimeSnapshot;
  markLocalPreviewOpenFailed(
    viewerDocumentId: string,
    message: string,
    fallbackName?: string,
  ): boolean;
  openDocumentSnapshot(
    document: ViewerDocumentSession,
    documentIds: readonly string[],
  ): void;
  openLocalPreviewDocument(input: OpenLocalPreviewDocumentInput): void;
  reset(): void;
  setActiveDocument(documentId: string | null): void;
  setDocumentCurrentPage(documentId: string, pageNumber: number): void;
  setDocumentOrder(documentIds: readonly string[]): void;
  subscribe(listener: () => void): () => void;
  syncManagerSnapshot(snapshot: PdfViewerManagerSnapshot): void;
  upsertDocumentSnapshot(document: ViewerDocumentSession): void;
  upsertLoadSnapshot(document: ViewerDocumentLoadSnapshot): void;
};

function hasText(value: unknown): value is string {
  return typeof value === "string" && value.trim().length > 0;
}

function requireViewerDocumentId(documentId: string): string {
  if (!hasText(documentId)) {
    throw new Error("Viewer document ID is required.");
  }
  return documentId.trim();
}

function uniqueTextValues(values: readonly unknown[]): string[] {
  const result: string[] = [];
  const seen = new Set<string>();
  for (const value of values) {
    if (!hasText(value)) continue;
    const trimmed = value.trim();
    if (seen.has(trimmed)) continue;
    seen.add(trimmed);
    result.push(trimmed);
  }
  return result;
}

function sameTextValues(left: readonly string[], right: readonly string[]) {
  return (
    left.length === right.length &&
    left.every((value, index) => value === right[index])
  );
}

function sameViewerDocument(
  left: ViewerDocumentSnapshot | undefined,
  right: ViewerDocumentSnapshot | undefined,
): boolean {
  if (left === right) return true;
  if (!left || !right || left.source !== right.source) return false;
  if (
    left.id !== right.id ||
    left.name !== right.name ||
    left.status !== right.status ||
    left.error !== right.error
  ) {
    return false;
  }
  return true;
}

function sameViewerDocuments(
  left: ViewerState["documents"],
  right: ViewerState["documents"],
): boolean {
  const leftIds = Object.keys(left);
  const rightIds = Object.keys(right);
  return (
    leftIds.length === rightIds.length &&
    leftIds.every((documentId) =>
      sameViewerDocument(left[documentId], right[documentId]),
    )
  );
}

function sameViewerState(left: ViewerState, right: ViewerState): boolean {
  return (
    left === right ||
    (left.activeDocumentId === right.activeDocumentId &&
      sameTextValues(left.openDocumentIds, right.openDocumentIds) &&
      sameViewerDocuments(left.documents, right.documents))
  );
}

function sameCurrentPages(
  left: Readonly<Record<string, number>>,
  right: Readonly<Record<string, number>>,
): boolean {
  if (left === right) return true;
  const leftIds = Object.keys(left);
  const rightIds = Object.keys(right);
  return (
    leftIds.length === rightIds.length &&
    leftIds.every((documentId) => left[documentId] === right[documentId])
  );
}

function freezeViewerState(state: ViewerState): ViewerState {
  const documents: Record<string, ViewerDocumentSnapshot> = {};
  for (const [documentId, document] of Object.entries(state.documents)) {
    documents[documentId] = Object.freeze({ ...document });
  }

  return Object.freeze({
    activeDocumentId: state.activeDocumentId,
    documents: Object.freeze(documents),
    openDocumentIds: Object.freeze([...state.openDocumentIds]),
  });
}

function freezeCurrentPages(
  currentPageByDocument: Readonly<Record<string, number>>,
): Readonly<Record<string, number>> {
  return Object.freeze({ ...currentPageByDocument });
}

const EMPTY_VIEWER_STATE = freezeViewerState(createViewerState());
const EMPTY_CURRENT_PAGE_BY_DOCUMENT = freezeCurrentPages({});

export const EMPTY_PDF_VIEWER_RUNTIME_SNAPSHOT: PdfViewerRuntimeSnapshot =
  Object.freeze({
    viewerState: EMPTY_VIEWER_STATE,
    currentPageByDocument: EMPTY_CURRENT_PAGE_BY_DOCUMENT,
  });

export function getPdfViewerRuntimeServerSnapshot(): PdfViewerRuntimeSnapshot {
  return EMPTY_PDF_VIEWER_RUNTIME_SNAPSHOT;
}

function createInstalledSnapshot(
  previous: PdfViewerRuntimeSnapshot,
  viewerState: ViewerState,
  currentPageByDocument: Readonly<Record<string, number>>,
): PdfViewerRuntimeSnapshot {
  if (
    sameViewerState(viewerState, EMPTY_VIEWER_STATE) &&
    sameCurrentPages(currentPageByDocument, EMPTY_CURRENT_PAGE_BY_DOCUMENT)
  ) {
    return EMPTY_PDF_VIEWER_RUNTIME_SNAPSHOT;
  }
  return Object.freeze({
    viewerState:
      viewerState === previous.viewerState
        ? viewerState
        : freezeViewerState(viewerState),
    currentPageByDocument:
      currentPageByDocument === previous.currentPageByDocument
        ? currentPageByDocument
        : freezeCurrentPages(currentPageByDocument),
  });
}

export function createPdfViewerRuntimeStore(): PdfViewerRuntimeStore {
  let snapshot = EMPTY_PDF_VIEWER_RUNTIME_SNAPSHOT;
  const listeners = new Set<() => void>();

  const commit = (
    viewerState: ViewerState,
    currentPageByDocument: Readonly<Record<string, number>>,
  ): void => {
    if (
      sameViewerState(snapshot.viewerState, viewerState) &&
      sameCurrentPages(snapshot.currentPageByDocument, currentPageByDocument)
    ) {
      return;
    }
    snapshot = createInstalledSnapshot(
      snapshot,
      viewerState,
      currentPageByDocument,
    );
    [...listeners].forEach((listener) => listener());
  };

  const store: PdfViewerRuntimeStore = {
    clearDocumentCurrentPage: (documentId) => {
      const trimmedDocumentId = requireViewerDocumentId(documentId);
      if (!(trimmedDocumentId in snapshot.currentPageByDocument)) {
        return;
      }
      const nextPages = { ...snapshot.currentPageByDocument };
      delete nextPages[trimmedDocumentId];
      commit(snapshot.viewerState, nextPages);
    },
    closeDocument: (documentId) => {
      const trimmedDocumentId = requireViewerDocumentId(documentId);
      const currentPages = snapshot.currentPageByDocument;
      const nextPages = { ...currentPages };
      delete nextPages[trimmedDocumentId];
      commit(
        applyViewerClosedDocument(snapshot.viewerState, trimmedDocumentId),
        nextPages,
      );
    },
    getSnapshot: () => snapshot,
    markLocalPreviewOpenFailed: (viewerDocumentId, message, fallbackName) => {
      const trimmedViewerDocumentId = requireViewerDocumentId(viewerDocumentId);
      const currentDocument =
        snapshot.viewerState.documents[trimmedViewerDocumentId];
      if (!currentDocument) {
        return false;
      }
      commit(
        upsertViewerDocument(
          snapshot.viewerState,
          createLocalUploadViewerDocumentSnapshot({
            viewerId: trimmedViewerDocumentId,
            name: currentDocument.name ?? fallbackName,
            status: "error",
            error: message,
          }),
        ),
        snapshot.currentPageByDocument,
      );
      return true;
    },
    openDocumentSnapshot: (document, documentIds) => {
      const viewerDocumentId = requireViewerDocumentId(document.id);
      const viewerDocument =
        document.id === viewerDocumentId
          ? { ...document }
          : { ...document, id: viewerDocumentId };
      const openDocumentIds = uniqueTextValues(documentIds);
      if (!openDocumentIds.includes(viewerDocumentId)) {
        openDocumentIds.push(viewerDocumentId);
      }
      commit(
        applyViewerDocumentOrder(
          upsertViewerDocument(snapshot.viewerState, viewerDocument),
          openDocumentIds,
        ),
        snapshot.currentPageByDocument,
      );
    },
    openLocalPreviewDocument: ({ fileName, viewerDocumentId }) => {
      const trimmedViewerDocumentId = requireViewerDocumentId(viewerDocumentId);
      const documentIds = uniqueTextValues(
        snapshot.viewerState.openDocumentIds,
      );
      if (!documentIds.includes(trimmedViewerDocumentId)) {
        documentIds.push(trimmedViewerDocumentId);
      }
      commit(
        applyViewerActiveDocument(
          applyViewerDocumentOrder(
            upsertViewerDocument(
              snapshot.viewerState,
              createLocalUploadViewerDocumentSnapshot({
                viewerId: trimmedViewerDocumentId,
                name: fileName,
                status: "loading",
                error: null,
              }),
            ),
            documentIds,
          ),
          trimmedViewerDocumentId,
        ),
        snapshot.currentPageByDocument,
      );
    },
    reset: () => {
      commit(EMPTY_VIEWER_STATE, EMPTY_CURRENT_PAGE_BY_DOCUMENT);
    },
    setActiveDocument: (documentId) => {
      const activeDocumentId = hasText(documentId) ? documentId.trim() : null;
      commit(
        applyViewerActiveDocument(snapshot.viewerState, activeDocumentId),
        snapshot.currentPageByDocument,
      );
    },
    setDocumentCurrentPage: (documentId, pageNumber) => {
      const trimmedDocumentId = requireViewerDocumentId(documentId);
      if (
        !isValidWorkspacePageNumber(pageNumber) ||
        snapshot.currentPageByDocument[trimmedDocumentId] === pageNumber
      ) {
        return;
      }
      commit(snapshot.viewerState, {
        ...snapshot.currentPageByDocument,
        [trimmedDocumentId]: pageNumber,
      });
    },
    setDocumentOrder: (documentIds) => {
      commit(
        applyViewerDocumentOrder(
          snapshot.viewerState,
          uniqueTextValues(documentIds),
        ),
        snapshot.currentPageByDocument,
      );
    },
    subscribe: (listener) => {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
    syncManagerSnapshot: ({
      activeDocumentId,
      documentOrder,
      openDocuments,
    }) => {
      const currentDocuments = snapshot.viewerState.documents;
      let nextState = applyViewerDocumentOrder(
        createViewerState(),
        uniqueTextValues(documentOrder),
      );
      nextState = applyViewerActiveDocument(nextState, activeDocumentId);
      for (const document of openDocuments) {
        nextState = upsertViewerDocument(
          nextState,
          createViewerDocumentFromLoadSnapshot(
            document,
            currentDocuments[document.id],
          ),
        );
      }
      commit(nextState, snapshot.currentPageByDocument);
    },
    upsertDocumentSnapshot: (document) => {
      commit(
        upsertViewerDocument(snapshot.viewerState, { ...document }),
        snapshot.currentPageByDocument,
      );
    },
    upsertLoadSnapshot: (document) => {
      commit(
        upsertViewerDocument(
          snapshot.viewerState,
          createViewerDocumentFromLoadSnapshot(
            document,
            snapshot.viewerState.documents[document.id],
          ),
        ),
        snapshot.currentPageByDocument,
      );
    },
  };

  return store;
}
