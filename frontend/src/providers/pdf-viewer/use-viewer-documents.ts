import { useCallback, useRef, useState, type RefObject } from "react";
import type { ScrollCapability } from "@embedpdf/plugin-scroll";

import {
  createLocalUploadViewerDocumentSnapshot,
  createViewerDocumentFromLoadSnapshot,
  createViewerState,
  upsertViewerDocument,
  type ViewerDocumentLoadSnapshot,
  type ViewerDocumentSession,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import { isValidWorkspacePageNumber } from "@/lib/workspace-state-store";
import {
  applyViewerActiveDocument,
  applyViewerClosedDocument,
  applyViewerDocumentOrder,
} from "./viewer-runtime-state";
import {
  isStalePageOneReport,
  stalePageOneReportGuardForRestoredPage,
  type StalePageOneReportGuard,
} from "./page-restore-state";

interface UseViewerDocumentsOptions {
  scrollRef: RefObject<ScrollCapability | null>;
}

export interface OpenLocalPreviewDocumentInput {
  viewerDocumentId: string;
  fileName: string;
  openDocumentIds: string[];
}

type PageRestoreRuntime = {
  pendingPageNumber: number | null;
  stalePageOneGuard: StalePageOneReportGuard | null;
  clearGuardTimeoutId: number | null;
};

function createPageRestoreRuntime(): PageRestoreRuntime {
  return {
    pendingPageNumber: null,
    stalePageOneGuard: null,
    clearGuardTimeoutId: null,
  };
}

function canArmPageOneGuard(): boolean {
  return typeof window !== "undefined";
}

function hasText(value: unknown): value is string {
  return typeof value === "string" && value.trim().length > 0;
}

function requireViewerDocumentId(documentId: string): string {
  if (!hasText(documentId)) {
    throw new Error("Viewer document ID is required.");
  }
  return documentId.trim();
}

function uniqueTextValues(values: unknown): string[] {
  if (!Array.isArray(values)) {
    return [];
  }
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

export function useViewerDocuments({ scrollRef }: UseViewerDocumentsOptions) {
  const [viewerState, setViewerState] = useState<ViewerState>(() =>
    createViewerState(),
  );
  const [currentPageByDocument, setCurrentPageByDocument] = useState<
    Record<string, number>
  >({});
  const viewerStateRef = useRef<ViewerState>(viewerState);
  const viewerDocumentsRef = useRef<ViewerState["documents"]>(
    viewerState.documents,
  );
  const pageRestoreByDocumentRef = useRef<Record<string, PageRestoreRuntime>>(
    {},
  );
  const currentPageByDocumentRef = useRef<Record<string, number>>(
    currentPageByDocument,
  );

  const commitViewerState = useCallback((next: ViewerState) => {
    viewerStateRef.current = next;
    viewerDocumentsRef.current = next.documents;
    setViewerState(next);
  }, []);

  const commitCurrentPageByDocument = useCallback(
    (next: Record<string, number>) => {
      currentPageByDocumentRef.current = next;
      setCurrentPageByDocument(next);
    },
    [],
  );

  const commitAdapterViewerState = useCallback(
    (next: ViewerState) => {
      commitViewerState(next);
    },
    [commitViewerState],
  );

  const setAdapterActiveDocument = useCallback(
    (documentId: string | null) => {
      const activeDocumentId = hasText(documentId) ? documentId.trim() : null;
      commitViewerState(
        applyViewerActiveDocument(viewerStateRef.current, activeDocumentId),
      );
    },
    [commitViewerState],
  );

  const openAdapterDocumentSnapshot = useCallback(
    (document: ViewerDocumentSession, documentIds: string[]) => {
      const viewerDocumentId = requireViewerDocumentId(document.id);
      const viewerDocument =
        document.id === viewerDocumentId
          ? document
          : { ...document, id: viewerDocumentId };
      const openDocumentIds = uniqueTextValues(documentIds);
      if (!openDocumentIds.includes(viewerDocumentId)) {
        openDocumentIds.push(viewerDocumentId);
      }
      commitViewerState(
        applyViewerDocumentOrder(
          upsertViewerDocument(viewerStateRef.current, viewerDocument),
          openDocumentIds,
        ),
      );
    },
    [commitViewerState],
  );

  const upsertAdapterDocumentSnapshot = useCallback(
    (document: ViewerDocumentSession) => {
      commitViewerState(upsertViewerDocument(viewerStateRef.current, document));
    },
    [commitViewerState],
  );

  const upsertAdapterLoadSnapshot = useCallback(
    (document: ViewerDocumentLoadSnapshot) => {
      commitViewerState(
        upsertViewerDocument(
          viewerStateRef.current,
          createViewerDocumentFromLoadSnapshot(
            document,
            viewerDocumentsRef.current[document.id],
          ),
        ),
      );
    },
    [commitViewerState],
  );

  const setDocumentCurrentPage = useCallback(
    (documentId: string, pageNumber: number) => {
      const trimmedDocumentId = requireViewerDocumentId(documentId);
      if (!isValidWorkspacePageNumber(pageNumber)) {
        return;
      }
      if (currentPageByDocumentRef.current[trimmedDocumentId] === pageNumber) {
        return;
      }
      commitCurrentPageByDocument({
        ...currentPageByDocumentRef.current,
        [trimmedDocumentId]: pageNumber,
      });
    },
    [commitCurrentPageByDocument],
  );

  const getPageRestoreRuntime = useCallback((documentId: string) => {
    let runtime = pageRestoreByDocumentRef.current[documentId];
    if (!runtime) {
      runtime = createPageRestoreRuntime();
      pageRestoreByDocumentRef.current[documentId] = runtime;
    }
    return runtime;
  }, []);

  const clearPageOneGuardTimeout = useCallback(
    (runtime: PageRestoreRuntime) => {
      const timeoutId = runtime.clearGuardTimeoutId;
      if (timeoutId !== null) {
        if (typeof window !== "undefined") {
          window.clearTimeout(timeoutId);
        }
        runtime.clearGuardTimeoutId = null;
      }
    },
    [],
  );

  const setStalePageOneGuard = useCallback(
    (
      documentId: string,
      runtime: PageRestoreRuntime,
      nextGuard: StalePageOneReportGuard | null,
    ) => {
      const previousGuard = runtime.stalePageOneGuard;
      runtime.stalePageOneGuard = nextGuard;
      if (!nextGuard || typeof window === "undefined") {
        clearPageOneGuardTimeout(runtime);
        return;
      }

      const timeoutAlreadyCoversGuard =
        runtime.clearGuardTimeoutId !== null &&
        previousGuard !== null &&
        previousGuard.restoredPageNumber === nextGuard.restoredPageNumber &&
        previousGuard.expiresAtMs === nextGuard.expiresAtMs;
      if (timeoutAlreadyCoversGuard) {
        return;
      }

      clearPageOneGuardTimeout(runtime);
      const timeoutId = window.setTimeout(
        () => {
          const currentRuntime = pageRestoreByDocumentRef.current[documentId];
          if (
            !currentRuntime ||
            currentRuntime.clearGuardTimeoutId !== timeoutId
          ) {
            return;
          }
          const currentGuard = currentRuntime.stalePageOneGuard;
          if (
            !currentGuard ||
            currentGuard.restoredPageNumber !== nextGuard.restoredPageNumber ||
            currentGuard.expiresAtMs !== nextGuard.expiresAtMs
          ) {
            return;
          }
          currentRuntime.stalePageOneGuard = null;
          currentRuntime.clearGuardTimeoutId = null;
        },
        Math.max(0, nextGuard.expiresAtMs - Date.now()),
      );
      runtime.clearGuardTimeoutId = timeoutId;
    },
    [clearPageOneGuardTimeout],
  );

  const rememberRestoredPageGuard = useCallback(
    (documentId: string, runtime: PageRestoreRuntime, pageNumber: number) => {
      setStalePageOneGuard(
        documentId,
        runtime,
        stalePageOneReportGuardForRestoredPage({
          armGuard: canArmPageOneGuard(),
          nowMs: Date.now(),
          pageNumber,
        }),
      );
    },
    [setStalePageOneGuard],
  );

  const scrollDocumentToPage = useCallback(
    (documentId: string, pageNumber: number): boolean => {
      if (!isValidWorkspacePageNumber(pageNumber)) {
        return false;
      }
      const scroll = scrollRef.current;
      if (!scroll) {
        return false;
      }
      try {
        scroll.forDocument(documentId).scrollToPage({
          pageNumber,
          behavior: "auto",
          alignX: 50,
          alignY: 0,
        });
        const runtime = getPageRestoreRuntime(documentId);
        runtime.pendingPageNumber = null;
        rememberRestoredPageGuard(documentId, runtime, pageNumber);
        setDocumentCurrentPage(documentId, pageNumber);
        return true;
      } catch {
        return false;
      }
    },
    [
      getPageRestoreRuntime,
      rememberRestoredPageGuard,
      scrollRef,
      setDocumentCurrentPage,
    ],
  );

  const restorePendingDocumentPage = useCallback(
    (documentId: string): boolean => {
      const runtime = pageRestoreByDocumentRef.current[documentId];
      const pageNumber = runtime ? runtime.pendingPageNumber : null;
      if (!isValidWorkspacePageNumber(pageNumber)) {
        return false;
      }
      if (!scrollDocumentToPage(documentId, pageNumber)) {
        return false;
      }
      return true;
    },
    [scrollDocumentToPage],
  );

  const restoreDocumentPage = useCallback(
    (documentId: string, pageNumber: number) => {
      if (!isValidWorkspacePageNumber(pageNumber)) {
        return;
      }
      const runtime = getPageRestoreRuntime(documentId);
      runtime.pendingPageNumber = pageNumber;
      setStalePageOneGuard(documentId, runtime, null);
      setDocumentCurrentPage(documentId, pageNumber);

      const attemptRestore = () => {
        restorePendingDocumentPage(documentId);
      };
      if (typeof window === "undefined") {
        queueMicrotask(attemptRestore);
        return;
      }
      window.requestAnimationFrame(attemptRestore);
    },
    [
      getPageRestoreRuntime,
      restorePendingDocumentPage,
      setDocumentCurrentPage,
      setStalePageOneGuard,
    ],
  );

  const handleDocumentPageChange = useCallback(
    (documentId: string, pageNumber: number) => {
      const existingRuntime = pageRestoreByDocumentRef.current[documentId];
      if (
        !existingRuntime &&
        !viewerStateRef.current.openDocumentIds.includes(documentId)
      ) {
        return;
      }
      const runtime = existingRuntime ?? getPageRestoreRuntime(documentId);
      const nowMs = Date.now();
      const pendingPageNumber = runtime.pendingPageNumber;
      if (pendingPageNumber !== null) {
        if (pendingPageNumber > 1 && pageNumber === 1) {
          restorePendingDocumentPage(documentId);
          return;
        }
        if (pendingPageNumber !== pageNumber) {
          return;
        }
        runtime.pendingPageNumber = null;
        rememberRestoredPageGuard(documentId, runtime, pageNumber);
        setDocumentCurrentPage(documentId, pageNumber);
        return;
      }

      if (
        isStalePageOneReport({
          guard: runtime.stalePageOneGuard,
          nowMs,
          pageNumber,
        })
      ) {
        return;
      }

      setStalePageOneGuard(documentId, runtime, null);
      setDocumentCurrentPage(documentId, pageNumber);
    },
    [
      getPageRestoreRuntime,
      rememberRestoredPageGuard,
      restorePendingDocumentPage,
      setDocumentCurrentPage,
      setStalePageOneGuard,
    ],
  );

  const seedDocumentCurrentPage = useCallback(
    (documentId: string | null | undefined) => {
      if (!documentId) {
        return;
      }
      const runtime = pageRestoreByDocumentRef.current[documentId];
      if (runtime) {
        const pendingTarget = runtime.pendingPageNumber;
        if (pendingTarget !== null) {
          restorePendingDocumentPage(documentId);
          setDocumentCurrentPage(documentId, pendingTarget);
          return;
        }

        const guard = runtime.stalePageOneGuard;
        if (guard) {
          if (Date.now() < guard.expiresAtMs) {
            setDocumentCurrentPage(documentId, guard.restoredPageNumber);
            return;
          }
          setStalePageOneGuard(documentId, runtime, null);
        }
      }
      const scroll = scrollRef.current;
      if (!scroll) {
        return;
      }
      try {
        const pageNumber = scroll.forDocument(documentId).getCurrentPage();
        setDocumentCurrentPage(documentId, pageNumber);
      } catch {
        // Scroll state may not exist until the drop-in viewer finishes layout.
      }
    },
    [
      restorePendingDocumentPage,
      scrollRef,
      setDocumentCurrentPage,
      setStalePageOneGuard,
    ],
  );

  const clearDocumentPageRestoreRuntime = useCallback(
    (documentId: string) => {
      const runtime = pageRestoreByDocumentRef.current[documentId];
      if (runtime) {
        clearPageOneGuardTimeout(runtime);
        delete pageRestoreByDocumentRef.current[documentId];
      }
    },
    [clearPageOneGuardTimeout],
  );

  const clearDocumentCurrentPage = useCallback(
    (documentId: string) => {
      const trimmedDocumentId = requireViewerDocumentId(documentId);
      clearDocumentPageRestoreRuntime(trimmedDocumentId);
      if (!(trimmedDocumentId in currentPageByDocumentRef.current)) {
        return;
      }
      const next = { ...currentPageByDocumentRef.current };
      delete next[trimmedDocumentId];
      commitCurrentPageByDocument(next);
    },
    [clearDocumentPageRestoreRuntime, commitCurrentPageByDocument],
  );

  const clearCurrentPages = useCallback(() => {
    commitCurrentPageByDocument({});
  }, [commitCurrentPageByDocument]);

  const removeClosedViewerDocument = useCallback(
    (viewerDocumentId: string) => {
      const trimmedViewerDocumentId = requireViewerDocumentId(viewerDocumentId);
      clearDocumentCurrentPage(trimmedViewerDocumentId);
      commitViewerState(
        applyViewerClosedDocument(
          viewerStateRef.current,
          trimmedViewerDocumentId,
        ),
      );
    },
    [clearDocumentCurrentPage, commitViewerState],
  );

  const openLocalPreviewDocument = useCallback(
    ({
      fileName,
      openDocumentIds,
      viewerDocumentId,
    }: OpenLocalPreviewDocumentInput) => {
      const trimmedViewerDocumentId = requireViewerDocumentId(viewerDocumentId);
      const documentIds = uniqueTextValues(openDocumentIds);
      if (!documentIds.includes(trimmedViewerDocumentId)) {
        documentIds.push(trimmedViewerDocumentId);
      }
      commitViewerState(
        applyViewerActiveDocument(
          applyViewerDocumentOrder(
            upsertViewerDocument(
              viewerStateRef.current,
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
      );
    },
    [commitViewerState],
  );

  const markLocalPreviewOpenFailed = useCallback(
    (
      viewerDocumentId: string,
      message: string,
      fallbackName: string | undefined,
    ) => {
      const trimmedViewerDocumentId = requireViewerDocumentId(viewerDocumentId);
      if (!viewerDocumentsRef.current[trimmedViewerDocumentId]) {
        return false;
      }
      commitViewerState(
        upsertViewerDocument(
          viewerStateRef.current,
          createLocalUploadViewerDocumentSnapshot({
            viewerId: trimmedViewerDocumentId,
            name:
              viewerDocumentsRef.current[trimmedViewerDocumentId]?.name ??
              fallbackName,
            status: "error",
            error: message,
          }),
        ),
      );
      return true;
    },
    [commitViewerState],
  );

  const adapterHasDocument = useCallback(
    (viewerDocumentId: string) =>
      hasText(viewerDocumentId) &&
      Boolean(viewerDocumentsRef.current[viewerDocumentId.trim()]),
    [],
  );

  const resetViewerRuntimeState = useCallback(() => {
    const emptyViewerState = createViewerState();
    for (const runtime of Object.values(pageRestoreByDocumentRef.current)) {
      clearPageOneGuardTimeout(runtime);
    }
    pageRestoreByDocumentRef.current = {};
    commitCurrentPageByDocument({});
    commitViewerState(emptyViewerState);
  }, [
    clearPageOneGuardTimeout,
    commitCurrentPageByDocument,
    commitViewerState,
  ]);

  return {
    adapterHasDocument,
    clearDocumentCurrentPage,
    clearDocumentPageRestoreRuntime,
    clearCurrentPages,
    currentPageByDocument,
    handleDocumentPageChange,
    markLocalPreviewOpenFailed,
    openLocalPreviewDocument,
    openAdapterDocumentSnapshot,
    removeClosedViewerDocument,
    commitAdapterViewerState,
    resetViewerDocuments: resetViewerRuntimeState,
    resetViewerRuntimeState,
    restoreDocumentPage,
    restorePendingDocumentPage,
    seedDocumentCurrentPage,
    setAdapterActiveDocument,
    setDocumentCurrentPage,
    upsertAdapterLoadSnapshot,
    upsertAdapterDocumentSnapshot,
    currentPageByDocumentRef,
    viewerDocumentsRef,
    viewerStateRef,
    viewerState,
  };
}
