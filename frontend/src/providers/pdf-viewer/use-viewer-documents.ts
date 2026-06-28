import { useCallback, useRef, type RefObject } from "react";
import type { ScrollCapability } from "@embedpdf/plugin-scroll";

import { createViewerState, type ViewerState } from "@/lib/pdf-viewer-state";
import {
  isValidWorkspacePageNumber,
  useWorkspaceStateStore,
} from "@/lib/workspace-state-store";
import {
  clearPageOneGuardIfCurrent,
  createPageRestoreState,
  pageRestoreStateAfterReportedPage,
  pendingPageRestoreTarget,
  rememberPageRestoreTarget,
  rememberSuccessfulPageRestore,
  restoredPageGuardTarget,
  shouldRetryPageRestoreAfterReport,
  shouldStoreReportedPage,
  type PageRestoreState,
} from "./page-restore-state";

interface UseViewerDocumentsOptions {
  scrollRef: RefObject<ScrollCapability | null>;
}

type PageRestoreRuntime = {
  state: PageRestoreState;
  clearGuardTimeoutId: number | null;
};

function createPageRestoreRuntime(): PageRestoreRuntime {
  return {
    state: createPageRestoreState(),
    clearGuardTimeoutId: null,
  };
}

function canArmPageOneGuard(): boolean {
  return typeof window !== "undefined";
}

export function useViewerDocuments({ scrollRef }: UseViewerDocumentsOptions) {
  const viewerState = useWorkspaceStateStore((state) => state.viewerState);
  const currentPageByDocument = useWorkspaceStateStore(
    (state) => state.currentPageByDocument,
  );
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
  viewerStateRef.current = viewerState;
  viewerDocumentsRef.current = viewerState.documents;
  currentPageByDocumentRef.current = currentPageByDocument;

  const syncViewerStoreRefs = useCallback(() => {
    const next = useWorkspaceStateStore.getState().viewerState;
    viewerStateRef.current = next;
    viewerDocumentsRef.current = next.documents;
    currentPageByDocumentRef.current =
      useWorkspaceStateStore.getState().currentPageByDocument;
  }, []);

  const setDocumentCurrentPage = useCallback(
    (documentId: string, pageNumber: number) => {
      if (!Number.isInteger(pageNumber) || pageNumber < 1) {
        return;
      }
      useWorkspaceStateStore
        .getState()
        .setDocumentCurrentPage(documentId, pageNumber);
      syncViewerStoreRefs();
    },
    [syncViewerStoreRefs],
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

  const setPageRestoreState = useCallback(
    (documentId: string, nextState: PageRestoreState) => {
      const runtime = getPageRestoreRuntime(documentId);
      const previousGuard = runtime.state.pageOneGuard;
      runtime.state = nextState;
      const nextGuard = nextState.pageOneGuard;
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
          const clearedState = clearPageOneGuardIfCurrent(
            currentRuntime.state,
            nextGuard,
          );
          if (clearedState === currentRuntime.state) {
            return;
          }
          currentRuntime.state = clearedState;
          currentRuntime.clearGuardTimeoutId = null;
        },
        Math.max(0, nextGuard.expiresAtMs - Date.now()),
      );
      runtime.clearGuardTimeoutId = timeoutId;
    },
    [clearPageOneGuardTimeout, getPageRestoreRuntime],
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
        setPageRestoreState(
          documentId,
          rememberSuccessfulPageRestore(runtime.state, pageNumber, {
            nowMs: Date.now(),
            armPageOneGuard: canArmPageOneGuard(),
          }),
        );
        setDocumentCurrentPage(documentId, pageNumber);
        return true;
      } catch {
        return false;
      }
    },
    [
      getPageRestoreRuntime,
      scrollRef,
      setDocumentCurrentPage,
      setPageRestoreState,
    ],
  );

  const restorePendingDocumentPage = useCallback(
    (documentId: string): boolean => {
      const runtime = pageRestoreByDocumentRef.current[documentId];
      const pageNumber = runtime
        ? pendingPageRestoreTarget(runtime.state)
        : null;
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
      setPageRestoreState(
        documentId,
        rememberPageRestoreTarget(pageNumber, {
          nowMs: Date.now(),
          armPageOneGuard: canArmPageOneGuard(),
        }),
      );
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
    [restorePendingDocumentPage, setDocumentCurrentPage, setPageRestoreState],
  );

  const handleDocumentPageChange = useCallback(
    (documentId: string, pageNumber: number) => {
      const runtime = getPageRestoreRuntime(documentId);
      if (shouldRetryPageRestoreAfterReport(runtime.state, pageNumber)) {
        restorePendingDocumentPage(documentId);
        return;
      }

      const nowMs = Date.now();
      const shouldStorePage = shouldStoreReportedPage(
        runtime.state,
        pageNumber,
        nowMs,
      );
      const nextState = pageRestoreStateAfterReportedPage(
        runtime.state,
        pageNumber,
        {
          nowMs,
          armPageOneGuard: canArmPageOneGuard(),
        },
      );
      setPageRestoreState(documentId, nextState);

      if (!shouldStorePage) {
        return;
      }

      setDocumentCurrentPage(documentId, pageNumber);
    },
    [
      getPageRestoreRuntime,
      restorePendingDocumentPage,
      setDocumentCurrentPage,
      setPageRestoreState,
    ],
  );

  const seedDocumentCurrentPage = useCallback(
    (documentId: string | null | undefined) => {
      if (!documentId) {
        return;
      }
      const runtime = pageRestoreByDocumentRef.current[documentId];
      if (runtime) {
        const pendingTarget = pendingPageRestoreTarget(runtime.state);
        if (pendingTarget !== null) {
          restorePendingDocumentPage(documentId);
          setDocumentCurrentPage(documentId, pendingTarget);
          return;
        }

        const guardedRestore = restoredPageGuardTarget(
          runtime.state,
          Date.now(),
        );
        setPageRestoreState(documentId, guardedRestore.state);
        if (guardedRestore.pageNumber !== null) {
          setDocumentCurrentPage(documentId, guardedRestore.pageNumber);
          return;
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
      setPageRestoreState,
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
      clearDocumentPageRestoreRuntime(documentId);
      useWorkspaceStateStore.getState().clearDocumentCurrentPage(documentId);
      syncViewerStoreRefs();
    },
    [clearDocumentPageRestoreRuntime, syncViewerStoreRefs],
  );

  const resetViewerDocuments = useCallback(() => {
    const emptyViewerState = createViewerState();
    viewerStateRef.current = emptyViewerState;
    viewerDocumentsRef.current = emptyViewerState.documents;
    for (const runtime of Object.values(pageRestoreByDocumentRef.current)) {
      clearPageOneGuardTimeout(runtime);
    }
    pageRestoreByDocumentRef.current = {};
    const store = useWorkspaceStateStore.getState();
    store.clearCurrentPages();
    store.replaceViewerSnapshotFromAdapter(emptyViewerState);
    syncViewerStoreRefs();
  }, [clearPageOneGuardTimeout, syncViewerStoreRefs]);

  return {
    clearDocumentCurrentPage,
    clearDocumentPageRestoreRuntime,
    currentPageByDocument,
    handleDocumentPageChange,
    resetViewerDocuments,
    restoreDocumentPage,
    restorePendingDocumentPage,
    seedDocumentCurrentPage,
    setDocumentCurrentPage,
    syncViewerStoreRefs,
    currentPageByDocumentRef,
    viewerDocumentsRef,
    viewerStateRef,
    viewerState,
  };
}
