import {
  useCallback,
  useRef,
  type RefObject,
  type SetStateAction,
} from "react";
import type { ScrollCapability } from "@embedpdf/plugin-scroll";

import { createViewerState, type ViewerState } from "@/lib/pdf-viewer-state";
import {
  isValidWorkspacePageNumber,
  useWorkspaceStateStore,
} from "@/lib/workspace-state-store";
import {
  clearPageOneGuardIfCurrent,
  createPageRestoreState,
  recordSuccessfulPageRestore,
  requestPageRestore,
  resolvePageRestoreSeed,
  resolveReportedPage,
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
  const storeSetViewerState = useWorkspaceStateStore(
    (state) => state.setViewerState,
  );
  const currentPageByDocument = useWorkspaceStateStore(
    (state) => state.currentPageByDocument,
  );
  const storeSetDocumentCurrentPage = useWorkspaceStateStore(
    (state) => state.setDocumentCurrentPage,
  );
  const storeClearDocumentCurrentPage = useWorkspaceStateStore(
    (state) => state.clearDocumentCurrentPage,
  );
  const storeClearCurrentPages = useWorkspaceStateStore(
    (state) => state.clearCurrentPages,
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

  const setViewerState = useCallback((update: SetStateAction<ViewerState>) => {
    storeSetViewerState(update);
    const next = useWorkspaceStateStore.getState().viewerState;
    viewerStateRef.current = next;
    viewerDocumentsRef.current = next.documents;
  }, [storeSetViewerState]);

  const setDocumentCurrentPage = useCallback(
    (documentId: string, pageNumber: number) => {
      if (!Number.isInteger(pageNumber) || pageNumber < 1) {
        return;
      }
      storeSetDocumentCurrentPage(documentId, pageNumber);
      currentPageByDocumentRef.current =
        useWorkspaceStateStore.getState().currentPageByDocument;
    },
    [storeSetDocumentCurrentPage],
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
          recordSuccessfulPageRestore(runtime.state, pageNumber, {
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
      const pageNumber =
        pageRestoreByDocumentRef.current[documentId]?.state.pendingPageNumber;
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
        requestPageRestore(pageNumber, {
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
    [
      restorePendingDocumentPage,
      setDocumentCurrentPage,
      setPageRestoreState,
    ],
  );

  const handleDocumentPageChange = useCallback(
    (documentId: string, pageNumber: number) => {
      const runtime = getPageRestoreRuntime(documentId);
      const resolution = resolveReportedPage(runtime.state, pageNumber, {
        nowMs: Date.now(),
        armPageOneGuard: canArmPageOneGuard(),
      });
      setPageRestoreState(documentId, resolution.state);

      if (resolution.type === "retry-pending") {
        restorePendingDocumentPage(documentId);
        return;
      }
      if (resolution.type === "ignore") {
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
        const seed = resolvePageRestoreSeed(runtime.state, Date.now());
        setPageRestoreState(documentId, seed.state);
        if (seed.pageNumber !== null) {
          if (seed.source === "pending") {
            restorePendingDocumentPage(documentId);
          }
          setDocumentCurrentPage(documentId, seed.pageNumber);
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

  const clearDocumentCurrentPage = useCallback(
    (documentId: string) => {
      const runtime = pageRestoreByDocumentRef.current[documentId];
      if (runtime) {
        clearPageOneGuardTimeout(runtime);
        delete pageRestoreByDocumentRef.current[documentId];
      }
      storeClearDocumentCurrentPage(documentId);
      currentPageByDocumentRef.current =
        useWorkspaceStateStore.getState().currentPageByDocument;
    },
    [clearPageOneGuardTimeout, storeClearDocumentCurrentPage],
  );

  const resetViewerDocuments = useCallback(() => {
    const emptyViewerState = createViewerState();
    viewerStateRef.current = emptyViewerState;
    viewerDocumentsRef.current = emptyViewerState.documents;
    for (const runtime of Object.values(pageRestoreByDocumentRef.current)) {
      clearPageOneGuardTimeout(runtime);
    }
    pageRestoreByDocumentRef.current = {};
    storeClearCurrentPages();
    currentPageByDocumentRef.current =
      useWorkspaceStateStore.getState().currentPageByDocument;
    setViewerState(emptyViewerState);
  }, [clearPageOneGuardTimeout, setViewerState, storeClearCurrentPages]);

  return {
    clearDocumentCurrentPage,
    currentPageByDocument,
    handleDocumentPageChange,
    resetViewerDocuments,
    restoreDocumentPage,
    restorePendingDocumentPage,
    seedDocumentCurrentPage,
    setDocumentCurrentPage,
    setViewerState,
    currentPageByDocumentRef,
    viewerDocumentsRef,
    viewerStateRef,
    viewerState,
  };
}
