import { useCallback, useRef, type RefObject } from "react";
import type { ScrollCapability } from "@embedpdf/plugin-scroll";

import { isValidWorkspacePageNumber } from "@/lib/workspace-state-store";
import {
  isStalePageOneReport,
  stalePageOneReportGuardForRestoredPage,
  type StalePageOneReportGuard,
} from "./page-restore-state";

type PageRestoreRuntime = {
  pendingPageNumber: number | null;
  stalePageOneGuard: StalePageOneReportGuard | null;
  clearGuardTimeoutId: number | null;
};

interface UsePageRestoreWorkaroundOptions {
  isDocumentOpen: (documentId: string) => boolean;
  scrollRef: RefObject<ScrollCapability | null>;
  setDocumentCurrentPage: (documentId: string, pageNumber: number) => void;
}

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

export function usePageRestoreWorkaround({
  isDocumentOpen,
  scrollRef,
  setDocumentCurrentPage,
}: UsePageRestoreWorkaroundOptions) {
  const pageRestoreByDocumentRef = useRef<Record<string, PageRestoreRuntime>>(
    {},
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
      if (!existingRuntime && !isDocumentOpen(documentId)) {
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
      isDocumentOpen,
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

  const clearDocument = useCallback(
    (documentId: string) => {
      const runtime = pageRestoreByDocumentRef.current[documentId];
      if (runtime) {
        clearPageOneGuardTimeout(runtime);
        delete pageRestoreByDocumentRef.current[documentId];
      }
    },
    [clearPageOneGuardTimeout],
  );

  const clearAll = useCallback(() => {
    for (const runtime of Object.values(pageRestoreByDocumentRef.current)) {
      clearPageOneGuardTimeout(runtime);
    }
    pageRestoreByDocumentRef.current = {};
  }, [clearPageOneGuardTimeout]);

  return {
    clearAll,
    clearDocument,
    handleDocumentPageChange,
    restoreDocumentPage,
    restorePendingDocumentPage,
    seedDocumentCurrentPage,
  };
}
