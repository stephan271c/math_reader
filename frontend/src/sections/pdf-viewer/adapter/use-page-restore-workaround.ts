import { useCallback, useRef, type RefObject } from "react";
import type { ScrollCapability } from "@embedpdf/plugin-scroll";

import { isValidWorkspacePageNumber } from "@/lib/workspace-state-store";
import {
  isStalePageOneReport,
  stalePageOneReportGuardForRestoredPage,
  type StalePageOneReportGuard,
} from "./page-restore-state";

type PageRestoreRecord = {
  targetPageNumber: number | null;
  stalePageOneGuard: StalePageOneReportGuard | null;
};

interface UsePageRestoreWorkaroundOptions {
  isDocumentOpen: (documentId: string) => boolean;
  scrollRef: RefObject<ScrollCapability | null>;
  setDocumentCurrentPage: (documentId: string, pageNumber: number) => void;
}

function createPageRestoreRecord(): PageRestoreRecord {
  return {
    targetPageNumber: null,
    stalePageOneGuard: null,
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
  const pageRestoreByDocumentRef = useRef<Record<string, PageRestoreRecord>>(
    {},
  );

  const getPageRestoreRecord = useCallback((documentId: string) => {
    let record = pageRestoreByDocumentRef.current[documentId];
    if (!record) {
      record = createPageRestoreRecord();
      pageRestoreByDocumentRef.current[documentId] = record;
    }
    return record;
  }, []);

  const setStalePageOneGuard = useCallback(
    (record: PageRestoreRecord, nextGuard: StalePageOneReportGuard | null) => {
      record.stalePageOneGuard = nextGuard;
    },
    [],
  );

  const readActiveStalePageOneGuard = useCallback(
    (
      record: PageRestoreRecord,
      nowMs: number,
    ): StalePageOneReportGuard | null => {
      const guard = record.stalePageOneGuard;
      if (!guard) {
        return null;
      }
      if (nowMs < guard.expiresAtMs) {
        return guard;
      }
      setStalePageOneGuard(record, null);
      return null;
    },
    [setStalePageOneGuard],
  );

  const rememberRestoredPageGuard = useCallback(
    (record: PageRestoreRecord, pageNumber: number) => {
      setStalePageOneGuard(
        record,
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
        const record = getPageRestoreRecord(documentId);
        record.targetPageNumber = null;
        rememberRestoredPageGuard(record, pageNumber);
        setDocumentCurrentPage(documentId, pageNumber);
        return true;
      } catch {
        return false;
      }
    },
    [
      getPageRestoreRecord,
      rememberRestoredPageGuard,
      scrollRef,
      setDocumentCurrentPage,
    ],
  );

  const restorePendingDocumentPage = useCallback(
    (documentId: string): boolean => {
      const record = pageRestoreByDocumentRef.current[documentId];
      const pageNumber = record ? record.targetPageNumber : null;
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
      const record = getPageRestoreRecord(documentId);
      record.targetPageNumber = pageNumber;
      setStalePageOneGuard(record, null);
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
      getPageRestoreRecord,
      restorePendingDocumentPage,
      setDocumentCurrentPage,
      setStalePageOneGuard,
    ],
  );

  const handleDocumentPageChange = useCallback(
    (documentId: string, pageNumber: number) => {
      const existingRecord = pageRestoreByDocumentRef.current[documentId];
      if (!existingRecord && !isDocumentOpen(documentId)) {
        return;
      }
      const record = existingRecord ?? getPageRestoreRecord(documentId);
      const nowMs = Date.now();
      const targetPageNumber = record.targetPageNumber;
      if (targetPageNumber !== null) {
        if (targetPageNumber > 1 && pageNumber === 1) {
          restorePendingDocumentPage(documentId);
          return;
        }
        if (targetPageNumber !== pageNumber) {
          return;
        }
        record.targetPageNumber = null;
        rememberRestoredPageGuard(record, pageNumber);
        setDocumentCurrentPage(documentId, pageNumber);
        return;
      }

      if (
        isStalePageOneReport({
          guard: readActiveStalePageOneGuard(record, nowMs),
          nowMs,
          pageNumber,
        })
      ) {
        return;
      }

      setStalePageOneGuard(record, null);
      setDocumentCurrentPage(documentId, pageNumber);
    },
    [
      getPageRestoreRecord,
      isDocumentOpen,
      readActiveStalePageOneGuard,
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
      const record = pageRestoreByDocumentRef.current[documentId];
      if (record) {
        const pendingTarget = record.targetPageNumber;
        if (pendingTarget !== null) {
          restorePendingDocumentPage(documentId);
          setDocumentCurrentPage(documentId, pendingTarget);
          return;
        }

        const guard = readActiveStalePageOneGuard(record, Date.now());
        if (guard) {
          setDocumentCurrentPage(documentId, guard.restoredPageNumber);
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
      readActiveStalePageOneGuard,
      restorePendingDocumentPage,
      scrollRef,
      setDocumentCurrentPage,
    ],
  );

  const clearDocument = useCallback((documentId: string) => {
    delete pageRestoreByDocumentRef.current[documentId];
  }, []);

  const clearAll = useCallback(() => {
    pageRestoreByDocumentRef.current = {};
  }, []);

  return {
    clearAll,
    clearDocument,
    handleDocumentPageChange,
    restoreDocumentPage,
    restorePendingDocumentPage,
    seedDocumentCurrentPage,
  };
}
