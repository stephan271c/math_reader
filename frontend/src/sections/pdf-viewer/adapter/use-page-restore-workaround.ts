import { useCallback, useEffect, useRef, type RefObject } from "react";
import type { ScrollCapability } from "@embedpdf/plugin-scroll";

import { isValidWorkspacePageNumber } from "@/lib/workspace/state-store";

type PageRestoreConfirmation = {
  promise: Promise<void>;
  reject: (error: unknown) => void;
  resolve: () => void;
};

type PendingPageRestore = {
  cancelGuard: (() => void) | null;
  confirmation: PageRestoreConfirmation | null;
  pageNumber: number;
  provisional: boolean;
};

type PageRestoreRecord = {
  layoutReady: boolean;
  pendingRestore: PendingPageRestore | null;
};

// EmbedPDF can emit a delayed page-1 event while it is mounting a restored
// document. Keep the confirmed page authoritative through that transition,
// while still releasing the guard before a subsequent user navigation.
const PRE_LAYOUT_RESTORE_GUARD_MS = 750;

interface UsePageRestoreWorkaroundOptions {
  guardScheduler?: PageRestoreGuardScheduler;
  isDocumentOpen: (documentId: string) => boolean;
  scrollRef: RefObject<ScrollCapability | null>;
  setDocumentCurrentPage: (documentId: string, pageNumber: number) => void;
}

export type PageRestoreGuardScheduler = {
  schedule: (callback: () => void, delayMs: number) => () => void;
};

const browserGuardScheduler: PageRestoreGuardScheduler = {
  schedule: (callback, delayMs) => {
    const handle = window.setTimeout(callback, delayMs);
    return () => window.clearTimeout(handle);
  },
};

function createPageRestoreRecord(): PageRestoreRecord {
  return {
    layoutReady: false,
    pendingRestore: null,
  };
}

function markLayoutReady(record: PageRestoreRecord): void {
  record.layoutReady = true;
}

function createPageRestoreConfirmation(): PageRestoreConfirmation {
  let reject!: (error: unknown) => void;
  let resolve!: () => void;
  const promise = new Promise<void>((resolvePromise, rejectPromise) => {
    reject = rejectPromise;
    resolve = resolvePromise;
  });
  return { promise, reject, resolve };
}

function ineffectivePageRestoreError(
  documentId: string,
  pageNumber: number,
): Error {
  return new Error(
    `PDF viewer did not restore document ${documentId} to page ${pageNumber}.`,
  );
}

export function usePageRestoreWorkaround({
  guardScheduler = browserGuardScheduler,
  isDocumentOpen,
  scrollRef,
  setDocumentCurrentPage,
}: UsePageRestoreWorkaroundOptions) {
  const pageRestoreByDocumentRef = useRef<Record<string, PageRestoreRecord>>(
    {},
  );

  const ensurePageRestoreRecord = useCallback((documentId: string) => {
    let record = pageRestoreByDocumentRef.current[documentId];
    if (!record) {
      record = createPageRestoreRecord();
      pageRestoreByDocumentRef.current[documentId] = record;
    }
    return record;
  }, []);

  const settleSupersededRestore = useCallback((record: PageRestoreRecord) => {
    record.pendingRestore?.cancelGuard?.();
    record.pendingRestore?.confirmation?.resolve();
    record.pendingRestore = null;
  }, []);

  const confirmPendingRestore = useCallback(
    (
      documentId: string,
      record: PageRestoreRecord,
      pendingRestore: PendingPageRestore,
    ) => {
      if (record.pendingRestore !== pendingRestore) {
        return false;
      }
      pendingRestore.cancelGuard?.();
      pendingRestore.cancelGuard = null;
      record.pendingRestore = null;
      if (!pendingRestore.provisional) {
        setDocumentCurrentPage(documentId, pendingRestore.pageNumber);
      }
      pendingRestore.confirmation?.resolve();
      return true;
    },
    [setDocumentCurrentPage],
  );

  const confirmPendingRestoreBeforeLayout = useCallback(
    (
      documentId: string,
      record: PageRestoreRecord,
      pendingRestore: PendingPageRestore,
    ) => {
      if (record.pendingRestore !== pendingRestore) {
        return false;
      }
      setDocumentCurrentPage(documentId, pendingRestore.pageNumber);
      pendingRestore.provisional = true;
      pendingRestore.confirmation?.resolve();
      pendingRestore.confirmation = null;
      pendingRestore.cancelGuard?.();
      pendingRestore.cancelGuard = guardScheduler.schedule(() => {
        pendingRestore.cancelGuard = null;
        const currentRecord = pageRestoreByDocumentRef.current[documentId];
        if (
          currentRecord?.pendingRestore === pendingRestore &&
          pendingRestore.provisional &&
          !currentRecord.layoutReady
        ) {
          currentRecord.pendingRestore = null;
        }
      }, PRE_LAYOUT_RESTORE_GUARD_MS);
      return true;
    },
    [guardScheduler, setDocumentCurrentPage],
  );

  const failPendingRestore = useCallback(
    (
      record: PageRestoreRecord,
      pendingRestore: PendingPageRestore,
      error: unknown,
    ) => {
      if (record.pendingRestore !== pendingRestore) {
        return;
      }
      pendingRestore.cancelGuard?.();
      pendingRestore.cancelGuard = null;
      record.pendingRestore = null;
      pendingRestore.confirmation?.reject(error);
    },
    [],
  );

  const restorePendingDocumentPage = useCallback(
    (documentId: string): boolean => {
      const record = pageRestoreByDocumentRef.current[documentId];
      const pendingRestore = record?.pendingRestore;
      if (!record || !pendingRestore) {
        return false;
      }
      const scroll = scrollRef.current;
      if (!scroll) {
        return false;
      }

      let documentScroll: ReturnType<ScrollCapability["forDocument"]> | null =
        null;
      let commandThrew = false;
      let commandError: unknown;
      try {
        documentScroll = scroll.forDocument(documentId);
        documentScroll.scrollToPage({
          pageNumber: pendingRestore.pageNumber,
          behavior: "auto",
          alignX: 50,
          alignY: 0,
        });
      } catch (error) {
        commandThrew = true;
        commandError = error;
      }

      if (record.pendingRestore !== pendingRestore) {
        return true;
      }
      if (!record.layoutReady) {
        return !commandThrew;
      }

      let currentPage: number;
      try {
        documentScroll ??= scroll.forDocument(documentId);
        currentPage = documentScroll.getCurrentPage();
      } catch (error) {
        failPendingRestore(
          record,
          pendingRestore,
          commandThrew ? commandError : error,
        );
        return false;
      }

      if (currentPage === pendingRestore.pageNumber) {
        confirmPendingRestore(documentId, record, pendingRestore);
        return true;
      }

      failPendingRestore(
        record,
        pendingRestore,
        commandThrew
          ? commandError
          : ineffectivePageRestoreError(documentId, pendingRestore.pageNumber),
      );
      return false;
    },
    [confirmPendingRestore, failPendingRestore, scrollRef],
  );

  const schedulePendingRestore = useCallback(
    (documentId: string) => {
      const attemptRestore = () => {
        restorePendingDocumentPage(documentId);
      };
      if (typeof window === "undefined") {
        queueMicrotask(attemptRestore);
        return;
      }
      window.requestAnimationFrame(attemptRestore);
    },
    [restorePendingDocumentPage],
  );

  const seedDocumentPageRestore = useCallback(
    (documentId: string, pageNumber: number) => {
      if (!isValidWorkspacePageNumber(pageNumber)) {
        return;
      }
      const record = ensurePageRestoreRecord(documentId);
      if (record.pendingRestore?.pageNumber === pageNumber) {
        schedulePendingRestore(documentId);
        return;
      }
      settleSupersededRestore(record);
      record.pendingRestore = {
        cancelGuard: null,
        confirmation: null,
        pageNumber,
        provisional: false,
      };
      schedulePendingRestore(documentId);
    },
    [ensurePageRestoreRecord, schedulePendingRestore, settleSupersededRestore],
  );

  const restoreDocumentPage = useCallback(
    (documentId: string, pageNumber: number): Promise<void> => {
      if (!isValidWorkspacePageNumber(pageNumber)) {
        return Promise.resolve();
      }
      if (!scrollRef.current) {
        return Promise.reject(
          new Error("PDF viewer scroll capability is unavailable."),
        );
      }
      const record = ensurePageRestoreRecord(documentId);
      const existingRestore = record.pendingRestore;
      if (
        existingRestore?.pageNumber === pageNumber &&
        existingRestore.confirmation
      ) {
        schedulePendingRestore(documentId);
        return existingRestore.confirmation.promise;
      }
      if (existingRestore?.pageNumber !== pageNumber) {
        settleSupersededRestore(record);
      }
      const confirmation = createPageRestoreConfirmation();
      record.pendingRestore = {
        cancelGuard: null,
        confirmation,
        pageNumber,
        provisional: false,
      };
      schedulePendingRestore(documentId);
      return confirmation.promise;
    },
    [
      ensurePageRestoreRecord,
      schedulePendingRestore,
      scrollRef,
      settleSupersededRestore,
    ],
  );

  const handleDocumentOpened = useCallback(
    (documentId: string) => {
      // A repeated open event does not imply that an established layout became unready.
      ensurePageRestoreRecord(documentId);
    },
    [ensurePageRestoreRecord],
  );

  const handleDocumentLayoutReady = useCallback(
    (documentId: string, pageNumber: number) => {
      const existingRecord = pageRestoreByDocumentRef.current[documentId];
      if (!existingRecord && !isDocumentOpen(documentId)) {
        return;
      }
      const record = existingRecord ?? ensurePageRestoreRecord(documentId);
      markLayoutReady(record);
      const pendingRestore = record.pendingRestore;
      if (pendingRestore) {
        // The event page can reflect an optimistic pre-layout scroll. Retry now
        // that layout is usable before confirming from synchronous scroll state.
        restorePendingDocumentPage(documentId);
        return;
      }
      setDocumentCurrentPage(documentId, pageNumber);
    },
    [
      ensurePageRestoreRecord,
      isDocumentOpen,
      restorePendingDocumentPage,
      setDocumentCurrentPage,
    ],
  );

  const handleDocumentPageChange = useCallback(
    (documentId: string, pageNumber: number) => {
      const existingRecord = pageRestoreByDocumentRef.current[documentId];
      if (!existingRecord && !isDocumentOpen(documentId)) {
        return;
      }
      const record = existingRecord ?? ensurePageRestoreRecord(documentId);
      const pendingRestore = record.pendingRestore;
      if (pendingRestore) {
        if (pendingRestore.pageNumber === pageNumber) {
          if (record.layoutReady) {
            confirmPendingRestore(documentId, record, pendingRestore);
          } else {
            confirmPendingRestoreBeforeLayout(
              documentId,
              record,
              pendingRestore,
            );
          }
        } else if (record.layoutReady) {
          restorePendingDocumentPage(documentId);
        } else {
          schedulePendingRestore(documentId);
        }
        return;
      }
      setDocumentCurrentPage(documentId, pageNumber);
    },
    [
      confirmPendingRestore,
      confirmPendingRestoreBeforeLayout,
      ensurePageRestoreRecord,
      isDocumentOpen,
      restorePendingDocumentPage,
      schedulePendingRestore,
      setDocumentCurrentPage,
    ],
  );

  const reconcileDocumentPage = useCallback(
    (documentId: string | null | undefined) => {
      if (!documentId) {
        return;
      }
      const record = pageRestoreByDocumentRef.current[documentId];
      if (record?.pendingRestore) {
        restorePendingDocumentPage(documentId);
        return;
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
    [restorePendingDocumentPage, scrollRef, setDocumentCurrentPage],
  );

  const clearDocument = useCallback(
    (documentId: string) => {
      const record = pageRestoreByDocumentRef.current[documentId];
      if (!record) {
        return;
      }
      settleSupersededRestore(record);
      delete pageRestoreByDocumentRef.current[documentId];
    },
    [settleSupersededRestore],
  );

  const clearAll = useCallback(() => {
    Object.values(pageRestoreByDocumentRef.current).forEach(
      settleSupersededRestore,
    );
    pageRestoreByDocumentRef.current = {};
  }, [settleSupersededRestore]);

  useEffect(() => clearAll, [clearAll]);

  return {
    clearAll,
    clearDocument,
    handleDocumentLayoutReady,
    handleDocumentOpened,
    handleDocumentPageChange,
    restoreDocumentPage,
    reconcileDocumentPage,
    seedDocumentPageRestore,
  };
}
