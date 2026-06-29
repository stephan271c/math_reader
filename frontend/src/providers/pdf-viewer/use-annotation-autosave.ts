import { useCallback, useEffect, useRef, type RefObject } from "react";
import { toast } from "sonner";

import { saveAnnotatedDocumentPdf } from "@/lib/backend-api";
import { logApiError } from "@/lib/frontend-logger";
import {
  backendDocumentIdForViewerDocument,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import {
  taskToPromise,
  type AnnotationAutosaveCapabilities,
  type AnnotationCapability,
  type ExportCapability,
} from "./embedpdf-capabilities";
import type {
  ClearDocumentHighlightsTarget,
  ViewerHighlightAnnotationRef,
} from "./types";

const ANNOTATION_AUTOSAVE_DELAY_MS = 900;
const EMPTY_LOCAL_UPLOAD_BACKEND_DOCUMENT_IDS_REF = {
  current: {},
} satisfies RefObject<Record<string, string>>;

interface UseAnnotationAutosaveOptions {
  annotationAutosaveRef: RefObject<AnnotationAutosaveCapabilities | null>;
  apiUrl: string;
  clearDocumentHighlights: (target: ClearDocumentHighlightsTarget) => void;
  highlightRefs: RefObject<Record<string, ViewerHighlightAnnotationRef[]>>;
  localUploadBackendDocumentIdsRef?: RefObject<Record<string, string>>;
  restoreDocumentHighlights: (
    documentId: string,
    refs: ViewerHighlightAnnotationRef[],
  ) => void;
  viewerState: ViewerState;
  viewerDocumentsRef: RefObject<ViewerState["documents"]>;
}

type AutosaveAttempt = {
  apiUrl: string;
  backendDocumentId: string;
  controller: AbortController;
  revision: number;
};

type FailedAutosaveRevision = {
  backendDocumentId: string;
  revision: number;
};

type AutosaveEntry = {
  debounceTimer: number | null;
  dirtyRevision: number;
  failedRevision: FailedAutosaveRevision | null;
  saving: AutosaveAttempt | null;
};

class StaleAutosaveError extends Error {
  constructor() {
    super("Annotation autosave became stale.");
    this.name = "StaleAutosaveError";
  }
}

function saveFailureMessage(error: unknown): string {
  return error instanceof Error ? error.message : "Annotation save failed.";
}

function isAbortError(error: unknown): boolean {
  return error instanceof Error && error.name === "AbortError";
}

function isStaleAutosaveError(error: unknown): boolean {
  return error instanceof StaleAutosaveError;
}

function isSameBackendDocument(
  documents: ViewerState["documents"],
  localUploadBackendDocumentIds: Record<string, string>,
  viewerDocumentId: string,
  expectedBackendDocumentId: string,
): boolean {
  return (
    backendDocumentIdForViewerDocument(documents[viewerDocumentId], {
      localUploadBackendDocumentIds,
    }) === expectedBackendDocumentId
  );
}

async function saveAnnotatedPdfForViewerDocument({
  annotation,
  apiUrl,
  backendDocumentId,
  exportApi,
  isCurrent,
  signal,
  viewerDocumentId,
}: {
  annotation: AnnotationCapability;
  apiUrl: string;
  backendDocumentId: string;
  exportApi: ExportCapability;
  isCurrent: () => boolean;
  signal: AbortSignal;
  viewerDocumentId: string;
}): Promise<void> {
  const throwIfStale = () => {
    if (!isCurrent()) {
      throw new StaleAutosaveError();
    }
  };

  const annotationScope = annotation.forDocument(viewerDocumentId);
  if (annotationScope.commit) {
    throwIfStale();
    await taskToPromise(annotationScope.commit());
  }

  const exportScope = exportApi.forDocument?.(viewerDocumentId) ?? exportApi;
  throwIfStale();
  const arrayBuffer = await taskToPromise(exportScope.saveAsCopy());
  throwIfStale();
  const file = new File(
    [new Blob([arrayBuffer], { type: "application/pdf" })],
    `${backendDocumentId}-annotated.pdf`,
    { type: "application/pdf" },
  );
  await saveAnnotatedDocumentPdf(apiUrl, backendDocumentId, file, { signal });
}

export function useAnnotationAutosave({
  annotationAutosaveRef,
  apiUrl,
  clearDocumentHighlights,
  highlightRefs,
  localUploadBackendDocumentIdsRef = EMPTY_LOCAL_UPLOAD_BACKEND_DOCUMENT_IDS_REF,
  restoreDocumentHighlights,
  viewerState,
  viewerDocumentsRef,
}: UseAnnotationAutosaveOptions) {
  const autosaveEntriesRef = useRef<Map<string, AutosaveEntry>>(new Map());
  const apiUrlRef = useRef(apiUrl);
  const runAutosaveRef = useRef<
    (viewerDocumentId: string, entry: AutosaveEntry) => void
  >(() => undefined);
  apiUrlRef.current = apiUrl;

  const clearEntryTimer = useCallback((entry: AutosaveEntry) => {
    if (entry.debounceTimer !== null) {
      window.clearTimeout(entry.debounceTimer);
      entry.debounceTimer = null;
    }
  }, []);

  const abortEntrySave = useCallback((entry: AutosaveEntry) => {
    entry.saving?.controller.abort();
  }, []);

  const getOrCreateEntry = useCallback((viewerDocumentId: string) => {
    let entry = autosaveEntriesRef.current.get(viewerDocumentId);
    if (!entry) {
      entry = {
        debounceTimer: null,
        dirtyRevision: 0,
        failedRevision: null,
        saving: null,
      };
      autosaveEntriesRef.current.set(viewerDocumentId, entry);
    }
    return entry;
  }, []);

  const isBlockedForCurrentBackend = useCallback(
    (entry: AutosaveEntry, viewerDocumentId: string) => {
      if (!entry.failedRevision) {
        return false;
      }
      const currentBackendDocumentId = backendDocumentIdForViewerDocument(
        viewerDocumentsRef.current[viewerDocumentId],
        {
          localUploadBackendDocumentIds:
            localUploadBackendDocumentIdsRef.current,
        },
      );
      return (
        currentBackendDocumentId === entry.failedRevision.backendDocumentId &&
        entry.dirtyRevision === entry.failedRevision.revision
      );
    },
    [localUploadBackendDocumentIdsRef, viewerDocumentsRef],
  );

  const scheduleAutosave = useCallback(
    (viewerDocumentId: string) => {
      const entry = autosaveEntriesRef.current.get(viewerDocumentId);
      if (
        !entry ||
        entry.dirtyRevision === 0 ||
        entry.saving ||
        isBlockedForCurrentBackend(entry, viewerDocumentId) ||
        entry.debounceTimer !== null
      ) {
        return;
      }

      entry.debounceTimer = window.setTimeout(() => {
        entry.debounceTimer = null;
        runAutosaveRef.current(viewerDocumentId, entry);
      }, ANNOTATION_AUTOSAVE_DELAY_MS);
    },
    [isBlockedForCurrentBackend],
  );

  const runAutosave = useCallback(
    async (viewerDocumentId: string, entry: AutosaveEntry) => {
      if (
        entry.saving ||
        entry.dirtyRevision === 0 ||
        isBlockedForCurrentBackend(entry, viewerDocumentId)
      ) {
        return;
      }
      const capabilities = annotationAutosaveRef.current;
      if (!capabilities) {
        return;
      }

      const backendDocumentId = backendDocumentIdForViewerDocument(
        viewerDocumentsRef.current[viewerDocumentId],
        {
          localUploadBackendDocumentIds:
            localUploadBackendDocumentIdsRef.current,
        },
      );
      if (!backendDocumentId) {
        return;
      }

      const attempt: AutosaveAttempt = {
        apiUrl: apiUrlRef.current,
        backendDocumentId,
        controller: new AbortController(),
        revision: entry.dirtyRevision,
      };
      const isCurrent = () =>
        autosaveEntriesRef.current.get(viewerDocumentId) === entry &&
        apiUrlRef.current === attempt.apiUrl &&
        isSameBackendDocument(
          viewerDocumentsRef.current,
          localUploadBackendDocumentIdsRef.current,
          viewerDocumentId,
          attempt.backendDocumentId,
        );

      clearEntryTimer(entry);
      abortEntrySave(entry);
      entry.saving = attempt;
      entry.failedRevision = null;

      const transientRefs = highlightRefs.current[viewerDocumentId] ?? [];
      const clearedTransientHighlights = transientRefs.length > 0;
      let savedCurrentAttempt = false;

      try {
        if (clearedTransientHighlights) {
          if (!isCurrent()) {
            throw new StaleAutosaveError();
          }
          clearDocumentHighlights({
            type: "viewer",
            viewerDocumentId,
          });
        }

        await saveAnnotatedPdfForViewerDocument({
          annotation: capabilities.annotation,
          apiUrl: attempt.apiUrl,
          backendDocumentId: attempt.backendDocumentId,
          exportApi: capabilities.exportApi,
          isCurrent,
          signal: attempt.controller.signal,
          viewerDocumentId,
        });

        if (!isCurrent()) {
          return;
        }

        savedCurrentAttempt = true;
      } catch (error) {
        if (
          isStaleAutosaveError(error) ||
          isAbortError(error) ||
          attempt.controller.signal.aborted ||
          !isCurrent()
        ) {
          return;
        }

        const message = saveFailureMessage(error);
        if (entry.dirtyRevision === attempt.revision) {
          entry.failedRevision = {
            backendDocumentId: attempt.backendDocumentId,
            revision: attempt.revision,
          };
        }
        logApiError("Failed to save document annotations", error);
        toast.error("Annotation save failed", { description: message });
      } finally {
        const sameEntry =
          autosaveEntriesRef.current.get(viewerDocumentId) === entry;
        const stillCurrent = isCurrent();
        if (clearedTransientHighlights && stillCurrent) {
          restoreDocumentHighlights(viewerDocumentId, transientRefs);
        }
        if (!sameEntry) {
          return;
        }

        if (entry.saving === attempt) {
          entry.saving = null;
        }

        if (savedCurrentAttempt && entry.dirtyRevision === attempt.revision) {
          entry.dirtyRevision = 0;
          entry.failedRevision = null;
        }

        const hasCurrentBackendDocumentId = Boolean(
          backendDocumentIdForViewerDocument(
            viewerDocumentsRef.current[viewerDocumentId],
            {
              localUploadBackendDocumentIds:
                localUploadBackendDocumentIdsRef.current,
            },
          ),
        );
        if (entry.dirtyRevision > 0 && hasCurrentBackendDocumentId) {
          scheduleAutosave(viewerDocumentId);
        }
      }
    },
    [
      abortEntrySave,
      annotationAutosaveRef,
      clearDocumentHighlights,
      clearEntryTimer,
      highlightRefs,
      isBlockedForCurrentBackend,
      localUploadBackendDocumentIdsRef,
      restoreDocumentHighlights,
      scheduleAutosave,
      viewerDocumentsRef,
    ],
  );

  runAutosaveRef.current = (viewerDocumentId, entry) => {
    void runAutosave(viewerDocumentId, entry);
  };

  const clearAutosaveTimers = useCallback(() => {
    for (const entry of autosaveEntriesRef.current.values()) {
      abortEntrySave(entry);
      clearEntryTimer(entry);
    }
    autosaveEntriesRef.current.clear();
  }, [abortEntrySave, clearEntryTimer]);

  const clearAnnotationAutosaveState = useCallback(
    (documentId: string) => {
      const entry = autosaveEntriesRef.current.get(documentId);
      if (!entry) {
        return;
      }
      abortEntrySave(entry);
      clearEntryTimer(entry);
      autosaveEntriesRef.current.delete(documentId);
    },
    [abortEntrySave, clearEntryTimer],
  );

  const hasPendingAnnotationSave = useCallback(
    (documentId: string): boolean => {
      const entry = autosaveEntriesRef.current.get(documentId);
      return entry ? entry.dirtyRevision > 0 || entry.saving !== null : false;
    },
    [],
  );

  const markDocumentAnnotationsDirty = useCallback(
    (viewerDocumentId: string) => {
      if (!annotationAutosaveRef.current) return;
      const entry = getOrCreateEntry(viewerDocumentId);
      entry.dirtyRevision += 1;
      entry.failedRevision = null;
      clearEntryTimer(entry);
      if (entry.saving) {
        return;
      }
      scheduleAutosave(viewerDocumentId);
    },
    [
      annotationAutosaveRef,
      clearEntryTimer,
      getOrCreateEntry,
      scheduleAutosave,
    ],
  );

  useEffect(() => {
    for (const [viewerDocumentId, entry] of autosaveEntriesRef.current) {
      const currentBackendDocumentId = backendDocumentIdForViewerDocument(
        viewerDocumentsRef.current[viewerDocumentId],
        {
          localUploadBackendDocumentIds:
            localUploadBackendDocumentIdsRef.current,
        },
      );
      if (
        entry.saving &&
        (entry.saving.apiUrl !== apiUrlRef.current ||
          entry.saving.backendDocumentId !== currentBackendDocumentId)
      ) {
        abortEntrySave(entry);
      }

      if (
        entry.dirtyRevision === 0 ||
        entry.saving ||
        entry.debounceTimer !== null
      ) {
        continue;
      }

      if (entry.failedRevision) {
        if (
          !currentBackendDocumentId ||
          (entry.failedRevision.backendDocumentId ===
            currentBackendDocumentId &&
            entry.failedRevision.revision === entry.dirtyRevision)
        ) {
          continue;
        }
        entry.failedRevision = null;
      }

      if (currentBackendDocumentId) {
        scheduleAutosave(viewerDocumentId);
      }
    }
  }, [
    abortEntrySave,
    apiUrl,
    localUploadBackendDocumentIdsRef,
    scheduleAutosave,
    viewerDocumentsRef,
    viewerState.documents,
  ]);

  return {
    clearAnnotationAutosaveState,
    clearAutosaveTimers,
    hasPendingAnnotationSave,
    scheduleAnnotationAutosave: markDocumentAnnotationsDirty,
  };
}
