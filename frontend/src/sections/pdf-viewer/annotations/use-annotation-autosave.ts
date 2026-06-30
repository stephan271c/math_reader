import { useMutation } from "@tanstack/react-query";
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
} from "@/providers/pdf-viewer/embedpdf-capabilities";
import type {
  ClearDocumentHighlightsTarget,
  ViewerHighlightAnnotationRef,
} from "@/providers/pdf-viewer/types";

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
};

type AutosaveScope = {
  apiUrl: string;
  backendDocumentId: string;
};

type AutosaveEntry = {
  debounceTimer: number | null;
  dirty: boolean;
  failedScope: AutosaveScope | null;
  saving: AutosaveAttempt | null;
};

type SaveAnnotatedPdfMutationVariables = {
  apiUrl: string;
  backendDocumentId: string;
  file: File;
  signal: AbortSignal;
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
  backendDocumentId,
  exportApi,
  isCurrent,
  viewerDocumentId,
}: {
  annotation: AnnotationCapability;
  backendDocumentId: string;
  exportApi: ExportCapability;
  isCurrent: () => boolean;
  viewerDocumentId: string;
}): Promise<File> {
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
  return file;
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
  const saveAnnotatedPdfMutation = useMutation({
    mutationFn: ({
      apiUrl: requestApiUrl,
      backendDocumentId,
      file,
      signal,
    }: SaveAnnotatedPdfMutationVariables) =>
      saveAnnotatedDocumentPdf(requestApiUrl, backendDocumentId, file, {
        signal,
      }),
    retry: false,
  });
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
        dirty: false,
        failedScope: null,
        saving: null,
      };
      autosaveEntriesRef.current.set(viewerDocumentId, entry);
    }
    return entry;
  }, []);

  const isBlockedForCurrentBackend = useCallback(
    (entry: AutosaveEntry, viewerDocumentId: string) => {
      if (!entry.failedScope) {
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
        apiUrlRef.current === entry.failedScope.apiUrl &&
        currentBackendDocumentId === entry.failedScope.backendDocumentId
      );
    },
    [localUploadBackendDocumentIdsRef, viewerDocumentsRef],
  );

  const scheduleAutosave = useCallback(
    (viewerDocumentId: string) => {
      const entry = autosaveEntriesRef.current.get(viewerDocumentId);
      if (
        !entry ||
        !entry.dirty ||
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
        !entry.dirty ||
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
      entry.dirty = false;
      entry.failedScope = null;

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

        const file = await saveAnnotatedPdfForViewerDocument({
          annotation: capabilities.annotation,
          backendDocumentId: attempt.backendDocumentId,
          exportApi: capabilities.exportApi,
          isCurrent,
          viewerDocumentId,
        });
        throwIfNotCurrent(isCurrent);

        await saveAnnotatedPdfMutation.mutateAsync({
          apiUrl: attempt.apiUrl,
          backendDocumentId: attempt.backendDocumentId,
          file,
          signal: attempt.controller.signal,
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

        const hadLaterEdit = entry.dirty;
        entry.dirty = true;
        const message = saveFailureMessage(error);
        if (!hadLaterEdit) {
          entry.failedScope = {
            apiUrl: attempt.apiUrl,
            backendDocumentId: attempt.backendDocumentId,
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

        if (!savedCurrentAttempt) {
          entry.dirty = true;
        } else if (!entry.dirty) {
          entry.failedScope = null;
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
        if (entry.dirty && hasCurrentBackendDocumentId) {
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
      saveAnnotatedPdfMutation,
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

  useEffect(() => {
    const openDocumentIds = new Set(viewerState.openDocumentIds);
    for (const viewerDocumentId of autosaveEntriesRef.current.keys()) {
      if (!openDocumentIds.has(viewerDocumentId)) {
        clearAnnotationAutosaveState(viewerDocumentId);
      }
    }
  }, [clearAnnotationAutosaveState, viewerState.openDocumentIds]);

  useEffect(() => () => clearAutosaveTimers(), [clearAutosaveTimers]);

  const markDocumentAnnotationsDirty = useCallback(
    (viewerDocumentId: string) => {
      if (!annotationAutosaveRef.current) return;
      const entry = getOrCreateEntry(viewerDocumentId);
      entry.dirty = true;
      entry.failedScope = null;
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

      if (!entry.dirty || entry.saving || entry.debounceTimer !== null) {
        continue;
      }

      if (entry.failedScope) {
        if (
          !currentBackendDocumentId ||
          (entry.failedScope.apiUrl === apiUrlRef.current &&
            entry.failedScope.backendDocumentId === currentBackendDocumentId)
        ) {
          continue;
        }
        entry.failedScope = null;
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
    scheduleAnnotationAutosave: markDocumentAnnotationsDirty,
  };
}

function throwIfNotCurrent(isCurrent: () => boolean): void {
  if (!isCurrent()) {
    throw new StaleAutosaveError();
  }
}
