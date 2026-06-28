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

interface UseAnnotationAutosaveOptions {
  annotationAutosaveRef: RefObject<AnnotationAutosaveCapabilities | null>;
  apiUrl: string;
  clearDocumentHighlights: (target: ClearDocumentHighlightsTarget) => void;
  highlightRefs: RefObject<Record<string, ViewerHighlightAnnotationRef[]>>;
  restoreDocumentHighlights: (
    documentId: string,
    refs: ViewerHighlightAnnotationRef[],
  ) => void;
  viewerState: ViewerState;
  viewerDocumentsRef: RefObject<ViewerState["documents"]>;
}

type AutosaveEntry = {
  debounceTimer: number | null;
  dirty: boolean;
  lastError: string | null;
  saving: boolean;
};

function saveFailureMessage(error: unknown): string {
  return error instanceof Error ? error.message : "Annotation save failed.";
}

function isSameBackendDocument(
  documents: ViewerState["documents"],
  viewerDocumentId: string,
  expectedBackendDocumentId: string,
): boolean {
  return (
    backendDocumentIdForViewerDocument(documents[viewerDocumentId]) ===
    expectedBackendDocumentId
  );
}

async function saveAnnotatedPdfForViewerDocument({
  annotation,
  apiUrl,
  backendDocumentId,
  exportApi,
  viewerDocumentId,
}: {
  annotation: AnnotationCapability;
  apiUrl: string;
  backendDocumentId: string;
  exportApi: ExportCapability;
  viewerDocumentId: string;
}): Promise<void> {
  const annotationScope = annotation.forDocument(viewerDocumentId);
  if (annotationScope.commit) {
    await taskToPromise(annotationScope.commit());
  }

  const exportScope = exportApi.forDocument?.(viewerDocumentId) ?? exportApi;
  const arrayBuffer = await taskToPromise(exportScope.saveAsCopy());
  const file = new File(
    [new Blob([arrayBuffer], { type: "application/pdf" })],
    `${backendDocumentId}-annotated.pdf`,
    { type: "application/pdf" },
  );
  await saveAnnotatedDocumentPdf(apiUrl, backendDocumentId, file);
}

export function useAnnotationAutosave({
  annotationAutosaveRef,
  apiUrl,
  clearDocumentHighlights,
  highlightRefs,
  restoreDocumentHighlights,
  viewerState,
  viewerDocumentsRef,
}: UseAnnotationAutosaveOptions) {
  const autosaveEntriesRef = useRef<Map<string, AutosaveEntry>>(new Map());
  const runAutosaveRef = useRef<
    (viewerDocumentId: string, entry: AutosaveEntry) => void
  >(() => undefined);

  const clearEntryTimer = useCallback((entry: AutosaveEntry) => {
    if (entry.debounceTimer !== null) {
      window.clearTimeout(entry.debounceTimer);
      entry.debounceTimer = null;
    }
  }, []);

  const getOrCreateEntry = useCallback((viewerDocumentId: string) => {
    let entry = autosaveEntriesRef.current.get(viewerDocumentId);
    if (!entry) {
      entry = {
        debounceTimer: null,
        dirty: false,
        lastError: null,
        saving: false,
      };
      autosaveEntriesRef.current.set(viewerDocumentId, entry);
    }
    return entry;
  }, []);

  const scheduleAutosave = useCallback(
    (viewerDocumentId: string) => {
      const entry = autosaveEntriesRef.current.get(viewerDocumentId);
      if (!entry || entry.saving || entry.debounceTimer !== null) {
        return;
      }

      entry.debounceTimer = window.setTimeout(() => {
        entry.debounceTimer = null;
        runAutosaveRef.current(viewerDocumentId, entry);
      }, ANNOTATION_AUTOSAVE_DELAY_MS);
    },
    [],
  );

  const runAutosave = useCallback(
    async (viewerDocumentId: string, entry: AutosaveEntry) => {
      if (entry.saving) {
        return;
      }
      const capabilities = annotationAutosaveRef.current;
      if (!capabilities) {
        return;
      }

      const backendDocumentId = backendDocumentIdForViewerDocument(
        viewerDocumentsRef.current[viewerDocumentId],
      );
      if (!backendDocumentId) {
        entry.dirty = true;
        return;
      }

      clearEntryTimer(entry);
      entry.saving = true;
      entry.dirty = false;

      const transientRefs = highlightRefs.current[viewerDocumentId] ?? [];
      const clearedTransientHighlights = transientRefs.length > 0;
      if (clearedTransientHighlights) {
        clearDocumentHighlights({
          type: "viewer",
          viewerDocumentId,
        });
      }

      try {
        await saveAnnotatedPdfForViewerDocument({
          annotation: capabilities.annotation,
          apiUrl,
          backendDocumentId,
          exportApi: capabilities.exportApi,
          viewerDocumentId,
        });

        if (
          autosaveEntriesRef.current.get(viewerDocumentId) !== entry ||
          !isSameBackendDocument(
            viewerDocumentsRef.current,
            viewerDocumentId,
            backendDocumentId,
          )
        ) {
          return;
        }

        entry.lastError = null;
      } catch (error) {
        if (
          autosaveEntriesRef.current.get(viewerDocumentId) !== entry ||
          !isSameBackendDocument(
            viewerDocumentsRef.current,
            viewerDocumentId,
            backendDocumentId,
          )
        ) {
          return;
        }

        const message = saveFailureMessage(error);
        entry.dirty = true;
        entry.lastError = message;
        logApiError("Failed to save document annotations", error);
        toast.error("Annotation save failed", { description: message });
      } finally {
        const sameEntry =
          autosaveEntriesRef.current.get(viewerDocumentId) === entry;
        const stillCurrent =
          sameEntry &&
          isSameBackendDocument(
            viewerDocumentsRef.current,
            viewerDocumentId,
            backendDocumentId,
          );
        if (clearedTransientHighlights && stillCurrent) {
          restoreDocumentHighlights(viewerDocumentId, transientRefs);
        }
        if (sameEntry && !stillCurrent) {
          entry.saving = false;
          entry.dirty = true;
          if (
            backendDocumentIdForViewerDocument(
              viewerDocumentsRef.current[viewerDocumentId],
            )
          ) {
            scheduleAutosave(viewerDocumentId);
          }
          return;
        }
        if (!stillCurrent) {
          return;
        }

        entry.saving = false;
        if (entry.dirty) {
          scheduleAutosave(viewerDocumentId);
        }
      }
    },
    [
      annotationAutosaveRef,
      apiUrl,
      clearDocumentHighlights,
      clearEntryTimer,
      highlightRefs,
      restoreDocumentHighlights,
      viewerDocumentsRef,
    ],
  );

  runAutosaveRef.current = (viewerDocumentId, entry) => {
    void runAutosave(viewerDocumentId, entry);
  };

  const clearAutosaveTimers = useCallback(() => {
    for (const entry of autosaveEntriesRef.current.values()) {
      clearEntryTimer(entry);
    }
    autosaveEntriesRef.current.clear();
  }, [clearEntryTimer]);

  const clearAnnotationAutosaveState = useCallback(
    (documentId: string) => {
      const entry = autosaveEntriesRef.current.get(documentId);
      if (!entry) {
        return;
      }
      clearEntryTimer(entry);
      autosaveEntriesRef.current.delete(documentId);
    },
    [clearEntryTimer],
  );

  const hasPendingAnnotationSave = useCallback((documentId: string): boolean => {
    const entry = autosaveEntriesRef.current.get(documentId);
    return entry ? entry.dirty || entry.saving : false;
  }, []);

  const markDocumentAnnotationsDirty = useCallback(
    (viewerDocumentId: string) => {
      if (!annotationAutosaveRef.current) return;
      const entry = getOrCreateEntry(viewerDocumentId);
      entry.dirty = true;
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
    for (const viewerDocumentId of Object.keys(viewerState.documents)) {
      const entry = autosaveEntriesRef.current.get(viewerDocumentId);
      if (!entry?.dirty || entry.saving || entry.debounceTimer !== null) {
        continue;
      }
      if (
        backendDocumentIdForViewerDocument(
          viewerDocumentsRef.current[viewerDocumentId],
        )
      ) {
        scheduleAutosave(viewerDocumentId);
      }
    }
  }, [scheduleAutosave, viewerDocumentsRef, viewerState.documents]);

  return {
    clearAnnotationAutosaveState,
    clearAutosaveTimers,
    hasPendingAnnotationSave,
    scheduleAnnotationAutosave: markDocumentAnnotationsDirty,
  };
}
