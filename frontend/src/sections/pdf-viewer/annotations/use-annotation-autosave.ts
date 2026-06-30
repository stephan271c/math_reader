import { useMutation } from "@tanstack/react-query";
import { useCallback, useEffect, useRef, type RefObject } from "react";
import { toast } from "sonner";

import { saveAnnotatedDocumentPdf } from "@/lib/backend-api";
import { logApiError } from "@/lib/frontend-logger";
import {
  backendDocumentIdForViewerDocument,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import type {
  AnnotationAutosaveAdapterPort,
  AnnotationAutosaveHandle,
  PdfAnnotationEvent,
} from "@/sections/pdf-viewer/adapter/types";
import type {
  ClearDocumentHighlightsTarget,
  ViewerHighlightAnnotationRef,
} from "@/sections/pdf-viewer/pdf-viewer-facade-types";

const ANNOTATION_AUTOSAVE_DELAY_MS = 900;
const EMPTY_LOCAL_UPLOAD_BACKEND_DOCUMENT_IDS_REF = {
  current: {},
} satisfies RefObject<Record<string, string>>;

interface UseAnnotationAutosaveOptions {
  annotationAutosavePort: AnnotationAutosaveAdapterPort;
  apiUrl: string;
  clearDocumentHighlights: (target: ClearDocumentHighlightsTarget) => void;
  highlightRefs: RefObject<Record<string, ViewerHighlightAnnotationRef[]>>;
  localUploadBackendDocumentIdsRef?: RefObject<Record<string, string>>;
  restoreDocumentHighlights: (
    documentId: string,
    refs: ViewerHighlightAnnotationRef[],
  ) => void;
  viewerState: ViewerState;
  getViewerDocuments: () => ViewerState["documents"];
}

type AutosaveAttempt = {
  apiUrl: string;
  backendDocumentId: string;
  controller: AbortController;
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
  autosaveHandle,
  backendDocumentId,
  isCurrent,
  viewerDocumentId,
}: {
  autosaveHandle: AnnotationAutosaveHandle;
  backendDocumentId: string;
  isCurrent: () => boolean;
  viewerDocumentId: string;
}): Promise<File> {
  const throwIfStale = () => {
    if (!isCurrent()) {
      throw new StaleAutosaveError();
    }
  };

  throwIfStale();
  await autosaveHandle.commitAnnotations(viewerDocumentId);
  throwIfStale();
  const arrayBuffer = await autosaveHandle.exportAnnotatedPdf(viewerDocumentId);
  throwIfStale();
  const file = new File(
    [new Blob([arrayBuffer], { type: "application/pdf" })],
    `${backendDocumentId}-annotated.pdf`,
    { type: "application/pdf" },
  );
  return file;
}

export function useAnnotationAutosave({
  annotationAutosavePort,
  apiUrl,
  clearDocumentHighlights,
  highlightRefs,
  localUploadBackendDocumentIdsRef = EMPTY_LOCAL_UPLOAD_BACKEND_DOCUMENT_IDS_REF,
  restoreDocumentHighlights,
  getViewerDocuments,
  viewerState,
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
  const debounceTimersRef = useRef<Map<string, number>>(new Map());
  const dirtyDocumentIdsRef = useRef<Set<string>>(new Set());
  const inFlightAttemptsRef = useRef<Map<string, AutosaveAttempt>>(new Map());
  const apiUrlRef = useRef(apiUrl);
  const runAutosaveRef = useRef<(viewerDocumentId: string) => void>(
    () => undefined,
  );
  apiUrlRef.current = apiUrl;

  const clearDebounceTimer = useCallback((viewerDocumentId: string) => {
    const timer = debounceTimersRef.current.get(viewerDocumentId);
    if (timer !== undefined) {
      window.clearTimeout(timer);
      debounceTimersRef.current.delete(viewerDocumentId);
    }
  }, []);

  const abortInFlightSave = useCallback((viewerDocumentId: string) => {
    inFlightAttemptsRef.current.get(viewerDocumentId)?.controller.abort();
  }, []);

  const scheduleAutosave = useCallback((viewerDocumentId: string) => {
    if (
      !dirtyDocumentIdsRef.current.has(viewerDocumentId) ||
      inFlightAttemptsRef.current.has(viewerDocumentId) ||
      debounceTimersRef.current.has(viewerDocumentId)
    ) {
      return;
    }

    const timer = window.setTimeout(() => {
      debounceTimersRef.current.delete(viewerDocumentId);
      runAutosaveRef.current(viewerDocumentId);
    }, ANNOTATION_AUTOSAVE_DELAY_MS);
    debounceTimersRef.current.set(viewerDocumentId, timer);
  }, []);

  const runAutosave = useCallback(
    async (viewerDocumentId: string) => {
      if (
        inFlightAttemptsRef.current.has(viewerDocumentId) ||
        !dirtyDocumentIdsRef.current.has(viewerDocumentId)
      ) {
        return;
      }
      const autosaveHandle = annotationAutosavePort.getAutosaveHandle();
      if (!autosaveHandle) {
        return;
      }

      const backendDocumentId = backendDocumentIdForViewerDocument(
        getViewerDocuments()[viewerDocumentId],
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
        inFlightAttemptsRef.current.get(viewerDocumentId) === attempt &&
        apiUrlRef.current === attempt.apiUrl &&
        isSameBackendDocument(
          getViewerDocuments(),
          localUploadBackendDocumentIdsRef.current,
          viewerDocumentId,
          attempt.backendDocumentId,
        );

      clearDebounceTimer(viewerDocumentId);
      abortInFlightSave(viewerDocumentId);
      inFlightAttemptsRef.current.set(viewerDocumentId, attempt);
      dirtyDocumentIdsRef.current.delete(viewerDocumentId);

      const transientRefs = highlightRefs.current[viewerDocumentId] ?? [];
      const clearedTransientHighlights = transientRefs.length > 0;
      let savedCurrentAttempt = false;
      let canceledOrStale = false;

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
          autosaveHandle,
          backendDocumentId: attempt.backendDocumentId,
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
          canceledOrStale = true;
          return;
        }

        const message = saveFailureMessage(error);
        logApiError("Failed to save document annotations", error);
        toast.error("Annotation save failed", { description: message });
      } finally {
        const sameAttempt =
          inFlightAttemptsRef.current.get(viewerDocumentId) === attempt;
        const stillCurrent = isCurrent();
        if (clearedTransientHighlights && stillCurrent) {
          restoreDocumentHighlights(viewerDocumentId, transientRefs);
        }
        if (!sameAttempt) {
          return;
        }

        inFlightAttemptsRef.current.delete(viewerDocumentId);
        if (!savedCurrentAttempt && canceledOrStale) {
          dirtyDocumentIdsRef.current.add(viewerDocumentId);
        }

        const hasCurrentBackendDocumentId = Boolean(
          backendDocumentIdForViewerDocument(
            getViewerDocuments()[viewerDocumentId],
            {
              localUploadBackendDocumentIds:
                localUploadBackendDocumentIdsRef.current,
            },
          ),
        );
        if (
          dirtyDocumentIdsRef.current.has(viewerDocumentId) &&
          hasCurrentBackendDocumentId
        ) {
          scheduleAutosave(viewerDocumentId);
        }
      }
    },
    [
      abortInFlightSave,
      annotationAutosavePort,
      clearDocumentHighlights,
      clearDebounceTimer,
      highlightRefs,
      localUploadBackendDocumentIdsRef,
      restoreDocumentHighlights,
      scheduleAutosave,
      saveAnnotatedPdfMutation,
      getViewerDocuments,
    ],
  );

  runAutosaveRef.current = (viewerDocumentId) => {
    void runAutosave(viewerDocumentId);
  };

  const clearAutosaveTimers = useCallback(() => {
    for (const viewerDocumentId of debounceTimersRef.current.keys()) {
      clearDebounceTimer(viewerDocumentId);
    }
    for (const attempt of inFlightAttemptsRef.current.values()) {
      attempt.controller.abort();
    }
    dirtyDocumentIdsRef.current.clear();
    inFlightAttemptsRef.current.clear();
  }, [clearDebounceTimer]);

  const clearAnnotationAutosaveState = useCallback(
    (documentId: string) => {
      abortInFlightSave(documentId);
      clearDebounceTimer(documentId);
      dirtyDocumentIdsRef.current.delete(documentId);
      inFlightAttemptsRef.current.delete(documentId);
    },
    [abortInFlightSave, clearDebounceTimer],
  );

  useEffect(() => {
    const openDocumentIds = new Set(viewerState.openDocumentIds);
    const trackedDocumentIds = new Set([
      ...dirtyDocumentIdsRef.current,
      ...debounceTimersRef.current.keys(),
      ...inFlightAttemptsRef.current.keys(),
    ]);
    for (const viewerDocumentId of trackedDocumentIds) {
      if (!openDocumentIds.has(viewerDocumentId)) {
        clearAnnotationAutosaveState(viewerDocumentId);
      }
    }
  }, [clearAnnotationAutosaveState, viewerState.openDocumentIds]);

  useEffect(() => () => clearAutosaveTimers(), [clearAutosaveTimers]);

  const markDocumentAnnotationsDirty = useCallback(
    (viewerDocumentId: string) => {
      if (!annotationAutosavePort.getAutosaveHandle()) return;
      dirtyDocumentIdsRef.current.add(viewerDocumentId);
      clearDebounceTimer(viewerDocumentId);
      if (inFlightAttemptsRef.current.has(viewerDocumentId)) {
        return;
      }
      scheduleAutosave(viewerDocumentId);
    },
    [annotationAutosavePort, clearDebounceTimer, scheduleAutosave],
  );

  const handleAnnotationEvent = useCallback(
    (event: PdfAnnotationEvent, fallbackDocumentId?: string | null) => {
      if (event.type === "loaded") return;
      const custom =
        event.annotation?.custom ?? event.annotation?.object?.custom;
      if (custom?.transient) return;
      const eventDocumentId = event.documentId ?? fallbackDocumentId;
      if (!eventDocumentId) return;
      markDocumentAnnotationsDirty(eventDocumentId);
    },
    [markDocumentAnnotationsDirty],
  );

  useEffect(() => {
    const currentBackendDocumentIdFor = (viewerDocumentId: string) =>
      backendDocumentIdForViewerDocument(
        getViewerDocuments()[viewerDocumentId],
        {
          localUploadBackendDocumentIds:
            localUploadBackendDocumentIdsRef.current,
        },
      );

    for (const [viewerDocumentId, attempt] of inFlightAttemptsRef.current) {
      const currentBackendDocumentId =
        currentBackendDocumentIdFor(viewerDocumentId);
      if (
        attempt.apiUrl !== apiUrlRef.current ||
        attempt.backendDocumentId !== currentBackendDocumentId
      ) {
        abortInFlightSave(viewerDocumentId);
      }
    }

    for (const viewerDocumentId of dirtyDocumentIdsRef.current) {
      const currentBackendDocumentId = backendDocumentIdForViewerDocument(
        getViewerDocuments()[viewerDocumentId],
        {
          localUploadBackendDocumentIds:
            localUploadBackendDocumentIdsRef.current,
        },
      );

      if (
        !currentBackendDocumentId ||
        inFlightAttemptsRef.current.has(viewerDocumentId) ||
        debounceTimersRef.current.has(viewerDocumentId)
      ) {
        continue;
      }

      scheduleAutosave(viewerDocumentId);
    }
  }, [
    abortInFlightSave,
    apiUrl,
    localUploadBackendDocumentIdsRef,
    scheduleAutosave,
    getViewerDocuments,
    viewerState.documents,
  ]);

  return {
    handleAnnotationEvent,
  };
}

function throwIfNotCurrent(isCurrent: () => boolean): void {
  if (!isCurrent()) {
    throw new StaleAutosaveError();
  }
}
