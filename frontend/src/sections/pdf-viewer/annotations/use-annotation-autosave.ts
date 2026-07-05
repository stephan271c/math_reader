import { useMutation } from "@tanstack/react-query";
import { useCallback, useEffect, useRef } from "react";
import { toast } from "sonner";

import { saveAnnotatedDocumentPdf } from "@/lib/backend-api";
import { logApiError } from "@/lib/frontend-logger";
import type { ViewerState } from "@/lib/pdf-viewer-state";
import type {
  AnnotationAutosaveAdapterPort,
  AnnotationAutosaveHandle,
  PdfAnnotationEvent,
} from "@/sections/pdf-viewer/adapter/types";
import type { ViewerDocumentIdentityResolver } from "@/sections/pdf-viewer/pdf-viewer-document-identity";
import type { WithTransientHighlightsSuspended } from "@/sections/pdf-viewer/highlights/use-transient-highlights";
import {
  annotationAutosaveAttempt,
  annotationAutosaveAttemptIsCurrent,
  annotationAutosaveCanStart,
  annotationAutosaveDebounceTimer,
  annotationAutosaveDocumentIsTracked,
  annotationAutosaveIsSaving,
  annotationAutosaveShouldSchedule,
  cleanAnnotationAutosaveDocumentState,
  clearAnnotationAutosaveDebounce,
  completeAnnotationAutosaveAttempt,
  consumeAnnotationAutosaveDebounce,
  markAnnotationAutosaveDebouncing,
  markAnnotationAutosaveDirty,
  startAnnotationAutosaveAttempt,
  type AnnotationAutosaveAttempt,
  type AnnotationAutosaveDocumentState,
} from "./annotation-autosave-lifecycle";

const ANNOTATION_AUTOSAVE_DELAY_MS = 900;

interface UseAnnotationAutosaveOptions {
  annotationAutosavePort: AnnotationAutosaveAdapterPort;
  apiUrl: string;
  viewerIdentity: ViewerDocumentIdentityResolver;
  viewerState: ViewerState;
  withTransientHighlightsSuspended: WithTransientHighlightsSuspended;
}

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
  viewerIdentity,
  viewerState,
  withTransientHighlightsSuspended,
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
  const autosaveStateByDocumentRef = useRef<
    Map<string, AnnotationAutosaveDocumentState>
  >(new Map());
  const apiUrlRef = useRef(apiUrl);
  const runAutosaveRef = useRef<(viewerDocumentId: string) => void>(
    () => undefined,
  );
  apiUrlRef.current = apiUrl;

  const documentAutosaveState = useCallback(
    (viewerDocumentId: string): AnnotationAutosaveDocumentState =>
      autosaveStateByDocumentRef.current.get(viewerDocumentId) ??
      cleanAnnotationAutosaveDocumentState(),
    [],
  );

  const commitDocumentAutosaveState = useCallback(
    (
      viewerDocumentId: string,
      state: AnnotationAutosaveDocumentState,
    ) => {
      if (!annotationAutosaveDocumentIsTracked(state)) {
        autosaveStateByDocumentRef.current.delete(viewerDocumentId);
        return;
      }
      autosaveStateByDocumentRef.current.set(viewerDocumentId, state);
    },
    [],
  );

  const clearDebounceTimer = useCallback(
    (viewerDocumentId: string) => {
      const state = documentAutosaveState(viewerDocumentId);
      const timer = annotationAutosaveDebounceTimer(state);
      if (timer !== null) {
        window.clearTimeout(timer);
        commitDocumentAutosaveState(
          viewerDocumentId,
          clearAnnotationAutosaveDebounce(state),
        );
      }
    },
    [commitDocumentAutosaveState, documentAutosaveState],
  );

  const abortInFlightSave = useCallback((viewerDocumentId: string) => {
    annotationAutosaveAttempt(
      documentAutosaveState(viewerDocumentId),
    )?.controller.abort();
  }, [documentAutosaveState]);

  const scheduleAutosave = useCallback(
    (viewerDocumentId: string) => {
      const state = documentAutosaveState(viewerDocumentId);
      if (!annotationAutosaveShouldSchedule(state)) {
        return;
      }

      const timer = window.setTimeout(() => {
        commitDocumentAutosaveState(
          viewerDocumentId,
          consumeAnnotationAutosaveDebounce(
            documentAutosaveState(viewerDocumentId),
          ),
        );
        runAutosaveRef.current(viewerDocumentId);
      }, ANNOTATION_AUTOSAVE_DELAY_MS);
      commitDocumentAutosaveState(
        viewerDocumentId,
        markAnnotationAutosaveDebouncing(state, timer),
      );
    },
    [commitDocumentAutosaveState, documentAutosaveState],
  );

  const runAutosave = useCallback(
    async (viewerDocumentId: string) => {
      if (!annotationAutosaveCanStart(documentAutosaveState(viewerDocumentId))) {
        return;
      }
      const autosaveHandle = annotationAutosavePort.getAutosaveHandle();
      if (!autosaveHandle) {
        return;
      }

      const backendDocumentId =
        viewerIdentity.backendDocumentIdForViewerId(viewerDocumentId);
      if (!backendDocumentId) {
        return;
      }

      const attempt: AnnotationAutosaveAttempt = {
        apiUrl: apiUrlRef.current,
        backendDocumentId,
        controller: new AbortController(),
      };
      const isCurrent = () =>
        annotationAutosaveAttemptIsCurrent(
          documentAutosaveState(viewerDocumentId),
          attempt,
        ) &&
        apiUrlRef.current === attempt.apiUrl &&
        viewerIdentity.viewerDocumentMatchesBackendDocumentId(
          viewerDocumentId,
          attempt.backendDocumentId,
        );

      clearDebounceTimer(viewerDocumentId);
      abortInFlightSave(viewerDocumentId);
      const savingState = startAnnotationAutosaveAttempt(
        documentAutosaveState(viewerDocumentId),
        attempt,
      );
      if (!annotationAutosaveAttemptIsCurrent(savingState, attempt)) {
        return;
      }
      commitDocumentAutosaveState(viewerDocumentId, savingState);

      let savedCurrentAttempt = false;
      let canceledOrStale = false;

      try {
        throwIfNotCurrent(isCurrent);
        await withTransientHighlightsSuspended({
          isCurrent,
          run: async () => {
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
              canceledOrStale = true;
              return;
            }

            savedCurrentAttempt = true;
          },
          viewerDocumentId,
        });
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
        const currentState = documentAutosaveState(viewerDocumentId);
        if (!annotationAutosaveAttemptIsCurrent(currentState, attempt)) {
          return;
        }

        const nextState = completeAnnotationAutosaveAttempt(
          currentState,
          attempt,
          {
            canceledOrStale,
            savedCurrentAttempt,
          },
        );
        commitDocumentAutosaveState(viewerDocumentId, nextState);

        const hasCurrentBackendDocumentId = Boolean(
          viewerIdentity.backendDocumentIdForViewerId(viewerDocumentId),
        );
        if (
          annotationAutosaveShouldSchedule(nextState) &&
          hasCurrentBackendDocumentId
        ) {
          scheduleAutosave(viewerDocumentId);
        }
      }
    },
    [
      abortInFlightSave,
      annotationAutosavePort,
      clearDebounceTimer,
      commitDocumentAutosaveState,
      documentAutosaveState,
      scheduleAutosave,
      saveAnnotatedPdfMutation,
      viewerIdentity,
      withTransientHighlightsSuspended,
    ],
  );

  runAutosaveRef.current = (viewerDocumentId) => {
    void runAutosave(viewerDocumentId);
  };

  const clearAutosaveTimers = useCallback(() => {
    for (const state of autosaveStateByDocumentRef.current.values()) {
      const timer = annotationAutosaveDebounceTimer(state);
      if (timer !== null) {
        window.clearTimeout(timer);
      }
      annotationAutosaveAttempt(state)?.controller.abort();
    }
    autosaveStateByDocumentRef.current.clear();
  }, []);

  const clearAnnotationAutosaveState = useCallback(
    (documentId: string) => {
      const state = documentAutosaveState(documentId);
      const timer = annotationAutosaveDebounceTimer(state);
      if (timer !== null) {
        window.clearTimeout(timer);
      }
      annotationAutosaveAttempt(state)?.controller.abort();
      autosaveStateByDocumentRef.current.delete(documentId);
    },
    [documentAutosaveState],
  );

  useEffect(() => {
    const openDocumentIds = new Set(viewerState.openDocumentIds);
    const trackedDocumentIds = new Set(
      autosaveStateByDocumentRef.current.keys(),
    );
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
      const currentState = documentAutosaveState(viewerDocumentId);
      const timer = annotationAutosaveDebounceTimer(currentState);
      if (timer !== null) {
        window.clearTimeout(timer);
      }
      const dirtyState = markAnnotationAutosaveDirty(
        clearAnnotationAutosaveDebounce(currentState),
      );
      commitDocumentAutosaveState(viewerDocumentId, dirtyState);
      if (annotationAutosaveIsSaving(dirtyState)) {
        return;
      }
      scheduleAutosave(viewerDocumentId);
    },
    [
      annotationAutosavePort,
      commitDocumentAutosaveState,
      documentAutosaveState,
      scheduleAutosave,
    ],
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
      viewerIdentity.backendDocumentIdForViewerId(viewerDocumentId);

    for (const [
      viewerDocumentId,
      state,
    ] of autosaveStateByDocumentRef.current) {
      const attempt = annotationAutosaveAttempt(state);
      if (!attempt) {
        continue;
      }
      const currentBackendDocumentId =
        currentBackendDocumentIdFor(viewerDocumentId);
      if (
        attempt.apiUrl !== apiUrlRef.current ||
        attempt.backendDocumentId !== currentBackendDocumentId
      ) {
        abortInFlightSave(viewerDocumentId);
      }
    }

    for (const [
      viewerDocumentId,
      state,
    ] of autosaveStateByDocumentRef.current) {
      const currentBackendDocumentId =
        viewerIdentity.backendDocumentIdForViewerId(viewerDocumentId);

      if (
        !currentBackendDocumentId ||
        !annotationAutosaveShouldSchedule(state)
      ) {
        continue;
      }

      scheduleAutosave(viewerDocumentId);
    }
  }, [
    abortInFlightSave,
    apiUrl,
    scheduleAutosave,
    viewerIdentity,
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
