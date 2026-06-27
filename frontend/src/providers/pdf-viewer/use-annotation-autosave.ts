import {
  useCallback,
  useEffect,
  useRef,
  type Dispatch,
  type RefObject,
  type SetStateAction,
} from "react";
import { flushSync } from "react-dom";
import { toast } from "sonner";

import { saveAnnotatedDocumentPdf } from "@/lib/backend-api";
import { logApiError } from "@/lib/frontend-logger";
import {
  applyAnnotationChanged,
  applyAnnotationSaveStartFailed,
  applyAnnotationSaveSucceeded,
  backendDocumentIdForViewerDocument,
  hasPendingAnnotationSave as selectHasPendingAnnotationSave,
  isPersistableViewerDocument,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import {
  planAnnotationSaveFailedCompletion,
  planAnnotationSaveStart,
  type AnnotationSaveFailureCompletionCommand,
} from "@/lib/pdf-viewer-transition-planning";
import {
  ANNOTATION_AUTOSAVE_CAPABILITY_ERROR,
  requireAnnotationAutosaveCapabilities,
  taskToPromise,
  type AnnotationCapability,
  type ExportCapability,
} from "./embedpdf-capabilities";
import type {
  ClearDocumentHighlightsTarget,
  ViewerHighlightAnnotationRef,
} from "./types";

const ANNOTATION_AUTOSAVE_DELAY_MS = 900;

interface UseAnnotationAutosaveOptions {
  annotationRef: RefObject<AnnotationCapability | null>;
  apiUrl: string;
  clearDocumentHighlights: (target: ClearDocumentHighlightsTarget) => void;
  exportRef: RefObject<ExportCapability | null>;
  highlightRefs: RefObject<Record<string, ViewerHighlightAnnotationRef[]>>;
  restoreDocumentHighlights: (
    documentId: string,
    refs: ViewerHighlightAnnotationRef[],
  ) => void;
  setViewerState: Dispatch<SetStateAction<ViewerState>>;
  viewerState: ViewerState;
  viewerDocumentsRef: RefObject<ViewerState["documents"]>;
}

interface BackendAnnotationSaveFailureOptions {
  error: unknown;
  expectedBackendDocumentId: string;
  operationId: string;
  setViewerState: Dispatch<SetStateAction<ViewerState>>;
  viewerDocumentId: string;
}

function matchesExpectedBackendDocument(
  document: ViewerState["documents"][string] | undefined,
  expectedBackendDocumentId: string,
): document is NonNullable<ViewerState["documents"][string]> {
  return (
    isPersistableViewerDocument(document) &&
    backendDocumentIdForViewerDocument(document) === expectedBackendDocumentId
  );
}

function matchesExpectedAnnotationSaveOperation(
  document: ViewerState["documents"][string] | undefined,
  expectedBackendDocumentId: string,
  operationId: string,
): boolean {
  return (
    matchesExpectedBackendDocument(document, expectedBackendDocumentId) &&
    document.annotationSave.status === "saving" &&
    document.annotationSave.operationId === operationId
  );
}

export function reportAnnotationSaveFailure(
  options: BackendAnnotationSaveFailureOptions,
): void {
  const {
    error,
    expectedBackendDocumentId,
    operationId,
    setViewerState,
    viewerDocumentId,
  } = options;
  let command: AnnotationSaveFailureCompletionCommand | null = null;
  flushSync(() => {
    setViewerState((current) => {
      const plan = planAnnotationSaveFailedCompletion(
        current,
        viewerDocumentId,
        expectedBackendDocumentId,
        operationId,
      );
      command = plan.command;
      return plan.nextState;
    });
  });
  if (!command) {
    return;
  }
  logApiError("Failed to save document annotations", error);
  const message =
    error instanceof Error ? error.message : "Annotation save failed.";
  toast.error("Annotation save failed", { description: message });
}

interface AnnotationAutosaveInvariantFailureOptions {
  expectedBackendDocumentId: string;
  operationId: string;
  setViewerState: Dispatch<SetStateAction<ViewerState>>;
  viewerDocumentId: string;
}

export function reportAnnotationAutosaveInvariantFailure({
  expectedBackendDocumentId,
  operationId,
  setViewerState,
  viewerDocumentId,
}: AnnotationAutosaveInvariantFailureOptions): void {
  const error = new Error(ANNOTATION_AUTOSAVE_CAPABILITY_ERROR);
  logApiError(ANNOTATION_AUTOSAVE_CAPABILITY_ERROR, error);
  setViewerState((current) =>
    matchesExpectedAnnotationSaveOperation(
      current.documents[viewerDocumentId],
      expectedBackendDocumentId,
      operationId,
    )
      ? applyAnnotationSaveStartFailed(current, viewerDocumentId)
      : current,
  );
  toast.error("Annotation autosave unavailable", {
    description: ANNOTATION_AUTOSAVE_CAPABILITY_ERROR,
  });
}

async function saveDocumentAnnotationsForAutosave({
  annotation,
  apiUrl,
  backendDocumentId,
  exportApi,
  operationId,
  setViewerState,
  viewerDocumentId,
}: {
  annotation: AnnotationCapability;
  apiUrl: string;
  backendDocumentId: string;
  exportApi: ExportCapability;
  operationId: string;
  setViewerState: Dispatch<SetStateAction<ViewerState>>;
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
  const metadata = await saveAnnotatedDocumentPdf(
    apiUrl,
    backendDocumentId,
    file,
  );

  setViewerState((current) =>
    matchesExpectedAnnotationSaveOperation(
      current.documents[viewerDocumentId],
      backendDocumentId,
      operationId,
    )
      ? applyAnnotationSaveSucceeded(
          current,
          viewerDocumentId,
          metadata.annotation_revision,
        )
      : current,
  );
}

export function useAnnotationAutosave({
  annotationRef,
  apiUrl,
  clearDocumentHighlights,
  exportRef,
  highlightRefs,
  restoreDocumentHighlights,
  setViewerState,
  viewerState,
  viewerDocumentsRef,
}: UseAnnotationAutosaveOptions) {
  const autosaveTimersRef = useRef<Record<string, number>>({});
  const startedAnnotationSaveOperationsRef = useRef<Set<string>>(new Set());

  const clearAutosaveTimers = useCallback(() => {
    Object.values(autosaveTimersRef.current).forEach((timerId) =>
      window.clearTimeout(timerId),
    );
    autosaveTimersRef.current = {};
  }, []);

  const clearAnnotationAutosaveState = useCallback((documentId: string) => {
    const autosaveTimer = autosaveTimersRef.current[documentId];
    if (autosaveTimer) {
      window.clearTimeout(autosaveTimer);
      delete autosaveTimersRef.current[documentId];
    }
  }, []);

  const hasPendingAnnotationSave = useCallback(
    (documentId: string): boolean =>
      selectHasPendingAnnotationSave(
        { documents: viewerDocumentsRef.current },
        documentId,
      ),
    [viewerDocumentsRef],
  );

  const requestAnnotationSave = useCallback(
    (viewerDocumentId: string) => {
      const viewerDocument = viewerDocumentsRef.current[viewerDocumentId];
      const backendDocumentId =
        backendDocumentIdForViewerDocument(viewerDocument);
      const operationId = crypto.randomUUID();
      setViewerState(
        (current) =>
          planAnnotationSaveStart(
            current,
            viewerDocumentId,
            backendDocumentId,
            operationId,
          ).nextState,
      );
    },
    [setViewerState, viewerDocumentsRef],
  );

  const startAnnotationSaveOperation = useCallback(
    async (
      viewerDocumentId: string,
      backendDocumentId: string,
      operationId: string,
    ) => {
      let transientRefs: ViewerHighlightAnnotationRef[] = [];
      let clearedTransientHighlights = false;
      try {
        let capabilities: {
          annotation: AnnotationCapability;
          exportApi: ExportCapability;
        };
        try {
          capabilities = requireAnnotationAutosaveCapabilities(
            exportRef.current,
            annotationRef.current,
          );
        } catch (error) {
          if (
            error instanceof Error &&
            error.message === ANNOTATION_AUTOSAVE_CAPABILITY_ERROR
          ) {
            reportAnnotationAutosaveInvariantFailure({
              expectedBackendDocumentId: backendDocumentId,
              operationId,
              setViewerState,
              viewerDocumentId,
            });
          } else {
            throw error;
          }
          return;
        }

        transientRefs = highlightRefs.current[viewerDocumentId] ?? [];
        if (transientRefs.length) {
          clearDocumentHighlights({
            type: "viewer",
            viewerDocumentId,
          });
          clearedTransientHighlights = true;
        }

        try {
          await saveDocumentAnnotationsForAutosave({
            annotation: capabilities.annotation,
            apiUrl,
            backendDocumentId,
            exportApi: capabilities.exportApi,
            operationId,
            setViewerState,
            viewerDocumentId,
          });
        } catch (error) {
          reportAnnotationSaveFailure({
            error,
            expectedBackendDocumentId: backendDocumentId,
            operationId,
            setViewerState,
            viewerDocumentId,
          });
        }
      } finally {
        startedAnnotationSaveOperationsRef.current.delete(operationId);
        if (clearedTransientHighlights) {
          restoreDocumentHighlights(viewerDocumentId, transientRefs);
        }
      }
    },
    [
      annotationRef,
      apiUrl,
      clearDocumentHighlights,
      exportRef,
      highlightRefs,
      restoreDocumentHighlights,
      setViewerState,
    ],
  );

  useEffect(() => {
    for (const [viewerDocumentId, document] of Object.entries(
      viewerState.documents,
    )) {
      if (document.annotationSave.status === "saving") {
        const operationId = document.annotationSave.operationId;
        if (
          !isPersistableViewerDocument(document) ||
          startedAnnotationSaveOperationsRef.current.has(operationId)
        ) {
          continue;
        }
        const backendDocumentId = backendDocumentIdForViewerDocument(document);
        if (!backendDocumentId) {
          continue;
        }
        startedAnnotationSaveOperationsRef.current.add(operationId);
        void startAnnotationSaveOperation(
          viewerDocumentId,
          backendDocumentId,
          operationId,
        );
        continue;
      }

      if (
        document.annotationSave.status !== "queued" ||
        !isPersistableViewerDocument(document)
      ) {
        continue;
      }
      const autosaveTimer = autosaveTimersRef.current[viewerDocumentId];
      if (autosaveTimer) {
        window.clearTimeout(autosaveTimer);
        delete autosaveTimersRef.current[viewerDocumentId];
      }
      requestAnnotationSave(viewerDocumentId);
    }
  }, [
    requestAnnotationSave,
    startAnnotationSaveOperation,
    viewerState.documents,
  ]);

  const scheduleAnnotationAutosave = useCallback(
    (documentId: string) => {
      setViewerState((current) => applyAnnotationChanged(current, documentId));
      const existing = autosaveTimersRef.current[documentId];
      if (existing) {
        window.clearTimeout(existing);
      }
      autosaveTimersRef.current[documentId] = window.setTimeout(() => {
        delete autosaveTimersRef.current[documentId];
        requestAnnotationSave(documentId);
      }, ANNOTATION_AUTOSAVE_DELAY_MS);
    },
    [requestAnnotationSave, setViewerState],
  );

  return {
    clearAnnotationAutosaveState,
    clearAutosaveTimers,
    hasPendingAnnotationSave,
    scheduleAnnotationAutosave,
  };
}
