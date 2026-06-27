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

interface AnnotationSaveOperationRecord {
  backendDocumentId: string;
  cancelled: boolean;
  capabilities: AnnotationAutosaveCapabilities;
  operationId: string;
  started: boolean;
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

async function saveDocumentAnnotationsForAutosave({
  annotation,
  apiUrl,
  backendDocumentId,
  exportApi,
  isCancelled,
  operationId,
  setViewerState,
  viewerDocumentId,
}: {
  annotation: AnnotationCapability;
  apiUrl: string;
  backendDocumentId: string;
  exportApi: ExportCapability;
  isCancelled: () => boolean;
  operationId: string;
  setViewerState: Dispatch<SetStateAction<ViewerState>>;
  viewerDocumentId: string;
}): Promise<void> {
  if (isCancelled()) {
    return;
  }
  const annotationScope = annotation.forDocument(viewerDocumentId);
  if (annotationScope.commit) {
    await taskToPromise(annotationScope.commit());
  }
  if (isCancelled()) {
    return;
  }
  const exportScope = exportApi.forDocument?.(viewerDocumentId) ?? exportApi;
  const arrayBuffer = await taskToPromise(exportScope.saveAsCopy());
  if (isCancelled()) {
    return;
  }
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
  if (isCancelled()) {
    return;
  }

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
  annotationAutosaveRef,
  apiUrl,
  clearDocumentHighlights,
  highlightRefs,
  restoreDocumentHighlights,
  setViewerState,
  viewerState,
  viewerDocumentsRef,
}: UseAnnotationAutosaveOptions) {
  const autosaveTimersRef = useRef<Record<string, number>>({});
  const annotationSaveOperationsRef = useRef<
    Map<string, AnnotationSaveOperationRecord>
  >(new Map());

  const cancelAnnotationSaveOperations = useCallback(
    (matches: (operation: AnnotationSaveOperationRecord) => boolean) => {
      for (const [operationId, operation] of annotationSaveOperationsRef.current) {
        if (!matches(operation)) {
          continue;
        }
        operation.cancelled = true;
        annotationSaveOperationsRef.current.delete(operationId);
      }
    },
    [],
  );

  const clearAutosaveTimers = useCallback(() => {
    Object.values(autosaveTimersRef.current).forEach((timerId) =>
      window.clearTimeout(timerId),
    );
    autosaveTimersRef.current = {};
    cancelAnnotationSaveOperations(() => true);
  }, [cancelAnnotationSaveOperations]);

  const clearAnnotationAutosaveState = useCallback(
    (documentId: string) => {
      const autosaveTimer = autosaveTimersRef.current[documentId];
      if (autosaveTimer) {
        window.clearTimeout(autosaveTimer);
        delete autosaveTimersRef.current[documentId];
      }
      cancelAnnotationSaveOperations(
        (operation) => operation.viewerDocumentId === documentId,
      );
    },
    [cancelAnnotationSaveOperations],
  );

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
      const capabilities = annotationAutosaveRef.current;
      if (!capabilities) return;
      const viewerDocument = viewerDocumentsRef.current[viewerDocumentId];
      const backendDocumentId =
        backendDocumentIdForViewerDocument(viewerDocument);
      const operationId = crypto.randomUUID();
      const operation =
        backendDocumentId === null
          ? null
          : {
              backendDocumentId,
              cancelled: false,
              capabilities,
              operationId,
              started: false,
              viewerDocumentId,
            };
      if (operation) {
        annotationSaveOperationsRef.current.set(operationId, operation);
      }
      setViewerState((current) => {
        if (operation?.cancelled) {
          return current;
        }
        const plan = planAnnotationSaveStart(
          current,
          viewerDocumentId,
          backendDocumentId,
          operationId,
        );
        if (!plan.command && operation) {
          operation.cancelled = true;
          annotationSaveOperationsRef.current.delete(operationId);
        }
        return plan.nextState;
      });
    },
    [annotationAutosaveRef, setViewerState, viewerDocumentsRef],
  );

  const startAnnotationSaveOperation = useCallback(
    async (operation: AnnotationSaveOperationRecord) => {
      let transientRefs: ViewerHighlightAnnotationRef[] = [];
      let clearedTransientHighlights = false;
      try {
        if (operation.cancelled) {
          return;
        }
        const { backendDocumentId, capabilities, operationId, viewerDocumentId } =
          operation;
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
            isCancelled: () => operation.cancelled,
            operationId,
            setViewerState,
            viewerDocumentId,
          });
        } catch (error) {
          if (operation.cancelled) {
            return;
          }
          reportAnnotationSaveFailure({
            error,
            expectedBackendDocumentId: backendDocumentId,
            operationId,
            setViewerState,
            viewerDocumentId,
          });
        }
      } finally {
        if (
          annotationSaveOperationsRef.current.get(operation.operationId) ===
          operation
        ) {
          annotationSaveOperationsRef.current.delete(operation.operationId);
        }
        if (clearedTransientHighlights && !operation.cancelled) {
          restoreDocumentHighlights(operation.viewerDocumentId, transientRefs);
        }
      }
    },
    [
      apiUrl,
      clearDocumentHighlights,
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
          !isPersistableViewerDocument(document)
        ) {
          continue;
        }
        const backendDocumentId = backendDocumentIdForViewerDocument(document);
        if (!backendDocumentId) {
          continue;
        }
        const operation = annotationSaveOperationsRef.current.get(operationId);
        if (!operation) {
          throw new Error(
            `Viewer state invariant violated: annotation save operation "${operationId}" for document "${viewerDocumentId}" is missing operation metadata.`,
          );
        }
        if (operation.started || operation.cancelled) {
          continue;
        }
        if (
          operation.viewerDocumentId !== viewerDocumentId ||
          operation.backendDocumentId !== backendDocumentId
        ) {
          throw new Error(
            `Viewer state invariant violated: annotation save operation "${operationId}" metadata does not match document "${viewerDocumentId}".`,
          );
        }
        operation.started = true;
        void startAnnotationSaveOperation(operation);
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
      if (!annotationAutosaveRef.current) return;
      setViewerState((current) => applyAnnotationChanged(current, documentId));
      const existing = autosaveTimersRef.current[documentId];
      if (existing) {
        window.clearTimeout(existing);
      }
      autosaveTimersRef.current[documentId] = window.setTimeout(() => {
        delete autosaveTimersRef.current[documentId];
        if (!annotationAutosaveRef.current) return;
        requestAnnotationSave(documentId);
      }, ANNOTATION_AUTOSAVE_DELAY_MS);
    },
    [annotationAutosaveRef, requestAnnotationSave, setViewerState],
  );

  return {
    clearAnnotationAutosaveState,
    clearAutosaveTimers,
    hasPendingAnnotationSave,
    scheduleAnnotationAutosave,
  };
}
