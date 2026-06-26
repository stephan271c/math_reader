import {
  useCallback,
  useEffect,
  useRef,
  type Dispatch,
  type RefObject,
  type SetStateAction,
} from "react";
import { toast } from "sonner";

import { saveAnnotatedDocumentPdf } from "@/lib/backend-api";
import { logApiError } from "@/lib/frontend-logger";
import {
  applyAnnotationChanged,
  applyAnnotationSaveDeferredByUpload,
  applyAnnotationSaveFailed,
  applyAnnotationSaveQueued,
  applyAnnotationSaveStartFailed,
  applyAnnotationSaveStarted,
  applyAnnotationSaveSucceeded,
  backendDocumentIdForViewerDocument,
  hasPendingAnnotationSave as selectHasPendingAnnotationSave,
  isPersistableViewerDocument,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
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
const ANNOTATION_SAVE_START_COMMIT_ATTEMPTS = 20;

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
  setViewerState: Dispatch<SetStateAction<ViewerState>>;
  viewerDocumentId: string;
}

function matchesExpectedBackendDocument(
  document: ViewerState["documents"][string] | undefined,
  expectedBackendDocumentId: string,
): boolean {
  return (
    isPersistableViewerDocument(document) &&
    backendDocumentIdForViewerDocument(document) === expectedBackendDocumentId
  );
}

export function reportAnnotationSaveFailure(
  options: BackendAnnotationSaveFailureOptions,
): void {
  const { error, expectedBackendDocumentId, setViewerState, viewerDocumentId } =
    options;
  logApiError("Failed to save document annotations", error);
  const message =
    error instanceof Error ? error.message : "Annotation save failed.";
  setViewerState((current) =>
    matchesExpectedBackendDocument(
      current.documents[viewerDocumentId],
      expectedBackendDocumentId,
    )
      ? applyAnnotationSaveFailed(current, viewerDocumentId)
      : current,
  );
  toast.error("Annotation save failed", { description: message });
}

interface AnnotationAutosaveInvariantFailureOptions {
  expectedBackendDocumentId: string;
  setViewerState: Dispatch<SetStateAction<ViewerState>>;
  viewerDocumentId: string;
}

export function reportAnnotationAutosaveInvariantFailure({
  expectedBackendDocumentId,
  setViewerState,
  viewerDocumentId,
}: AnnotationAutosaveInvariantFailureOptions): void {
  const error = new Error(ANNOTATION_AUTOSAVE_CAPABILITY_ERROR);
  logApiError(ANNOTATION_AUTOSAVE_CAPABILITY_ERROR, error);
  setViewerState((current) =>
    matchesExpectedBackendDocument(
      current.documents[viewerDocumentId],
      expectedBackendDocumentId,
    )
      ? applyAnnotationSaveStartFailed(current, viewerDocumentId)
      : current,
  );
  toast.error("Annotation autosave unavailable", {
    description: ANNOTATION_AUTOSAVE_CAPABILITY_ERROR,
  });
}

function shouldDeferAnnotationAutosaveForDocument(
  document: ViewerState["documents"][string] | undefined,
): boolean {
  return !isPersistableViewerDocument(document);
}

function annotationSaveStartTransaction(
  current: ViewerState,
  viewerDocumentId: string,
  expectedBackendDocumentId: string,
): { applied: boolean; nextState: ViewerState } {
  const document = current.documents[viewerDocumentId];
  if (!matchesExpectedBackendDocument(document, expectedBackendDocumentId)) {
    return { applied: false, nextState: current };
  }
  if (document.annotationSave.status === "saving") {
    return {
      applied: false,
      nextState: applyAnnotationSaveQueued(current, viewerDocumentId),
    };
  }
  return {
    applied: true,
    nextState: applyAnnotationSaveStarted(current, viewerDocumentId),
  };
}

function waitForStateCommit(): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

async function commitAnnotationSaveStartTransaction({
  activeAnnotationSaveStartsRef,
  expectedBackendDocumentId,
  setViewerState,
  viewerDocumentsRef,
  viewerDocumentId,
}: {
  activeAnnotationSaveStartsRef: RefObject<Set<string>>;
  expectedBackendDocumentId: string;
  setViewerState: Dispatch<SetStateAction<ViewerState>>;
  viewerDocumentsRef: RefObject<ViewerState["documents"]>;
  viewerDocumentId: string;
}): Promise<boolean> {
  const before = viewerDocumentsRef.current[viewerDocumentId];
  if (
    !matchesExpectedBackendDocument(before, expectedBackendDocumentId) ||
    before.annotationSave.status === "saving"
  ) {
    if (before?.annotationSave.status === "saving") {
      setViewerState(
        (current) =>
          annotationSaveStartTransaction(
            current,
            viewerDocumentId,
            expectedBackendDocumentId,
          ).nextState,
      );
    }
    return false;
  }

  setViewerState((current) => {
    const transaction = annotationSaveStartTransaction(
      current,
      viewerDocumentId,
      expectedBackendDocumentId,
    );
    return transaction.nextState;
  });

  const activeSaveKey = `${viewerDocumentId}:${expectedBackendDocumentId}`;
  for (
    let attempt = 0;
    attempt < ANNOTATION_SAVE_START_COMMIT_ATTEMPTS;
    attempt += 1
  ) {
    const after = viewerDocumentsRef.current[viewerDocumentId];
    if (!matchesExpectedBackendDocument(after, expectedBackendDocumentId)) {
      return false;
    }
    if (after.annotationSave.status === "saving") {
      if (activeAnnotationSaveStartsRef.current.has(activeSaveKey)) {
        return false;
      }
      activeAnnotationSaveStartsRef.current.add(activeSaveKey);
      return true;
    }
    if (after !== before) {
      return false;
    }
    await waitForStateCommit();
  }

  return false;
}

async function saveDocumentAnnotationsForAutosave({
  annotation,
  apiUrl,
  backendDocumentId,
  exportApi,
  setViewerState,
  viewerDocumentId,
}: {
  annotation: AnnotationCapability;
  apiUrl: string;
  backendDocumentId: string;
  exportApi: ExportCapability;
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
    matchesExpectedBackendDocument(
      current.documents[viewerDocumentId],
      backendDocumentId,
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
  const activeAnnotationSaveStartsRef = useRef<Set<string>>(new Set());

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

  const saveDocumentAnnotations = useCallback(
    async (viewerDocumentId: string) => {
      const viewerDocument = viewerDocumentsRef.current[viewerDocumentId];
      if (viewerDocument?.annotationSave.status === "saving") {
        setViewerState((current) =>
          applyAnnotationSaveQueued(current, viewerDocumentId),
        );
        return;
      }

      if (shouldDeferAnnotationAutosaveForDocument(viewerDocument)) {
        setViewerState((current) =>
          applyAnnotationSaveDeferredByUpload(current, viewerDocumentId),
        );
        return;
      }

      const backendDocumentId =
        backendDocumentIdForViewerDocument(viewerDocument);
      if (!backendDocumentId) {
        setViewerState((current) =>
          applyAnnotationSaveDeferredByUpload(current, viewerDocumentId),
        );
        return;
      }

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
            setViewerState,
            viewerDocumentId,
          });
        } else {
          throw error;
        }
        return;
      }

      const { annotation, exportApi } = capabilities;

      const saveStartApplied = await commitAnnotationSaveStartTransaction({
        activeAnnotationSaveStartsRef,
        expectedBackendDocumentId: backendDocumentId,
        setViewerState,
        viewerDocumentsRef,
        viewerDocumentId,
      });
      if (!saveStartApplied) {
        return;
      }

      const transientRefs = highlightRefs.current[viewerDocumentId] ?? [];
      if (transientRefs.length) {
        clearDocumentHighlights({
          type: "viewer",
          viewerDocumentId,
        });
      }

      try {
        await saveDocumentAnnotationsForAutosave({
          annotation,
          apiUrl,
          backendDocumentId,
          exportApi,
          setViewerState,
          viewerDocumentId,
        });
      } catch (error) {
        reportAnnotationSaveFailure({
          error,
          expectedBackendDocumentId: backendDocumentId,
          setViewerState,
          viewerDocumentId,
        });
      } finally {
        activeAnnotationSaveStartsRef.current.delete(
          `${viewerDocumentId}:${backendDocumentId}`,
        );
        if (transientRefs.length) {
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
      viewerDocumentsRef,
    ],
  );

  useEffect(() => {
    for (const [viewerDocumentId, document] of Object.entries(
      viewerState.documents,
    )) {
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
      void saveDocumentAnnotations(viewerDocumentId);
    }
  }, [saveDocumentAnnotations, viewerState.documents]);

  const scheduleAnnotationAutosave = useCallback(
    (documentId: string) => {
      setViewerState((current) => applyAnnotationChanged(current, documentId));
      const existing = autosaveTimersRef.current[documentId];
      if (existing) {
        window.clearTimeout(existing);
      }
      autosaveTimersRef.current[documentId] = window.setTimeout(() => {
        delete autosaveTimersRef.current[documentId];
        void saveDocumentAnnotations(documentId);
      }, ANNOTATION_AUTOSAVE_DELAY_MS);
    },
    [saveDocumentAnnotations, setViewerState],
  );

  return {
    clearAnnotationAutosaveState,
    clearAutosaveTimers,
    hasPendingAnnotationSave,
    scheduleAnnotationAutosave,
  };
}
