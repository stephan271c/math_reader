import {
  useCallback,
  useRef,
  type Dispatch,
  type RefObject,
  type SetStateAction,
} from "react";
import { toast } from "sonner";

import {
  saveAnnotatedDocumentPdf,
  type DocumentAnnotationMetadata,
} from "@/lib/backend-api";
import { logApiError } from "@/lib/frontend-logger";
import { upsertViewerDocument, type ViewerState } from "@/lib/pdf-viewer-state";
import {
  ANNOTATION_AUTOSAVE_CAPABILITY_ERROR,
  resolveAnnotationAutosaveCapabilities,
  taskToPromise,
  type AnnotationCapability,
  type ExportCapability,
} from "./embedpdf-capabilities";
import type { ViewerHighlightAnnotationRef } from "./types";

const ANNOTATION_AUTOSAVE_DELAY_MS = 900;

interface UseAnnotationAutosaveOptions {
  annotationRef: RefObject<AnnotationCapability | null>;
  apiUrl: string;
  clearDocumentHighlights: (documentId?: string) => void;
  exportRef: RefObject<ExportCapability | null>;
  highlightRefs: RefObject<Record<string, ViewerHighlightAnnotationRef[]>>;
  idMapRef: RefObject<Map<string, string>>;
  restoreDocumentHighlights: (
    documentId: string,
    refs: ViewerHighlightAnnotationRef[],
  ) => void;
  setViewerState: Dispatch<SetStateAction<ViewerState>>;
  viewerDocumentsRef: RefObject<ViewerState["documents"]>;
}

interface BackendAnnotationSaveFailureOptions {
  error: unknown;
  setViewerState: Dispatch<SetStateAction<ViewerState>>;
  viewerDocumentId: string;
}

export function reportAnnotationSaveFailure(
  options: BackendAnnotationSaveFailureOptions,
): void {
  const { error, setViewerState, viewerDocumentId } = options;
  logApiError("Failed to save document annotations", error);
  const message =
    error instanceof Error ? error.message : "Annotation save failed.";
  setViewerState((current) =>
    upsertViewerDocument(current, {
      ...current.documents[viewerDocumentId],
      id: viewerDocumentId,
      status: current.documents[viewerDocumentId]?.status ?? "loaded",
      error: current.documents[viewerDocumentId]?.error ?? null,
      annotationSaveStatus: "error",
    }),
  );
  toast.error("Annotation save failed", { description: message });
}

interface AnnotationAutosaveInvariantFailureOptions {
  dirtyAnnotations: Set<string>;
  saveRequestedDuringInFlight: Set<string>;
  setViewerState: Dispatch<SetStateAction<ViewerState>>;
  viewerDocumentId: string;
}

export function reportAnnotationAutosaveInvariantFailure({
  dirtyAnnotations,
  saveRequestedDuringInFlight,
  setViewerState,
  viewerDocumentId,
}: AnnotationAutosaveInvariantFailureOptions): void {
  dirtyAnnotations.delete(viewerDocumentId);
  saveRequestedDuringInFlight.delete(viewerDocumentId);
  const error = new Error(ANNOTATION_AUTOSAVE_CAPABILITY_ERROR);
  logApiError(ANNOTATION_AUTOSAVE_CAPABILITY_ERROR, error);
  setViewerState((current) =>
    upsertViewerDocument(current, {
      ...current.documents[viewerDocumentId],
      id: viewerDocumentId,
      status: current.documents[viewerDocumentId]?.status ?? "loaded",
      error: current.documents[viewerDocumentId]?.error ?? null,
      annotationSaveStatus: "error",
    }),
  );
  toast.error("Annotation autosave unavailable", {
    description: ANNOTATION_AUTOSAVE_CAPABILITY_ERROR,
  });
}

interface PendingAnnotationSaveRequestOptions {
  dirtyAnnotations: Set<string>;
  saveRequestedDuringInFlight: Set<string>;
  viewerDocumentId: string;
}

export function hasPendingAnnotationSaveRequest({
  dirtyAnnotations,
  saveRequestedDuringInFlight,
  viewerDocumentId,
}: PendingAnnotationSaveRequestOptions): boolean {
  return (
    dirtyAnnotations.has(viewerDocumentId) ||
    saveRequestedDuringInFlight.has(viewerDocumentId)
  );
}

export function shouldDeferAnnotationAutosaveForUpload(
  uploadStatus: ViewerState["documents"][string]["uploadStatus"],
): boolean {
  return uploadStatus === "uploading" || uploadStatus === "error";
}

type AnnotationAutosaveCapabilitiesForSaveResult =
  | {
      status: "ready";
      capabilities: {
        annotation: AnnotationCapability;
        exportApi: ExportCapability;
      };
    }
  | { status: "deferred" }
  | { status: "invariant-failed" };

type ResolveAutosaveCapabilitiesForSaveOptions =
  AnnotationAutosaveInvariantFailureOptions & {
    annotation: AnnotationCapability | null;
    exportApi: ExportCapability | null;
    uploadStatus: ViewerState["documents"][string]["uploadStatus"];
  };

export function resolveAnnotationAutosaveCapabilitiesForSave({
  annotation,
  dirtyAnnotations,
  exportApi,
  saveRequestedDuringInFlight,
  setViewerState,
  uploadStatus,
  viewerDocumentId,
}: ResolveAutosaveCapabilitiesForSaveOptions): AnnotationAutosaveCapabilitiesForSaveResult {
  if (shouldDeferAnnotationAutosaveForUpload(uploadStatus)) {
    return { status: "deferred" };
  }

  try {
    return {
      status: "ready",
      capabilities: resolveAnnotationAutosaveCapabilities({
        annotation,
        exportApi,
      }),
    };
  } catch (error) {
    if (
      error instanceof Error &&
      error.message === ANNOTATION_AUTOSAVE_CAPABILITY_ERROR
    ) {
      reportAnnotationAutosaveInvariantFailure({
        dirtyAnnotations,
        saveRequestedDuringInFlight,
        setViewerState,
        viewerDocumentId,
      });
      return { status: "invariant-failed" };
    }
    throw error;
  }
}

type SaveAnnotatedDocumentPdfFn = (
  apiUrl: string,
  documentId: string,
  file: File,
) => Promise<DocumentAnnotationMetadata>;

export async function saveDocumentAnnotationsForAutosave({
  annotation,
  apiUrl,
  backendDocumentId,
  exportApi,
  saveAnnotatedDocumentPdfFn = saveAnnotatedDocumentPdf,
  setViewerState,
  viewerDocumentId,
}: {
  annotation: AnnotationCapability;
  apiUrl: string;
  backendDocumentId: string;
  exportApi: ExportCapability;
  saveAnnotatedDocumentPdfFn?: SaveAnnotatedDocumentPdfFn;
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
  const metadata = await saveAnnotatedDocumentPdfFn(
    apiUrl,
    backendDocumentId,
    file,
  );

  setViewerState((current) =>
    upsertViewerDocument(current, {
      ...current.documents[viewerDocumentId],
      id: viewerDocumentId,
      status: current.documents[viewerDocumentId]?.status ?? "loaded",
      error: current.documents[viewerDocumentId]?.error ?? null,
      annotationSaveStatus: "saved",
      annotationRevision: metadata.annotation_revision,
    }),
  );
}

export function useAnnotationAutosave({
  annotationRef,
  apiUrl,
  clearDocumentHighlights,
  exportRef,
  highlightRefs,
  idMapRef,
  restoreDocumentHighlights,
  setViewerState,
  viewerDocumentsRef,
}: UseAnnotationAutosaveOptions) {
  const autosaveTimersRef = useRef<Record<string, number>>({});
  const savingRef = useRef<Set<string>>(new Set());
  const dirtyAnnotationsRef = useRef<Set<string>>(new Set());
  const saveRequestedDuringInFlightRef = useRef<Set<string>>(new Set());

  const clearAutosaveTimers = useCallback(() => {
    Object.values(autosaveTimersRef.current).forEach((timerId) =>
      window.clearTimeout(timerId),
    );
    autosaveTimersRef.current = {};
    savingRef.current.clear();
    dirtyAnnotationsRef.current.clear();
    saveRequestedDuringInFlightRef.current.clear();
  }, []);

  const clearAnnotationAutosaveState = useCallback((documentId: string) => {
    const autosaveTimer = autosaveTimersRef.current[documentId];
    if (autosaveTimer) {
      window.clearTimeout(autosaveTimer);
      delete autosaveTimersRef.current[documentId];
    }
    dirtyAnnotationsRef.current.delete(documentId);
    saveRequestedDuringInFlightRef.current.delete(documentId);
  }, []);

  const hasPendingAnnotationSave = useCallback(
    (documentId: string): boolean =>
      hasPendingAnnotationSaveRequest({
        dirtyAnnotations: dirtyAnnotationsRef.current,
        saveRequestedDuringInFlight: saveRequestedDuringInFlightRef.current,
        viewerDocumentId: documentId,
      }),
    [],
  );

  const saveDocumentAnnotations = useCallback(
    async (viewerDocumentId: string) => {
      const uploadStatus =
        viewerDocumentsRef.current[viewerDocumentId]?.uploadStatus;
      const capabilitiesResult = resolveAnnotationAutosaveCapabilitiesForSave({
        annotation: annotationRef.current,
        dirtyAnnotations: dirtyAnnotationsRef.current,
        exportApi: exportRef.current,
        saveRequestedDuringInFlight: saveRequestedDuringInFlightRef.current,
        setViewerState,
        uploadStatus,
        viewerDocumentId,
      });
      if (capabilitiesResult.status !== "ready") {
        return;
      }
      const { annotation, exportApi } = capabilitiesResult.capabilities;
      const backendDocumentId =
        idMapRef.current.get(viewerDocumentId) ?? viewerDocumentId;
      if (savingRef.current.has(viewerDocumentId)) {
        saveRequestedDuringInFlightRef.current.add(viewerDocumentId);
        return;
      }

      savingRef.current.add(viewerDocumentId);
      setViewerState((current) =>
        upsertViewerDocument(current, {
          ...current.documents[viewerDocumentId],
          id: viewerDocumentId,
          status: current.documents[viewerDocumentId]?.status ?? "loaded",
          error: current.documents[viewerDocumentId]?.error ?? null,
          annotationSaveStatus: "saving",
        }),
      );

      const transientRefs = highlightRefs.current[viewerDocumentId] ?? [];
      if (transientRefs.length) {
        clearDocumentHighlights(viewerDocumentId);
      }

      try {
        dirtyAnnotationsRef.current.delete(viewerDocumentId);
        saveRequestedDuringInFlightRef.current.delete(viewerDocumentId);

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
          setViewerState,
          viewerDocumentId,
        });
      } finally {
        if (transientRefs.length) {
          restoreDocumentHighlights(viewerDocumentId, transientRefs);
        }
        savingRef.current.delete(viewerDocumentId);
        const currentUploadStatus =
          viewerDocumentsRef.current[viewerDocumentId]?.uploadStatus;
        if (
          hasPendingAnnotationSave(viewerDocumentId) &&
          !shouldDeferAnnotationAutosaveForUpload(currentUploadStatus)
        ) {
          const autosaveTimer = autosaveTimersRef.current[viewerDocumentId];
          if (autosaveTimer) {
            window.clearTimeout(autosaveTimer);
            delete autosaveTimersRef.current[viewerDocumentId];
          }
          void saveDocumentAnnotations(viewerDocumentId);
        }
      }
    },
    [
      annotationRef,
      apiUrl,
      clearDocumentHighlights,
      exportRef,
      hasPendingAnnotationSave,
      highlightRefs,
      idMapRef,
      restoreDocumentHighlights,
      setViewerState,
      viewerDocumentsRef,
    ],
  );

  const scheduleAnnotationAutosave = useCallback(
    (documentId: string) => {
      dirtyAnnotationsRef.current.add(documentId);
      const existing = autosaveTimersRef.current[documentId];
      if (existing) {
        window.clearTimeout(existing);
      }
      autosaveTimersRef.current[documentId] = window.setTimeout(() => {
        delete autosaveTimersRef.current[documentId];
        void saveDocumentAnnotations(documentId);
      }, ANNOTATION_AUTOSAVE_DELAY_MS);
    },
    [saveDocumentAnnotations],
  );

  return {
    clearAnnotationAutosaveState,
    clearAutosaveTimers,
    hasPendingAnnotationSave,
    saveDocumentAnnotations,
    scheduleAnnotationAutosave,
  };
}
