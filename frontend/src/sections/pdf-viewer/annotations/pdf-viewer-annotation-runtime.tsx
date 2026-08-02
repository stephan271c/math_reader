"use client";

import {
  useCallback,
  useEffect,
  useEffectEvent,
  useLayoutEffect,
  useMemo,
  useRef,
} from "react";
import { toast } from "sonner";

import { saveAnnotatedDocumentPdf } from "@/lib/api-client/sdk.gen";
import { backendClient, responseData } from "@/lib/api/client";
import { logApiError } from "@/lib/frontend-logger";
import { useWorkspaceScope } from "@/sections/workspace/workspace-scope";
import { usePdfAdapterAnnotation } from "@/sections/pdf-viewer/adapter/pdf-viewer-adapter-context";
import { usePdfAdapterEventBridge } from "@/sections/pdf-viewer/adapter/pdf-viewer-adapter-events";
import { usePdfAdapterAnnotationHandlerRegistration } from "@/sections/pdf-viewer/adapter/pdf-viewer-adapter-handler-registration";
import { usePdfViewerDocument } from "@/sections/pdf-viewer/pdf-viewer-document-context";
import { usePdfViewerIdentityRuntime } from "@/sections/pdf-viewer/pdf-viewer-identity-runtime";
import { usePdfViewerHighlightRuntime } from "@/sections/pdf-viewer/highlights/pdf-viewer-highlight-runtime";
import {
  AnnotationAutosaveCoordinator,
  type AnnotationAutosaveContext,
  type AnnotationAutosaveFailure,
  type AnnotationAutosaveUploadPort,
} from "./annotation-autosave-coordinator";

const uploadAnnotatedPdf: AnnotationAutosaveUploadPort = ({
  apiUrl,
  backendDocumentId,
  file,
  signal,
}) =>
  responseData(
    saveAnnotatedDocumentPdf({
      body: { file },
      client: backendClient(apiUrl),
      path: { document_id: backendDocumentId },
      signal,
    }),
  );

function reportAnnotationAutosaveFailure({
  error,
}: AnnotationAutosaveFailure): void {
  const message =
    error instanceof Error ? error.message : "Annotation save failed.";
  logApiError("Failed to save document annotations", error);
  toast.error("Annotation save failed", { description: message });
}

export function PdfViewerAnnotationRuntime() {
  const { apiUrl } = useWorkspaceScope();
  const pdfAdapter = usePdfAdapterAnnotation();
  const eventBridge = usePdfAdapterEventBridge();
  const documentFacade = usePdfViewerDocument();
  const viewerIdentity = usePdfViewerIdentityRuntime();
  const highlightController = usePdfViewerHighlightRuntime();
  const coordinatorRef = useRef<AnnotationAutosaveCoordinator | null>(null);
  const autosaveContext = useMemo<AnnotationAutosaveContext>(
    () => ({
      annotationAutosavePort: pdfAdapter.annotationAutosavePort,
      apiUrl,
      viewerIdentity,
      withTransientHighlightsSuspended:
        highlightController.withTransientHighlightsSuspended,
    }),
    [
      apiUrl,
      highlightController.withTransientHighlightsSuspended,
      pdfAdapter.annotationAutosavePort,
      viewerIdentity,
    ],
  );
  const createCoordinator = useEffectEvent(
    () =>
      new AnnotationAutosaveCoordinator({
        context: autosaveContext,
        initialOpenDocumentIds: documentFacade.viewerState.openDocumentIds,
        reportFailure: reportAnnotationAutosaveFailure,
        uploadAnnotatedPdf,
      }),
  );
  const handleAnnotationEvent = useCallback(
    (
      ...args: Parameters<
        AnnotationAutosaveCoordinator["handleAnnotationEvent"]
      >
    ) => coordinatorRef.current?.handleAnnotationEvent(...args),
    [],
  );

  useLayoutEffect(() => {
    const coordinator = createCoordinator();
    coordinatorRef.current = coordinator;
    return () => {
      if (coordinatorRef.current === coordinator) coordinatorRef.current = null;
      coordinator.dispose();
    };
  }, []);
  useLayoutEffect(() => {
    coordinatorRef.current?.reconcileContext(autosaveContext);
  }, [autosaveContext]);
  useEffect(() => {
    coordinatorRef.current?.reconcileOpenDocuments(
      documentFacade.viewerState.openDocumentIds,
    );
  }, [documentFacade.viewerState.openDocumentIds]);
  usePdfAdapterAnnotationHandlerRegistration(
    eventBridge.registerAnnotationHandler,
    handleAnnotationEvent,
  );

  return null;
}
