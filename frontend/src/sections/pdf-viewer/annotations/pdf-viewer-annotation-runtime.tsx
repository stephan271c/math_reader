"use client";

import { useWorkspaceScope } from "@/sections/workspace/workspace-scope";
import { usePdfAdapterAnnotation } from "@/sections/pdf-viewer/adapter/pdf-viewer-adapter-context";
import { usePdfAdapterEventBridge } from "@/sections/pdf-viewer/adapter/pdf-viewer-adapter-events";
import { usePdfAdapterAnnotationHandlerRegistration } from "@/sections/pdf-viewer/adapter/pdf-viewer-adapter-handler-registration";
import { usePdfViewerDocumentFacadeRuntime } from "@/sections/pdf-viewer/pdf-viewer-document-runtime";
import { usePdfViewerIdentityRuntime } from "@/sections/pdf-viewer/pdf-viewer-identity-runtime";
import { usePdfViewerHighlightRuntime } from "@/sections/pdf-viewer/highlights/pdf-viewer-highlight-runtime";
import { useAnnotationAutosave } from "./use-annotation-autosave";

export function PdfViewerAnnotationRuntime() {
  const { apiUrl } = useWorkspaceScope();
  const pdfAdapter = usePdfAdapterAnnotation();
  const eventBridge = usePdfAdapterEventBridge();
  const documentFacade = usePdfViewerDocumentFacadeRuntime();
  const viewerIdentity = usePdfViewerIdentityRuntime();
  const highlightController = usePdfViewerHighlightRuntime();

  const { handleAnnotationEvent } = useAnnotationAutosave({
    annotationAutosavePort: pdfAdapter.annotationAutosavePort,
    apiUrl,
    viewerIdentity,
    viewerState: documentFacade.viewerState,
    withTransientHighlightsSuspended:
      highlightController.withTransientHighlightsSuspended,
  });
  usePdfAdapterAnnotationHandlerRegistration(
    eventBridge.registerAnnotationHandler,
    handleAnnotationEvent,
  );

  return null;
}
