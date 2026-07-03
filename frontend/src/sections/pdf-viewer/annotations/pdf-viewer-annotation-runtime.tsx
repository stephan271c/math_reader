"use client";

import { useActiveProject } from "@/hooks/use-active-project";
import { usePdfAdapterAnnotation } from "@/sections/pdf-viewer/adapter/pdf-viewer-adapter-context";
import { usePdfAdapterEventBridge } from "@/sections/pdf-viewer/adapter/pdf-viewer-adapter-events";
import { usePdfViewerDocumentFacadeRuntime } from "@/sections/pdf-viewer/pdf-viewer-document-runtime";
import { usePdfViewerIdentityRuntime } from "@/sections/pdf-viewer/pdf-viewer-identity-runtime";
import { usePdfViewerHighlightRuntime } from "@/sections/pdf-viewer/highlights/pdf-viewer-highlight-runtime";
import { usePdfViewerAnnotationController } from "./use-pdf-viewer-annotation-controller";

export function PdfViewerAnnotationRuntime() {
  const { apiUrl } = useActiveProject();
  const pdfAdapter = usePdfAdapterAnnotation();
  const eventBridge = usePdfAdapterEventBridge();
  const documentFacade = usePdfViewerDocumentFacadeRuntime();
  const viewerIdentity = usePdfViewerIdentityRuntime();
  const highlightController = usePdfViewerHighlightRuntime();

  usePdfViewerAnnotationController({
    annotationAutosavePort: pdfAdapter.annotationAutosavePort,
    apiUrl,
    registerAnnotationHandler: eventBridge.registerAnnotationHandler,
    viewerIdentity,
    viewerState: documentFacade.viewerState,
    withTransientHighlightsSuspended:
      highlightController.withTransientHighlightsSuspended,
  });

  return null;
}
