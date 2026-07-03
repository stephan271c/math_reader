"use client";

import { useActiveProject } from "@/hooks/use-active-project";
import { usePdfAdapterSelection } from "@/sections/pdf-viewer/adapter/pdf-viewer-adapter-context";
import { usePdfAdapterEventBridge } from "@/sections/pdf-viewer/adapter/pdf-viewer-adapter-events";
import { usePdfViewerDocumentFacadeRuntime } from "@/sections/pdf-viewer/pdf-viewer-document-runtime";
import { usePdfViewerIdentityRuntime } from "@/sections/pdf-viewer/pdf-viewer-identity-runtime";
import { usePdfViewerHighlightRuntime } from "@/sections/pdf-viewer/highlights/pdf-viewer-highlight-runtime";
import { usePdfViewerSelectionController } from "./use-pdf-viewer-selection-controller";

export function PdfViewerSelectionRuntime() {
  const { apiUrl } = useActiveProject();
  const pdfAdapter = usePdfAdapterSelection();
  const eventBridge = usePdfAdapterEventBridge();
  const documentFacade = usePdfViewerDocumentFacadeRuntime();
  const viewerIdentity = usePdfViewerIdentityRuntime();
  const highlightController = usePdfViewerHighlightRuntime();

  usePdfViewerSelectionController({
    apiUrl,
    clearDocumentHighlights: highlightController.clearDocumentHighlights,
    getViewerDocuments: pdfAdapter.getViewerDocuments,
    highlightOpenDocumentRegions:
      highlightController.highlightOpenDocumentRegions,
    registerSelectionHandler: eventBridge.registerSelectionHandler,
    viewerIdentity,
    viewerState: documentFacade.viewerState,
  });

  return null;
}
