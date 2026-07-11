"use client";

import { useSelection } from "@/providers/selection";
import { usePdfAdapterSelection } from "@/sections/pdf-viewer/adapter/pdf-viewer-adapter-context";
import { usePdfAdapterEventBridge } from "@/sections/pdf-viewer/adapter/pdf-viewer-adapter-events";
import { usePdfAdapterSelectionHandlerRegistration } from "@/sections/pdf-viewer/adapter/pdf-viewer-adapter-handler-registration";
import { usePdfViewerDocumentFacadeRuntime } from "@/sections/pdf-viewer/pdf-viewer-document-runtime";
import { usePdfViewerIdentityRuntime } from "@/sections/pdf-viewer/pdf-viewer-identity-runtime";
import { usePdfViewerHighlightRuntime } from "@/sections/pdf-viewer/highlights/pdf-viewer-highlight-runtime";
import { useWorkspaceScope } from "@/sections/workspace/workspace-scope";
import { usePendingSelectionDocumentCleanup } from "./use-pending-selection-document-cleanup";
import { useSelectionResolution } from "./use-selection-resolution";

export function PdfViewerSelectionRuntime() {
  const { apiUrl } = useWorkspaceScope();
  const pdfAdapter = usePdfAdapterSelection();
  const eventBridge = usePdfAdapterEventBridge();
  const documentFacade = usePdfViewerDocumentFacadeRuntime();
  const viewerIdentity = usePdfViewerIdentityRuntime();
  const highlightController = usePdfViewerHighlightRuntime();

  const {
    clearPendingSelection,
    clearPendingSelectionForDocument,
    pendingSelection,
    setPendingSelection,
  } = useSelection();

  usePendingSelectionDocumentCleanup({
    clearPendingSelection,
    pendingSelection,
    viewerIdentity,
    viewerState: documentFacade.viewerState,
  });

  const { syncPendingSelection } = useSelectionResolution({
    apiUrl,
    clearDocumentHighlights: highlightController.clearDocumentHighlights,
    clearPendingSelectionForDocument,
    getViewerDocuments: pdfAdapter.getViewerDocuments,
    highlightOpenDocumentRegions:
      highlightController.highlightOpenDocumentRegions,
    setPendingSelection,
    viewerIdentity,
    viewerState: documentFacade.viewerState,
  });
  usePdfAdapterSelectionHandlerRegistration(
    eventBridge.registerSelectionHandler,
    syncPendingSelection,
  );

  return null;
}
