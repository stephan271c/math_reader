"use client";

import { useMemo, type ReactNode } from "react";

import { useWorkspaceScope } from "@/sections/workspace/workspace-scope";
import { EmbedPdfViewerMountProvider } from "./embedpdf-viewer-mount";
import { PdfViewerAdapterProvider } from "./pdf-viewer-adapter-context";
import {
  PdfAdapterEventBridgeProvider,
  usePdfAdapterEventBridgeRuntime,
  type PdfAdapterEventBridge,
} from "./pdf-viewer-adapter-events";
import { useEmbedPdfAdapter } from "./use-embedpdf-adapter";

export function PdfViewerAdapterRuntime({
  children,
}: {
  children: ReactNode;
}) {
  const { activeProjectId: projectId, apiUrl } = useWorkspaceScope();
  const eventBridgeRuntime = usePdfAdapterEventBridgeRuntime();
  const pdfAdapter = useEmbedPdfAdapter({
    apiUrl,
    handleAnnotationEvent: eventBridgeRuntime.handleAnnotationEvent,
    projectId,
    syncPendingSelection: eventBridgeRuntime.syncPendingSelection,
  });
  const eventBridge = useMemo<PdfAdapterEventBridge>(
    () => ({
      registerAnnotationHandler: eventBridgeRuntime.registerAnnotationHandler,
      registerSelectionHandler: eventBridgeRuntime.registerSelectionHandler,
    }),
    [
      eventBridgeRuntime.registerAnnotationHandler,
      eventBridgeRuntime.registerSelectionHandler,
    ],
  );

  return (
    <PdfAdapterEventBridgeProvider value={eventBridge}>
      <PdfViewerAdapterProvider value={pdfAdapter}>
        <EmbedPdfViewerMountProvider
          controls={pdfAdapter.viewerMount}
          projectId={projectId}
        >
          {children}
        </EmbedPdfViewerMountProvider>
      </PdfViewerAdapterProvider>
    </PdfAdapterEventBridgeProvider>
  );
}
