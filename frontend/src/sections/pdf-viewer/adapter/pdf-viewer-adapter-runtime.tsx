"use client";

import { useMemo, type ReactNode } from "react";

import { useWorkspaceScope } from "@/sections/workspace/workspace-scope";
import { EmbedPdfViewerMountContext } from "./embedpdf-viewer-mount-context";
import { PdfViewerAdapterProvider } from "./pdf-viewer-adapter-context";
import {
  PdfAdapterEventBridgeContext,
  usePdfAdapterEventBridgeRuntime,
  type PdfAdapterEventBridge,
} from "./pdf-viewer-adapter-events";
import { useEmbedPdfAdapter } from "./use-embedpdf-adapter";

export function PdfViewerAdapterRuntime({ children }: { children: ReactNode }) {
  const { activeProjectId: projectId, apiUrl } = useWorkspaceScope();
  const eventBridgeRuntime = usePdfAdapterEventBridgeRuntime();
  const pdfAdapter = useEmbedPdfAdapter({
    apiUrl,
    handleAnnotationEvent: eventBridgeRuntime.handleAnnotationEvent,
    handleSelectionEvent: eventBridgeRuntime.handleSelectionEvent,
    projectId,
  });
  const eventBridge = useMemo<PdfAdapterEventBridge>(
    () => ({
      registerAnnotationHandler: eventBridgeRuntime.registerAnnotationHandler,
      registerSelectionEventHandler:
        eventBridgeRuntime.registerSelectionEventHandler,
    }),
    [
      eventBridgeRuntime.registerAnnotationHandler,
      eventBridgeRuntime.registerSelectionEventHandler,
    ],
  );

  return (
    <PdfAdapterEventBridgeContext.Provider value={eventBridge}>
      <PdfViewerAdapterProvider value={pdfAdapter}>
        <EmbedPdfViewerMountContext.Provider value={pdfAdapter.viewerMount}>
          {children}
        </EmbedPdfViewerMountContext.Provider>
      </PdfViewerAdapterProvider>
    </PdfAdapterEventBridgeContext.Provider>
  );
}
