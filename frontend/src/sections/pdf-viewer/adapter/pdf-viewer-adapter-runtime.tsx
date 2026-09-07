"use client";

import { useMemo, type ReactNode } from "react";

import { useWorkspaceScope } from "@/sections/workspace/workspace-scope";
import { EmbedPdfViewerMountContext } from "./embedpdf-viewer-mount-context";
import { PdfViewerAdapterProvider } from "./pdf-viewer-adapter-provider";
import {
  PdfAdapterEventBridgeContext,
  usePdfAdapterEventBridgeRuntime,
  type PdfAdapterEventBridge,
} from "./pdf-viewer-adapter-events";
import { useEmbedPdfAdapter } from "./use-embedpdf-adapter";

function e2eHydrationTimeoutMs(): number | undefined {
  if (process.env.NEXT_PUBLIC_E2E !== "1" || !globalThis.location) {
    return undefined;
  }
  const configured = Number(
    new URLSearchParams(globalThis.location.search).get(
      "pdfHydrationTimeoutMs",
    ),
  );
  return Number.isFinite(configured) && configured > 0 ? configured : undefined;
}

export function PdfViewerAdapterRuntime({ children }: { children: ReactNode }) {
  const { activeProjectId: projectId, apiUrl } = useWorkspaceScope();
  const eventBridgeRuntime = usePdfAdapterEventBridgeRuntime();
  const pdfAdapter = useEmbedPdfAdapter({
    apiUrl,
    handleAnnotationEvent: eventBridgeRuntime.handleAnnotationEvent,
    handleSelectionEvent: eventBridgeRuntime.handleSelectionEvent,
    hydrationDeadline: { timeoutMs: e2eHydrationTimeoutMs() },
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
