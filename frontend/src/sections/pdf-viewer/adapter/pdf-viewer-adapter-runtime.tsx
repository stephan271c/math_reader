"use client";

import { useMemo, type ReactNode } from "react";

import { useActiveProject } from "@/hooks/use-active-project";
import { useChatThread } from "@/hooks/use-server-state";
import { useWorkspaceRouteState } from "@/hooks/use-workspace-route-state";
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
  const { apiUrl, activeProjectId } = useActiveProject();
  const { threadId } = useWorkspaceRouteState();
  const selectedThreadQuery = useChatThread(apiUrl, threadId ?? "", {
    enabled: Boolean(threadId),
  });
  const projectId = selectedThreadQuery.data?.project_id ?? activeProjectId;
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
