"use client";

import { useLayoutEffect } from "react";

import type { DocumentRead } from "@/lib/api/backend";
import {
  createThreadWorkspaceCapture,
  createThreadWorkspacePayloadFromViewerState,
} from "@/lib/workspace/thread-state";
import { useWorkspaceCaptureRef } from "@/sections/chat/run/chat-surface-context";
import type { PdfViewerRuntimeSnapshot } from "@/sections/pdf-viewer/adapter/pdf-viewer-runtime-store";
import type { ViewerDocumentIdentityResolver } from "@/sections/pdf-viewer/pdf-viewer-document-identity";

interface UsePdfWorkspaceCaptureRegistrationOptions {
  apiUrl: string;
  getViewerSnapshot: () => PdfViewerRuntimeSnapshot;
  hydratedScopeKey: string | null;
  hydrationScopeKey: string;
  projectDocuments: DocumentRead[];
  projectDocumentsReadyForWorkspaceSync: boolean;
  projectId: string;
  threadId: string | null;
  viewerIdentity: ViewerDocumentIdentityResolver;
}

export function usePdfWorkspaceCaptureRegistration({
  apiUrl,
  getViewerSnapshot,
  hydratedScopeKey,
  hydrationScopeKey,
  projectDocuments,
  projectDocumentsReadyForWorkspaceSync,
  projectId,
  threadId,
  viewerIdentity,
}: UsePdfWorkspaceCaptureRegistrationOptions) {
  const captureWorkspaceRef = useWorkspaceCaptureRef();

  useLayoutEffect(() => {
    if (
      !projectId ||
      !projectDocumentsReadyForWorkspaceSync ||
      hydratedScopeKey !== hydrationScopeKey
    ) {
      captureWorkspaceRef.current = null;
      return;
    }

    const captureWorkspace = () => {
      const viewerSnapshot = getViewerSnapshot();
      return createThreadWorkspaceCapture({
        scope: { apiUrl, projectId, threadId },
        payload: createThreadWorkspacePayloadFromViewerState({
          currentPageByDocument: viewerSnapshot.currentPageByDocument,
          projectDocuments,
          viewerIdentity,
          viewerState: viewerSnapshot.viewerState,
        }),
      });
    };
    captureWorkspaceRef.current = captureWorkspace;

    return () => {
      if (captureWorkspaceRef.current === captureWorkspace) {
        captureWorkspaceRef.current = null;
      }
    };
  }, [
    apiUrl,
    captureWorkspaceRef,
    getViewerSnapshot,
    hydratedScopeKey,
    hydrationScopeKey,
    projectDocuments,
    projectDocumentsReadyForWorkspaceSync,
    projectId,
    threadId,
    viewerIdentity,
  ]);
}
