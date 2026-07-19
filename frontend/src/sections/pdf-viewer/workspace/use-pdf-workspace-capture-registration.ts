"use client";

import { useLayoutEffect } from "react";

import type { DocumentRead } from "@/lib/api/backend";
import {
  createThreadWorkspaceCapture,
  createThreadWorkspacePayloadFromViewerState,
} from "@/lib/workspace/thread-state";
import {
  sameVisibleWorkspaceScope,
  type VisibleWorkspaceScope,
} from "@/lib/workspace/visible-scope";
import { useWorkspaceCaptureRef } from "@/sections/chat/run/chat-surface-context";
import type { PdfViewerRuntimeSnapshot } from "@/sections/pdf-viewer/adapter/pdf-viewer-runtime-store";
import type { ViewerDocumentIdentityResolver } from "@/sections/pdf-viewer/pdf-viewer-document-identity";

interface UsePdfWorkspaceCaptureRegistrationOptions {
  getViewerSnapshot: () => PdfViewerRuntimeSnapshot;
  hydratedScope: VisibleWorkspaceScope | null;
  projectDocuments: DocumentRead[];
  projectDocumentsReadyForWorkspaceSync: boolean;
  scope: VisibleWorkspaceScope;
  viewerIdentity: ViewerDocumentIdentityResolver;
}

export function usePdfWorkspaceCaptureRegistration({
  getViewerSnapshot,
  hydratedScope,
  projectDocuments,
  projectDocumentsReadyForWorkspaceSync,
  scope,
  viewerIdentity,
}: UsePdfWorkspaceCaptureRegistrationOptions) {
  const captureWorkspaceRef = useWorkspaceCaptureRef();

  useLayoutEffect(() => {
    if (
      !scope.projectId ||
      !projectDocumentsReadyForWorkspaceSync ||
      hydratedScope === null ||
      !sameVisibleWorkspaceScope(hydratedScope, scope)
    ) {
      captureWorkspaceRef.current = null;
      return;
    }

    const captureWorkspace = () => {
      const viewerSnapshot = getViewerSnapshot();
      return createThreadWorkspaceCapture({
        scope,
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
    captureWorkspaceRef,
    getViewerSnapshot,
    hydratedScope,
    projectDocuments,
    projectDocumentsReadyForWorkspaceSync,
    scope,
    viewerIdentity,
  ]);
}
