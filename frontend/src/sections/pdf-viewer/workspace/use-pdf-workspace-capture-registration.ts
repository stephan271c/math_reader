"use client";

import { useLayoutEffect } from "react";

import type { ProjectDocumentSummaryRead } from "@/lib/api/backend";
import {
  createThreadWorkspaceCapture,
  createThreadWorkspacePayloadFromViewerState,
} from "@/lib/workspace/thread-state";
import {
  sameVisibleWorkspaceScope,
  type VisibleWorkspaceScope,
} from "@/lib/workspace/visible-scope";
import {
  useRegisterWorkspaceCapture,
  type WorkspaceCaptureReadiness,
} from "@/sections/chat/run/chat-surface-context";
import type { PdfViewerRuntimeSnapshot } from "@/sections/pdf-viewer/adapter/pdf-viewer-runtime-store";
import type { ViewerDocumentIdentityResolver } from "@/sections/pdf-viewer/pdf-viewer-document-identity";

interface UsePdfWorkspaceCaptureRegistrationOptions {
  getViewerSnapshot: () => PdfViewerRuntimeSnapshot;
  hydratedScope: VisibleWorkspaceScope | null;
  projectDocuments: ProjectDocumentSummaryRead[];
  projectDocumentsReadyForWorkspaceSync: boolean;
  readiness?: WorkspaceCaptureReadiness;
  scope: VisibleWorkspaceScope;
  viewerIdentity: ViewerDocumentIdentityResolver;
}

export function usePdfWorkspaceCaptureRegistration({
  getViewerSnapshot,
  hydratedScope,
  projectDocuments,
  projectDocumentsReadyForWorkspaceSync,
  readiness = "ready",
  scope,
  viewerIdentity,
}: UsePdfWorkspaceCaptureRegistrationOptions) {
  const registerWorkspaceCapture = useRegisterWorkspaceCapture();

  useLayoutEffect(() => {
    if (
      !scope.projectId ||
      !projectDocumentsReadyForWorkspaceSync ||
      readiness !== "ready" ||
      hydratedScope === null ||
      !sameVisibleWorkspaceScope(hydratedScope, scope)
    ) {
      return registerWorkspaceCapture({
        captureWorkspace: null,
        readiness: readiness === "failed" ? "failed" : "pending",
      });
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
    return registerWorkspaceCapture({
      captureWorkspace,
      readiness: "ready",
    });
  }, [
    getViewerSnapshot,
    hydratedScope,
    projectDocuments,
    projectDocumentsReadyForWorkspaceSync,
    readiness,
    registerWorkspaceCapture,
    scope,
    viewerIdentity,
  ]);
}
