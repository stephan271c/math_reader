"use client";

import { useLayoutEffect } from "react";

import type { ProjectDocumentSummaryRead } from "@/lib/api/backend";
import {
  createThreadWorkspaceCapture,
  buildWorkspacePayload,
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
  restoredWorkspaceScope: VisibleWorkspaceScope | null;
  projectDocuments: ProjectDocumentSummaryRead[];
  projectDocumentListReady: boolean;
  readiness?: WorkspaceCaptureReadiness;
  scope: VisibleWorkspaceScope;
  viewerIdentity: ViewerDocumentIdentityResolver;
}

export function usePdfWorkspaceCaptureRegistration({
  getViewerSnapshot,
  restoredWorkspaceScope,
  projectDocuments,
  projectDocumentListReady,
  readiness = "ready",
  scope,
  viewerIdentity,
}: UsePdfWorkspaceCaptureRegistrationOptions) {
  const registerWorkspaceCapture = useRegisterWorkspaceCapture();

  useLayoutEffect(() => {
    if (
      !scope.projectId ||
      !projectDocumentListReady ||
      readiness !== "ready" ||
      restoredWorkspaceScope === null ||
      !sameVisibleWorkspaceScope(restoredWorkspaceScope, scope)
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
        payload: buildWorkspacePayload({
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
    restoredWorkspaceScope,
    projectDocuments,
    projectDocumentListReady,
    readiness,
    registerWorkspaceCapture,
    scope,
    viewerIdentity,
  ]);
}
