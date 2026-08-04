import { useEffect } from "react";

import type { ProjectDocumentSummaryRead } from "@/lib/api/backend";
import type { ViewerState } from "@/lib/pdf/viewer-state";
import { createThreadWorkspacePayloadFromViewerState } from "@/lib/workspace/thread-state";
import { useWorkspaceStateStore } from "@/lib/workspace/state-store";
import type { ViewerDocumentIdentityResolver } from "@/sections/pdf-viewer/pdf-viewer-document-identity";

interface UseProjectWorkspacePersistenceOptions {
  currentPageByDocument: Readonly<Record<string, number>>;
  isWorkspaceHydrated: boolean;
  projectDocuments: ProjectDocumentSummaryRead[];
  projectId: string;
  viewerIdentity: Pick<
    ViewerDocumentIdentityResolver,
    "backendDocumentIdForViewerId"
  >;
  viewerState: ViewerState;
}

export function useProjectWorkspacePersistence({
  currentPageByDocument,
  isWorkspaceHydrated,
  projectDocuments,
  projectId,
  viewerIdentity,
  viewerState,
}: UseProjectWorkspacePersistenceOptions) {
  const { activeDocumentId, openDocumentIds } = viewerState;
  const syncProjectWorkspacePreferences = useWorkspaceStateStore(
    (state) => state.syncProjectWorkspacePreferences,
  );

  useEffect(() => {
    if (!projectId || !isWorkspaceHydrated) {
      return;
    }

    syncProjectWorkspacePreferences(
      projectId,
      createThreadWorkspacePayloadFromViewerState({
        currentPageByDocument,
        projectDocuments,
        viewerIdentity,
        viewerState: { activeDocumentId, openDocumentIds },
      }),
    );
  }, [
    activeDocumentId,
    currentPageByDocument,
    isWorkspaceHydrated,
    openDocumentIds,
    projectDocuments,
    projectId,
    syncProjectWorkspacePreferences,
    viewerIdentity,
  ]);
}
