import { useEffect } from "react";

import type { ProjectDocumentSummaryRead } from "@/lib/api/backend";
import type { ViewerState } from "@/lib/pdf/viewer-state";
import { buildWorkspacePayload } from "@/lib/workspace/thread-state";
import { useWorkspaceStateStore } from "@/lib/workspace/state-store";
import type { ViewerDocumentIdentityResolver } from "@/sections/pdf-viewer/pdf-viewer-document-identity";

interface UseProjectWorkspacePersistenceOptions {
  currentPageByDocument: Readonly<Record<string, number>>;
  isWorkspaceRestored: boolean;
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
  isWorkspaceRestored,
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
    if (!projectId || !isWorkspaceRestored) {
      return;
    }

    syncProjectWorkspacePreferences(
      projectId,
      buildWorkspacePayload({
        currentPageByDocument,
        projectDocuments,
        viewerIdentity,
        viewerState: { activeDocumentId, openDocumentIds },
      }),
    );
  }, [
    activeDocumentId,
    currentPageByDocument,
    isWorkspaceRestored,
    openDocumentIds,
    projectDocuments,
    projectId,
    syncProjectWorkspacePreferences,
    viewerIdentity,
  ]);
}
