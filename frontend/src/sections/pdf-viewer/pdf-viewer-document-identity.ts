import { useCallback, useMemo } from "react";

import { useLatestRef } from "@/hooks/use-latest-ref";
import {
  backendDocumentIdForViewerId as selectBackendDocumentIdForViewerId,
  isBackendDocumentOpen as selectIsBackendDocumentOpen,
  openViewerDocumentIdForBackendId as selectOpenViewerDocumentIdForBackendId,
  projectSelectionBackendOrLocalViewerDocumentIdForViewerId,
  viewerDocumentIdsForBackendId as selectViewerDocumentIdsForBackendId,
  viewerDocumentMatchesBackendDocumentId as selectViewerDocumentMatchesBackendDocumentId,
  type ViewerState,
} from "@/lib/pdf-viewer-state";

export interface ViewerDocumentIdentityResolver {
  backendDocumentIdForViewerId: (viewerDocumentId: string) => string | null;
  projectSelectionDocumentIdForViewerId: (viewerDocumentId: string) => string;
  viewerDocumentIdsForBackendId: (backendDocumentId: string) => string[];
  openViewerDocumentIdForBackendId: (backendDocumentId: string) => string | null;
  isBackendDocumentOpen: (backendDocumentId: string) => boolean;
  viewerDocumentMatchesBackendDocumentId: (
    viewerDocumentId: string,
    backendDocumentId: string,
  ) => boolean;
}

export function useViewerDocumentIdentityController({
  getViewerState,
  localUploadBackendDocumentIds,
}: {
  getViewerState: () => ViewerState;
  localUploadBackendDocumentIds: Record<string, string>;
}): ViewerDocumentIdentityResolver {
  const localUploadBackendDocumentIdsRef = useLatestRef(
    localUploadBackendDocumentIds,
  );

  const currentLookup = useCallback(
    () => ({
      localUploadBackendDocumentIds: localUploadBackendDocumentIdsRef.current,
    }),
    [localUploadBackendDocumentIdsRef],
  );

  const backendDocumentIdForViewerId = useCallback(
    (viewerDocumentId: string) =>
      selectBackendDocumentIdForViewerId(
        getViewerState(),
        viewerDocumentId,
        currentLookup(),
      ),
    [currentLookup, getViewerState],
  );

  const projectSelectionDocumentIdForViewerId = useCallback(
    (viewerDocumentId: string) =>
      projectSelectionBackendOrLocalViewerDocumentIdForViewerId(
        getViewerState(),
        viewerDocumentId,
        currentLookup(),
      ),
    [currentLookup, getViewerState],
  );

  const viewerDocumentIdsForBackendId = useCallback(
    (backendDocumentId: string) =>
      selectViewerDocumentIdsForBackendId(
        getViewerState(),
        backendDocumentId,
        currentLookup(),
      ),
    [currentLookup, getViewerState],
  );

  const openViewerDocumentIdForBackendId = useCallback(
    (backendDocumentId: string) =>
      selectOpenViewerDocumentIdForBackendId(
        getViewerState(),
        backendDocumentId,
        currentLookup(),
      ),
    [currentLookup, getViewerState],
  );

  const isBackendDocumentOpen = useCallback(
    (backendDocumentId: string) =>
      selectIsBackendDocumentOpen(
        getViewerState(),
        backendDocumentId,
        currentLookup(),
      ),
    [currentLookup, getViewerState],
  );

  const viewerDocumentMatchesBackendDocumentId = useCallback(
    (viewerDocumentId: string, backendDocumentId: string) =>
      selectViewerDocumentMatchesBackendDocumentId(
        getViewerState(),
        viewerDocumentId,
        backendDocumentId,
        currentLookup(),
      ),
    [currentLookup, getViewerState],
  );

  return useMemo(
    () => ({
      backendDocumentIdForViewerId,
      projectSelectionDocumentIdForViewerId,
      viewerDocumentIdsForBackendId,
      openViewerDocumentIdForBackendId,
      isBackendDocumentOpen,
      viewerDocumentMatchesBackendDocumentId,
    }),
    [
      backendDocumentIdForViewerId,
      isBackendDocumentOpen,
      localUploadBackendDocumentIds,
      openViewerDocumentIdForBackendId,
      projectSelectionDocumentIdForViewerId,
      viewerDocumentIdsForBackendId,
      viewerDocumentMatchesBackendDocumentId,
    ],
  );
}
