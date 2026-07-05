import { useMemo } from "react";

import { useExtractionSettings } from "@/hooks/use-extraction-settings";
import type { ProjectRead } from "@/lib/backend-api";
import type { ViewerState } from "@/lib/pdf-viewer-state";
import {
  useLocalUploadActions,
  type LocalUploadAdapterPort,
} from "./use-local-upload-actions";
import {
  useLocalUploadDraftCleanup,
  useLocalUploadDrafts,
} from "./use-local-upload-drafts";
import { useLocalUploadListState } from "./use-local-upload-list-state";
import { useUploadTargetProject } from "./use-upload-target-project";

interface UseLocalUploadRuntimeOptions {
  apiUrl: string;
  projectId: string;
  viewerState: ViewerState;
}

interface UseLocalUploadActionsRuntimeOptions {
  apiUrl: string;
  ensureProjectByName: (
    name: string,
    options?: { apiUrl?: string; select?: boolean },
  ) => Promise<ProjectRead>;
  openLocalBuffer: (input: {
    file: File;
    fileName: string;
    tempId: string;
  }) => Promise<string>;
  projectId: string;
  uploadDrafts: ReturnType<typeof useLocalUploadDraftRuntime>;
  getViewerState: () => ViewerState;
}

export function useLocalUploadDraftRuntime({
  apiUrl,
  projectId,
  viewerState,
}: UseLocalUploadRuntimeOptions) {
  const {
    clearAllLocalUploadDrafts,
    forgetLocalUploadDraft,
    localUploadBackendDocumentIds,
    localUploadDraftsByTempId,
    localUploadDraftsRef,
    rememberLocalUploadDraft,
    retainLocalUploadDraftsForProject,
    updateLocalUploadDraft,
  } = useLocalUploadDrafts();
  const localUploadListStateByTempId = useLocalUploadListState({
    apiUrl,
    localUploadDraftsByTempId,
    viewerState,
  });

  useLocalUploadDraftCleanup({
    apiUrl,
    clearAllLocalUploadDrafts,
    forgetLocalUploadDraft,
    localUploadDraftsByTempId,
    openViewerDocumentIds: viewerState.openDocumentIds,
    projectId,
    retainLocalUploadDraftsForProject,
  });

  return {
    forgetLocalUploadDraft,
    localUploadBackendDocumentIds,
    localUploadDraftsRef,
    localUploadListStateByTempId,
    rememberLocalUploadDraft,
    updateLocalUploadDraft,
  };
}

export function useLocalUploadActionsRuntime({
  apiUrl,
  ensureProjectByName,
  getViewerState,
  openLocalBuffer,
  projectId,
  uploadDrafts,
}: UseLocalUploadActionsRuntimeOptions) {
  const extractionSettings = useExtractionSettings();
  const getUploadProjectId = useUploadTargetProject({
    apiUrl,
    ensureProjectByName,
    projectId,
  });
  const localUploadAdapter = useMemo<LocalUploadAdapterPort>(
    () => ({
      hasPreview: (viewerDocumentId) =>
        getViewerState().openDocumentIds.includes(viewerDocumentId),
      openPreview: ({ file, fileName, tempId }) =>
        openLocalBuffer({
          file,
          fileName,
          tempId,
        }).then(() => undefined),
    }),
    [getViewerState, openLocalBuffer],
  );
  const { openLocalDocument, retryUpload } = useLocalUploadActions({
    adapter: localUploadAdapter,
    apiUrl,
    extractionSettings,
    forgetLocalUploadDraft: uploadDrafts.forgetLocalUploadDraft,
    getUploadProjectId,
    localUploadDraftsRef: uploadDrafts.localUploadDraftsRef,
    rememberLocalUploadDraft: uploadDrafts.rememberLocalUploadDraft,
    updateLocalUploadDraft: uploadDrafts.updateLocalUploadDraft,
  });

  return {
    openLocalDocument,
    retryUpload,
  };
}
