import { useMemo } from "react";

import type { ProjectRead } from "@/lib/backend-api";
import type { ViewerState } from "@/lib/pdf-viewer-state";
import type { LocalBufferOpenInput } from "@/sections/pdf-viewer/adapter/types";
import type { PdfViewerUploadContextValue } from "@/sections/pdf-viewer/pdf-viewer-upload-context";
import {
  useLocalUploadActionsRuntime,
  useLocalUploadDraftRuntime,
} from "./use-local-upload-runtime";

export function usePdfViewerUploadController({
  apiUrl,
  ensureProjectByName,
  getViewerState,
  openLocalBuffer,
  projectId,
  viewerState,
}: {
  apiUrl: string;
  ensureProjectByName: (
    name: string,
    options?: { apiUrl?: string; select?: boolean },
  ) => Promise<ProjectRead>;
  getViewerState: () => ViewerState;
  openLocalBuffer: (input: LocalBufferOpenInput) => Promise<string>;
  projectId: string;
  viewerState: ViewerState;
}) {
  const uploadDrafts = useLocalUploadDraftRuntime({
    apiUrl,
    projectId,
    viewerState,
  });
  const uploadActions = useLocalUploadActionsRuntime({
    apiUrl,
    ensureProjectByName,
    getViewerState,
    openLocalBuffer,
    projectId,
    uploadDrafts,
  });

  const facade = useMemo<PdfViewerUploadContextValue>(
    () => ({
      localUploadListStateByTempId:
        uploadDrafts.localUploadListStateByTempId,
      openLocalDocument: uploadActions.openLocalDocument,
      retryUpload: uploadActions.retryUpload,
    }),
    [
      uploadActions.openLocalDocument,
      uploadActions.retryUpload,
      uploadDrafts.localUploadListStateByTempId,
    ],
  );

  return {
    facade,
    localUploadBackendDocumentIds: uploadDrafts.localUploadBackendDocumentIds,
    localUploadBackendDocumentIdsRef:
      uploadDrafts.localUploadBackendDocumentIdsRef,
  };
}
