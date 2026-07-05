"use client";

import { createContext, use, useMemo, type ReactNode } from "react";

import { useActiveProject } from "@/hooks/use-active-project";
import { useProjectActions } from "@/hooks/use-project-actions";
import { usePdfAdapterUpload } from "@/sections/pdf-viewer/adapter/pdf-viewer-adapter-context";
import { usePdfViewerDocumentFacadeRuntime } from "@/sections/pdf-viewer/pdf-viewer-document-runtime";
import {
  PdfViewerUploadProvider,
  type PdfViewerUploadContextValue,
} from "@/sections/pdf-viewer/pdf-viewer-upload-context";
import {
  useLocalUploadActionsRuntime,
  useLocalUploadDraftRuntime,
} from "./use-local-upload-runtime";

type PdfViewerUploadRuntimeValue = {
  localUploadBackendDocumentIds: Record<string, string>;
};

const PdfViewerUploadRuntimeContext = createContext<
  PdfViewerUploadRuntimeValue | undefined
>(undefined);

export function PdfViewerUploadRuntime({
  children,
}: {
  children: ReactNode;
}) {
  const {
    apiUrl,
    activeProjectId: projectId,
    requestedProjectId,
    setProjectScopedRouteState,
  } = useActiveProject();
  const pdfAdapter = usePdfAdapterUpload();
  const documentFacade = usePdfViewerDocumentFacadeRuntime();
  const { ensureProjectByName } = useProjectActions({
    activeProjectId: projectId,
    apiUrl,
    projectId: requestedProjectId,
    setProjectScopedRouteState,
  });
  const uploadDrafts = useLocalUploadDraftRuntime({
    apiUrl,
    projectId,
    viewerState: documentFacade.viewerState,
  });
  const uploadActions = useLocalUploadActionsRuntime({
    apiUrl,
    ensureProjectByName,
    getViewerState: pdfAdapter.getViewerState,
    openLocalBuffer: pdfAdapter.openLocalBuffer,
    projectId,
    uploadDrafts,
  });
  const uploadFacade = useMemo<PdfViewerUploadContextValue>(
    () => ({
      localUploadRowStateByViewerId:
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

  return (
    <PdfViewerUploadRuntimeContext.Provider
      value={{
        localUploadBackendDocumentIds:
          uploadDrafts.localUploadBackendDocumentIds,
      }}
    >
      <PdfViewerUploadProvider value={uploadFacade}>
        {children}
      </PdfViewerUploadProvider>
    </PdfViewerUploadRuntimeContext.Provider>
  );
}

export function usePdfViewerUploadRuntime() {
  const context = use(PdfViewerUploadRuntimeContext);
  if (!context) {
    throw new Error(
      "usePdfViewerUploadRuntime must be used within a PdfViewerUploadRuntime",
    );
  }
  return context;
}
