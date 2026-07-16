"use client";

/* eslint-disable react-refresh/only-export-components -- the runtime providers and consumer hook form one feature boundary. */

import { createContext, use, useMemo, type ReactNode } from "react";

import { useProjectActions } from "@/hooks/use-project-actions";
import { useWorkspaceScope } from "@/sections/workspace/workspace-scope";
import { useWorkspaceNavigation } from "@/sections/workspace/workspace-navigation";
import { usePdfAdapterUpload } from "@/sections/pdf-viewer/adapter/pdf-viewer-adapter-context";
import {
  PdfViewerUploadContext,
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

export function PdfViewerUploadRuntime({ children }: { children: ReactNode }) {
  const { apiUrl, activeProjectId: projectId } = useWorkspaceScope();
  const pdfAdapter = usePdfAdapterUpload();
  const { ensureProjectByName } = useProjectActions();
  const { selectProject } = useWorkspaceNavigation();
  const uploadDrafts = useLocalUploadDraftRuntime({
    apiUrl,
    projectId,
    viewerState: pdfAdapter.viewerState,
  });
  const uploadActions = useLocalUploadActionsRuntime({
    apiUrl,
    ensureProjectByName,
    getViewerState: pdfAdapter.getViewerState,
    openLocalBuffer: pdfAdapter.openLocalBuffer,
    projectId,
    selectProject,
    uploadDrafts,
  });
  const uploadFacade = useMemo<PdfViewerUploadContextValue>(
    () => ({
      localUploadRowStateByViewerId: uploadDrafts.localUploadListStateByTempId,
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
    <PdfViewerUploadRuntimeProviders
      localUploadBackendDocumentIds={uploadDrafts.localUploadBackendDocumentIds}
      uploadFacade={uploadFacade}
    >
      {children}
    </PdfViewerUploadRuntimeProviders>
  );
}

export function PdfViewerUploadRuntimeProviders({
  children,
  localUploadBackendDocumentIds,
  uploadFacade,
}: {
  children?: ReactNode;
  localUploadBackendDocumentIds: Record<string, string>;
  uploadFacade: PdfViewerUploadContextValue;
}) {
  const uploadRuntime = useMemo<PdfViewerUploadRuntimeValue>(
    () => ({ localUploadBackendDocumentIds }),
    [localUploadBackendDocumentIds],
  );

  return (
    <PdfViewerUploadRuntimeContext.Provider value={uploadRuntime}>
      <PdfViewerUploadContext.Provider value={uploadFacade}>
        {children}
      </PdfViewerUploadContext.Provider>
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
