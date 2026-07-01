"use client";

import { createContext, use, type ReactNode } from "react";

import { useActiveProject } from "@/hooks/use-active-project";
import { useProjectActions } from "@/hooks/use-project-actions";
import { usePdfViewerAdapter } from "@/sections/pdf-viewer/adapter/pdf-viewer-adapter-context";
import { usePdfViewerDocumentFacadeRuntime } from "@/sections/pdf-viewer/pdf-viewer-document-runtime";
import { PdfViewerUploadProvider } from "@/sections/pdf-viewer/pdf-viewer-upload-context";
import { usePdfViewerUploadController } from "./use-pdf-viewer-upload-controller";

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
  const pdfAdapter = usePdfViewerAdapter();
  const documentFacade = usePdfViewerDocumentFacadeRuntime();
  const { ensureProjectByName } = useProjectActions({
    activeProjectId: projectId,
    apiUrl,
    projectId: requestedProjectId,
    setProjectScopedRouteState,
  });
  const uploadController = usePdfViewerUploadController({
    apiUrl,
    ensureProjectByName,
    getViewerState: pdfAdapter.selectors.getViewerState,
    openLocalBuffer: pdfAdapter.actions.openLocalBuffer,
    projectId,
    viewerState: documentFacade.viewerState,
  });

  return (
    <PdfViewerUploadRuntimeContext.Provider
      value={{
        localUploadBackendDocumentIds:
          uploadController.localUploadBackendDocumentIds,
      }}
    >
      <PdfViewerUploadProvider value={uploadController.facade}>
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
