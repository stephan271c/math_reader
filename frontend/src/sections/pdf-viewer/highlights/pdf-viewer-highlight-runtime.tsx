"use client";

import { createContext, use, useMemo, type ReactNode } from "react";

import { useActiveProject } from "@/hooks/use-active-project";
import { useProjectDocuments } from "@/hooks/use-server-state";
import { usePdfViewerAdapter } from "@/sections/pdf-viewer/adapter/pdf-viewer-adapter-context";
import { usePdfViewerDocumentFacadeRuntime } from "@/sections/pdf-viewer/pdf-viewer-document-runtime";
import { usePdfViewerIdentityRuntime } from "@/sections/pdf-viewer/pdf-viewer-identity-runtime";
import { PdfViewerHighlightProvider } from "@/sections/pdf-viewer/pdf-viewer-highlight-context";
import { usePdfViewerHighlightController } from "./use-pdf-viewer-highlight-controller";

type PdfViewerHighlightRuntimeValue = ReturnType<
  typeof usePdfViewerHighlightController
>;

const PdfViewerHighlightRuntimeContext = createContext<
  PdfViewerHighlightRuntimeValue | undefined
>(undefined);

export function PdfViewerHighlightRuntime({
  children,
}: {
  children: ReactNode;
}) {
  const { apiUrl, activeProjectId: projectId } = useActiveProject();
  const pdfAdapter = usePdfViewerAdapter();
  const documentFacade = usePdfViewerDocumentFacadeRuntime();
  const viewerIdentity = usePdfViewerIdentityRuntime();
  const projectDocumentsQuery = useProjectDocuments(apiUrl, projectId);
  const projectDocuments = useMemo(
    () => projectDocumentsQuery.data ?? [],
    [projectDocumentsQuery.data],
  );
  const highlightController = usePdfViewerHighlightController({
    citationHighlightPort: pdfAdapter.citationHighlightPort,
    openBackendDocument: pdfAdapter.actions.openBackendDocument,
    projectDocuments,
    transientAnnotationPort: pdfAdapter.transientAnnotationPort,
    viewerIdentity,
    viewerState: documentFacade.viewerState,
  });

  return (
    <PdfViewerHighlightRuntimeContext.Provider value={highlightController}>
      <PdfViewerHighlightProvider value={highlightController.facade}>
        {children}
      </PdfViewerHighlightProvider>
    </PdfViewerHighlightRuntimeContext.Provider>
  );
}

export function usePdfViewerHighlightRuntime() {
  const context = use(PdfViewerHighlightRuntimeContext);
  if (!context) {
    throw new Error(
      "usePdfViewerHighlightRuntime must be used within a PdfViewerHighlightRuntime",
    );
  }
  return context;
}
