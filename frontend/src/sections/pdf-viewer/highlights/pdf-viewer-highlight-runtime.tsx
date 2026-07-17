"use client";

/* eslint-disable react-refresh/only-export-components -- the runtime providers and consumer hook form one feature boundary. */

import {
  createContext,
  use,
  useCallback,
  useMemo,
  type ReactNode,
} from "react";

import { useLatestRef } from "@/hooks/use-latest-ref";
import { useProjectDocuments } from "@/hooks/use-server-state";
import { usePdfAdapterHighlight } from "@/sections/pdf-viewer/adapter/pdf-viewer-adapter-context";
import { usePdfViewerDocument } from "@/sections/pdf-viewer/pdf-viewer-document-context";
import { usePdfViewerIdentityRuntime } from "@/sections/pdf-viewer/pdf-viewer-identity-runtime";
import {
  PdfViewerHighlightContext,
  type PdfViewerHighlightContextValue,
} from "@/sections/pdf-viewer/pdf-viewer-highlight-context";
import { useWorkspaceScope } from "@/sections/workspace/workspace-scope";
import { ensureBackendDocumentOpen as ensureBackendDocumentOpenById } from "./ensure-backend-document-open";
import { useDocumentHighlightActions } from "./use-document-highlight-actions";
import { useTransientHighlights } from "./use-transient-highlights";

type TransientHighlights = ReturnType<typeof useTransientHighlights>;

type PdfViewerHighlightRuntimeValue = {
  clearDocumentHighlights: TransientHighlights["clearDocumentHighlights"];
  clearTransientHighlightOwner: TransientHighlights["clearTransientHighlightOwner"];
  facade: PdfViewerHighlightContextValue;
  replaceTransientHighlightOwner: TransientHighlights["replaceTransientHighlightOwner"];
  withTransientHighlightsSuspended: TransientHighlights["withTransientHighlightsSuspended"];
};

const PdfViewerHighlightRuntimeContext = createContext<
  PdfViewerHighlightRuntimeValue | undefined
>(undefined);

export function PdfViewerHighlightRuntime({
  children,
}: {
  children: ReactNode;
}) {
  const { apiUrl, activeProjectId: projectId } = useWorkspaceScope();
  const pdfAdapter = usePdfAdapterHighlight();
  const documentFacade = usePdfViewerDocument();
  const viewerIdentity = usePdfViewerIdentityRuntime();
  const projectDocumentsQuery = useProjectDocuments(apiUrl, projectId);
  const projectDocuments = useMemo(
    () => projectDocumentsQuery.data ?? [],
    [projectDocumentsQuery.data],
  );
  const projectDocumentsRef = useLatestRef(projectDocuments);
  const transientHighlights = useTransientHighlights({
    annotationPort: pdfAdapter.transientAnnotationPort,
    viewerIdentity,
    viewerState: documentFacade.viewerState,
  });
  const ensureBackendDocumentOpen = useCallback(
    (backendDocumentId: string) =>
      ensureBackendDocumentOpenById({
        backendDocumentId,
        isBackendDocumentOpen: viewerIdentity.isBackendDocumentOpen,
        openBackendDocument: pdfAdapter.openBackendDocument,
        projectDocuments: projectDocumentsRef.current,
      }),
    [pdfAdapter.openBackendDocument, projectDocumentsRef, viewerIdentity],
  );
  const { highlightBackendDocumentRegions, reserveDocumentHighlightFocus } =
    useDocumentHighlightActions({
      adapter: pdfAdapter.citationHighlightPort,
      controller: transientHighlights,
      ensureBackendDocumentOpen,
    });
  const facade = useMemo<PdfViewerHighlightContextValue>(
    () => ({
      clearTransientHighlightOwner:
        transientHighlights.clearTransientHighlightOwner,
      highlightBackendDocumentRegions,
      reserveDocumentHighlightFocus,
    }),
    [
      highlightBackendDocumentRegions,
      reserveDocumentHighlightFocus,
      transientHighlights.clearTransientHighlightOwner,
    ],
  );
  return (
    <PdfViewerHighlightRuntimeProviders
      clearDocumentHighlights={transientHighlights.clearDocumentHighlights}
      clearTransientHighlightOwner={
        transientHighlights.clearTransientHighlightOwner
      }
      facade={facade}
      replaceTransientHighlightOwner={
        transientHighlights.replaceTransientHighlightOwner
      }
      withTransientHighlightsSuspended={
        transientHighlights.withTransientHighlightsSuspended
      }
    >
      {children}
    </PdfViewerHighlightRuntimeProviders>
  );
}

export function PdfViewerHighlightRuntimeProviders({
  children,
  clearDocumentHighlights,
  clearTransientHighlightOwner,
  facade,
  replaceTransientHighlightOwner,
  withTransientHighlightsSuspended,
}: PdfViewerHighlightRuntimeValue & { children?: ReactNode }) {
  const highlightController = useMemo<PdfViewerHighlightRuntimeValue>(
    () => ({
      clearDocumentHighlights,
      clearTransientHighlightOwner,
      facade,
      replaceTransientHighlightOwner,
      withTransientHighlightsSuspended,
    }),
    [
      clearDocumentHighlights,
      clearTransientHighlightOwner,
      facade,
      replaceTransientHighlightOwner,
      withTransientHighlightsSuspended,
    ],
  );

  return (
    <PdfViewerHighlightRuntimeContext.Provider value={highlightController}>
      <PdfViewerHighlightContext.Provider value={highlightController.facade}>
        {children}
      </PdfViewerHighlightContext.Provider>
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
