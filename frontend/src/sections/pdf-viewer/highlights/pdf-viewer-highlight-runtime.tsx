"use client";

/* eslint-disable react-refresh/only-export-components -- the runtime providers and consumer hook form one feature boundary. */

import {
  createContext,
  use,
  useCallback,
  useLayoutEffect,
  useMemo,
  type ReactNode,
} from "react";

import { useLatestRef } from "@/hooks/use-latest-ref";
import { useProjectDocuments } from "@/hooks/use-server-state";
import { usePdfAdapterHighlight } from "@/sections/pdf-viewer/adapter/pdf-viewer-adapter-context";
import { usePdfViewerDocument } from "@/sections/pdf-viewer/pdf-viewer-document-context";
import { usePdfViewerIdentityRuntime } from "@/sections/pdf-viewer/pdf-viewer-identity-context";
import {
  PdfViewerHighlightContext,
  type PdfViewerHighlightContextValue,
} from "@/sections/pdf-viewer/pdf-viewer-highlight-context";
import { useWorkspaceScope } from "@/sections/workspace/workspace-scope";
import { useWorkspaceArtifact } from "@/sections/workspace/workspace-artifact-context";
import { ensureBackendDocumentOpen as ensureBackendDocumentOpenById } from "./ensure-backend-document-open";
import { useDocumentHighlightActions } from "./use-document-highlight-actions";
import { useTransientHighlights } from "./use-transient-highlights";

type TransientHighlights = ReturnType<typeof useTransientHighlights>;

type PdfViewerHighlightRuntimeValue = {
  clearDocumentHighlights: TransientHighlights["clearDocumentHighlights"];
  clearTransientHighlightOwner: TransientHighlights["clearTransientHighlightOwner"];
  facade: PdfViewerHighlightContextValue;
  replaceTransientHighlightOwner: TransientHighlights["replaceTransientHighlightOwner"];
};

const PdfViewerHighlightRuntimeContext = createContext<
  PdfViewerHighlightRuntimeValue | undefined
>(undefined);

export function PdfViewerHighlightRuntime({
  children,
}: {
  children: ReactNode;
}) {
  const { apiUrl, activeProjectId: projectId, threadId } = useWorkspaceScope();
  const { showPdf } = useWorkspaceArtifact();
  const pdfAdapter = usePdfAdapterHighlight();
  const documentFacade = usePdfViewerDocument();
  const viewerIdentity = usePdfViewerIdentityRuntime();
  const { isBackendDocumentOpen } = viewerIdentity;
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
  const { clearCitationFocusHighlights } = transientHighlights;
  useLayoutEffect(() => {
    clearCitationFocusHighlights();
  }, [clearCitationFocusHighlights, projectId, threadId]);
  const ensureBackendDocumentOpen = useCallback(
    (backendDocumentId: string) =>
      ensureBackendDocumentOpenById({
        backendDocumentId,
        isBackendDocumentOpen,
        openBackendDocument: pdfAdapter.openBackendDocument,
        projectDocuments: projectDocumentsRef.current,
      }),
    [
      isBackendDocumentOpen,
      pdfAdapter.openBackendDocument,
      projectDocumentsRef,
    ],
  );
  const {
    navigateBackendDocumentRegions,
    highlightBackendDocumentRegions,
    reserveDocumentHighlightFocus,
  } = useDocumentHighlightActions({
    adapter: pdfAdapter.citationHighlightPort,
    controller: transientHighlights,
    ensureBackendDocumentOpen,
  });
  const facade = useMemo<PdfViewerHighlightContextValue>(
    () => ({
      clearTransientHighlightOwner:
        transientHighlights.clearTransientHighlightOwner,
      navigateBackendDocumentRegions: (...args) => {
        if (!args[2]?.focusReservation) showPdf();
        return navigateBackendDocumentRegions(...args);
      },
      highlightBackendDocumentRegions: (...args) => {
        if (!args[2]?.focusReservation) showPdf();
        return highlightBackendDocumentRegions(...args);
      },
      reserveDocumentHighlightFocus: () => {
        showPdf();
        return reserveDocumentHighlightFocus();
      },
    }),
    [
      navigateBackendDocumentRegions,
      highlightBackendDocumentRegions,
      reserveDocumentHighlightFocus,
      showPdf,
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
}: PdfViewerHighlightRuntimeValue & { children?: ReactNode }) {
  const highlightController = useMemo<PdfViewerHighlightRuntimeValue>(
    () => ({
      clearDocumentHighlights,
      clearTransientHighlightOwner,
      facade,
      replaceTransientHighlightOwner,
    }),
    [
      clearDocumentHighlights,
      clearTransientHighlightOwner,
      facade,
      replaceTransientHighlightOwner,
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
