"use client";

import { createContext, use, useMemo, type ReactNode } from "react";

import { useCurrentPdfContext } from "./pdf-current-context";
import { usePdfViewerDocument } from "./pdf-viewer-document-context";
import type {
  PdfViewerActionsContextValue,
  PdfViewerContextType,
  PdfViewerStateContextValue,
} from "@/sections/pdf-viewer/pdf-viewer-facade-types";
import { usePdfViewerGeometry } from "./pdf-viewer-geometry-context";
import { usePdfViewerHighlights } from "./pdf-viewer-highlight-context";
import { usePdfViewerUpload } from "./pdf-viewer-upload-context";

export type {
  PdfViewerLayoutElementOptions,
  PdfViewerLayoutElements,
  PdfViewportRect,
} from "@/sections/pdf-viewer/pdf-viewer-facade-types";

export const PdfViewerStateContext = createContext<
  PdfViewerStateContextValue | undefined
>(undefined);
export const PdfViewerActionsContext = createContext<
  PdfViewerActionsContextValue | undefined
>(undefined);
const PdfViewerContext = createContext<PdfViewerContextType | undefined>(
  undefined,
);

export function PdfViewerContextProvider({
  actionsValue,
  children,
  stateValue,
}: {
  actionsValue: PdfViewerActionsContextValue;
  children: ReactNode;
  stateValue: PdfViewerStateContextValue;
}) {
  const value = useMemo(
    () => ({ ...stateValue, ...actionsValue }),
    [actionsValue, stateValue],
  );

  return (
    <PdfViewerStateContext.Provider value={stateValue}>
      <PdfViewerActionsContext.Provider value={actionsValue}>
        <PdfViewerContext.Provider value={value}>
          {children}
        </PdfViewerContext.Provider>
      </PdfViewerActionsContext.Provider>
    </PdfViewerStateContext.Provider>
  );
}

export function PdfViewerCompatibilityProvider({
  children,
}: {
  children: ReactNode;
}) {
  const documentFacade = usePdfViewerDocument();
  const uploadFacade = usePdfViewerUpload();
  const highlightFacade = usePdfViewerHighlights();
  const geometryFacade = usePdfViewerGeometry();
  const currentPdfFacade = useCurrentPdfContext();

  const stateValue = useMemo<PdfViewerStateContextValue>(
    () => ({
      currentPageByDocument: documentFacade.currentPageByDocument,
      isReady: documentFacade.isReady,
      localUploadListStateByTempId:
        uploadFacade.localUploadListStateByTempId,
      viewerState: documentFacade.viewerState,
    }),
    [
      documentFacade.currentPageByDocument,
      documentFacade.isReady,
      documentFacade.viewerState,
      uploadFacade.localUploadListStateByTempId,
    ],
  );
  const actionsValue = useMemo<PdfViewerActionsContextValue>(
    () => ({
      activateDocument: documentFacade.activateDocument,
      backendDocumentIdForViewerId:
        geometryFacade.backendDocumentIdForViewerId,
      clearDocumentHighlights: highlightFacade.clearDocumentHighlights,
      closeDocument: documentFacade.closeDocument,
      getCurrentPdfContext: currentPdfFacade.getCurrentPdfContext,
      getPageContentBounds: geometryFacade.getPageContentBounds,
      getPageRectContentPosition: geometryFacade.getPageRectContentPosition,
      getViewerLayoutElements: geometryFacade.getViewerLayoutElements,
      getViewerLayoutMutationTarget:
        geometryFacade.getViewerLayoutMutationTarget,
      highlightBackendDocumentRegions:
        highlightFacade.highlightBackendDocumentRegions,
      isDocumentOpen: documentFacade.isDocumentOpen,
      openDocument: documentFacade.openDocument,
      openLocalDocument: uploadFacade.openLocalDocument,
      retryUpload: uploadFacade.retryUpload,
      setDocumentCurrentPage: documentFacade.setDocumentCurrentPage,
      subscribeToPdfViewportChanges:
        geometryFacade.subscribeToPdfViewportChanges,
    }),
    [
      currentPdfFacade.getCurrentPdfContext,
      documentFacade.activateDocument,
      documentFacade.closeDocument,
      documentFacade.isDocumentOpen,
      documentFacade.openDocument,
      documentFacade.setDocumentCurrentPage,
      geometryFacade.backendDocumentIdForViewerId,
      geometryFacade.getPageContentBounds,
      geometryFacade.getPageRectContentPosition,
      geometryFacade.getViewerLayoutElements,
      geometryFacade.getViewerLayoutMutationTarget,
      geometryFacade.subscribeToPdfViewportChanges,
      highlightFacade.clearDocumentHighlights,
      highlightFacade.highlightBackendDocumentRegions,
      uploadFacade.openLocalDocument,
      uploadFacade.retryUpload,
    ],
  );

  return (
    <PdfViewerContextProvider
      actionsValue={actionsValue}
      stateValue={stateValue}
    >
      {children}
    </PdfViewerContextProvider>
  );
}

export function usePdfViewerState() {
  const context = use(PdfViewerStateContext);
  if (!context) {
    throw new Error(
      "usePdfViewerState must be used within a PdfViewerProvider",
    );
  }
  return context;
}

export function usePdfViewerActions() {
  const context = use(PdfViewerActionsContext);
  if (!context) {
    throw new Error(
      "usePdfViewerActions must be used within a PdfViewerProvider",
    );
  }
  return context;
}

export function usePdfViewer() {
  const context = use(PdfViewerContext);
  if (!context) {
    throw new Error("usePdfViewer must be used within a PdfViewerProvider");
  }
  return context;
}
