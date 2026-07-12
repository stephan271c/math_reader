"use client";

import { createContext, use, useMemo, type ReactNode } from "react";

import { useEmbedPdfAdapter } from "./use-embedpdf-adapter";
import type {
  PdfAdapterAnnotationSlice,
  PdfAdapterCurrentSlice,
  PdfAdapterDocumentSlice,
  PdfAdapterGeometrySlice,
  PdfAdapterHighlightSlice,
  PdfAdapterIdentitySlice,
  PdfAdapterSelectionSlice,
  PdfAdapterUploadSlice,
} from "./types";

export type PdfViewerAdapterRuntimeValue = ReturnType<
  typeof useEmbedPdfAdapter
>;

const PdfAdapterDocumentContext = createContext<
  PdfAdapterDocumentSlice | undefined
>(undefined);
const PdfAdapterGeometryContext = createContext<
  PdfAdapterGeometrySlice | undefined
>(undefined);
const PdfAdapterCurrentContext = createContext<
  PdfAdapterCurrentSlice | undefined
>(undefined);
const PdfAdapterIdentityContext = createContext<
  PdfAdapterIdentitySlice | undefined
>(undefined);
const PdfAdapterAnnotationContext = createContext<
  PdfAdapterAnnotationSlice | undefined
>(undefined);
const PdfAdapterHighlightContext = createContext<
  PdfAdapterHighlightSlice | undefined
>(undefined);
const PdfAdapterSelectionContext = createContext<
  PdfAdapterSelectionSlice | undefined
>(undefined);
const PdfAdapterUploadContext = createContext<
  PdfAdapterUploadSlice | undefined
>(undefined);

export function PdfViewerAdapterProvider({
  children,
  value,
}: {
  children: ReactNode;
  value: PdfViewerAdapterRuntimeValue;
}) {
  const documentValue = useMemo<PdfAdapterDocumentSlice>(
    () => ({
      actions: value.actions,
      state: value.state,
    }),
    [value.actions, value.state],
  );
  const geometryValue = useMemo<PdfAdapterGeometrySlice>(
    () => ({ geometry: value.geometry }),
    [value.geometry],
  );
  const currentValue = useMemo<PdfAdapterCurrentSlice>(
    () => ({
      getCurrentPageByDocument: value.selectors.getCurrentPageByDocument,
      getViewerSnapshot: value.selectors.getViewerSnapshot,
      getViewerState: value.selectors.getViewerState,
    }),
    [
      value.selectors.getCurrentPageByDocument,
      value.selectors.getViewerSnapshot,
      value.selectors.getViewerState,
    ],
  );
  const identityValue = useMemo<PdfAdapterIdentitySlice>(
    () => ({
      getViewerState: value.selectors.getViewerState,
    }),
    [value.selectors.getViewerState],
  );
  const annotationValue = useMemo<PdfAdapterAnnotationSlice>(
    () => ({
      annotationAutosavePort: value.annotationAutosavePort,
    }),
    [value.annotationAutosavePort],
  );
  const highlightValue = useMemo<PdfAdapterHighlightSlice>(
    () => ({
      citationHighlightPort: value.citationHighlightPort,
      openBackendDocument: value.actions.openBackendDocument,
      transientAnnotationPort: value.transientAnnotationPort,
    }),
    [
      value.actions.openBackendDocument,
      value.citationHighlightPort,
      value.transientAnnotationPort,
    ],
  );
  const selectionValue = useMemo<PdfAdapterSelectionSlice>(
    () => ({
      getViewerState: value.selectors.getViewerState,
    }),
    [value.selectors.getViewerState],
  );
  const uploadValue = useMemo<PdfAdapterUploadSlice>(
    () => ({
      getViewerState: value.selectors.getViewerState,
      openLocalBuffer: value.actions.openLocalBuffer,
    }),
    [value.actions.openLocalBuffer, value.selectors.getViewerState],
  );

  return (
    <PdfAdapterDocumentContext.Provider value={documentValue}>
      <PdfAdapterGeometryContext.Provider value={geometryValue}>
        <PdfAdapterCurrentContext.Provider value={currentValue}>
          <PdfAdapterIdentityContext.Provider value={identityValue}>
            <PdfAdapterAnnotationContext.Provider value={annotationValue}>
              <PdfAdapterHighlightContext.Provider value={highlightValue}>
                <PdfAdapterSelectionContext.Provider value={selectionValue}>
                  <PdfAdapterUploadContext.Provider value={uploadValue}>
                    {children}
                  </PdfAdapterUploadContext.Provider>
                </PdfAdapterSelectionContext.Provider>
              </PdfAdapterHighlightContext.Provider>
            </PdfAdapterAnnotationContext.Provider>
          </PdfAdapterIdentityContext.Provider>
        </PdfAdapterCurrentContext.Provider>
      </PdfAdapterGeometryContext.Provider>
    </PdfAdapterDocumentContext.Provider>
  );
}

function useRequiredAdapterSlice<T>(
  context: T | undefined,
  hookName: string,
): T {
  if (!context) {
    throw new Error(
      `${hookName} must be used within a PdfViewerAdapterRuntime`,
    );
  }
  return context;
}

export function usePdfAdapterDocument() {
  return useRequiredAdapterSlice(
    use(PdfAdapterDocumentContext),
    "usePdfAdapterDocument",
  );
}

export function usePdfAdapterGeometry() {
  return useRequiredAdapterSlice(
    use(PdfAdapterGeometryContext),
    "usePdfAdapterGeometry",
  );
}

export function usePdfAdapterCurrent() {
  return useRequiredAdapterSlice(
    use(PdfAdapterCurrentContext),
    "usePdfAdapterCurrent",
  );
}

export function usePdfAdapterIdentity() {
  return useRequiredAdapterSlice(
    use(PdfAdapterIdentityContext),
    "usePdfAdapterIdentity",
  );
}

export function usePdfAdapterAnnotation() {
  return useRequiredAdapterSlice(
    use(PdfAdapterAnnotationContext),
    "usePdfAdapterAnnotation",
  );
}

export function usePdfAdapterHighlight() {
  return useRequiredAdapterSlice(
    use(PdfAdapterHighlightContext),
    "usePdfAdapterHighlight",
  );
}

export function usePdfAdapterSelection() {
  return useRequiredAdapterSlice(
    use(PdfAdapterSelectionContext),
    "usePdfAdapterSelection",
  );
}

export function usePdfAdapterUpload() {
  return useRequiredAdapterSlice(
    use(PdfAdapterUploadContext),
    "usePdfAdapterUpload",
  );
}
