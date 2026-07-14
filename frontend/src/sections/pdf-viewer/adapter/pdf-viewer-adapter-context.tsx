"use client";

import { createContext, use, useMemo, type ReactNode } from "react";

import { useEmbedPdfAdapter } from "./use-embedpdf-adapter";
import type {
  PdfAdapterAnnotationSlice,
  PdfAdapterCurrentSlice,
  PdfAdapterDocumentSlice,
  PdfAdapterGeometrySlice,
  PdfAdapterHighlightSlice,
  PdfAdapterUploadSlice,
  PdfAdapterViewerStateSlice,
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
const PdfAdapterViewerStateContext = createContext<
  PdfAdapterViewerStateSlice | undefined
>(undefined);
const PdfAdapterAnnotationContext = createContext<
  PdfAdapterAnnotationSlice | undefined
>(undefined);
const PdfAdapterHighlightContext = createContext<
  PdfAdapterHighlightSlice | undefined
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
  const viewerStateValue = useMemo<PdfAdapterViewerStateSlice>(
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
          <PdfAdapterViewerStateContext.Provider value={viewerStateValue}>
            <PdfAdapterAnnotationContext.Provider value={annotationValue}>
              <PdfAdapterHighlightContext.Provider value={highlightValue}>
                <PdfAdapterUploadContext.Provider value={uploadValue}>
                  {children}
                </PdfAdapterUploadContext.Provider>
              </PdfAdapterHighlightContext.Provider>
            </PdfAdapterAnnotationContext.Provider>
          </PdfAdapterViewerStateContext.Provider>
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

export function usePdfAdapterViewerState() {
  return useRequiredAdapterSlice(
    use(PdfAdapterViewerStateContext),
    "usePdfAdapterViewerState",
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

export function usePdfAdapterUpload() {
  return useRequiredAdapterSlice(
    use(PdfAdapterUploadContext),
    "usePdfAdapterUpload",
  );
}
