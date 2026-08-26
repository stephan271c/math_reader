"use client";

import { createContext, use, useMemo, type ReactNode } from "react";

import { useEmbedPdfAdapter } from "./use-embedpdf-adapter";
import type {
  PdfAdapterAnnotationSlice,
  PdfAdapterCurrentSlice,
  PdfAdapterDocumentSlice,
  PdfAdapterGeometrySlice,
  PdfAdapterHighlightSlice,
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
const PdfAdapterAnnotationContext = createContext<
  PdfAdapterAnnotationSlice | undefined
>(undefined);
const PdfAdapterHighlightContext = createContext<
  PdfAdapterHighlightSlice | undefined
>(undefined);
const PdfAdapterUploadContext = createContext<
  PdfAdapterUploadSlice | undefined
>(undefined);
const PdfAdapterSelectionContext = createContext<
  PdfAdapterSelectionSlice | undefined
>(undefined);

export function PdfViewerAdapterProvider({
  children,
  value,
}: {
  children?: ReactNode;
  value: PdfViewerAdapterRuntimeValue;
}) {
  const documentValue = useMemo<PdfAdapterDocumentSlice>(
    () => ({
      actions: value.actions,
      snapshot: value.snapshot,
    }),
    [value.actions, value.snapshot],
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
  const annotationValue = useMemo<PdfAdapterAnnotationSlice>(
    () => ({
      annotationAutosavePort: value.annotationAutosavePort,
    }),
    [value.annotationAutosavePort],
  );
  const highlightValue = useMemo<PdfAdapterHighlightSlice>(
    () => ({
      annotationCapabilityRevision: value.annotationCapabilityRevision,
      citationHighlightPort: value.citationHighlightPort,
      openBackendDocument: value.actions.openBackendDocument,
      transientAnnotationPort: value.transientAnnotationPort,
    }),
    [
      value.annotationCapabilityRevision,
      value.actions.openBackendDocument,
      value.citationHighlightPort,
      value.transientAnnotationPort,
    ],
  );
  const uploadValue = useMemo<PdfAdapterUploadSlice>(
    () => ({
      getViewerState: value.selectors.getViewerState,
      openLocalBuffer: value.actions.openLocalBuffer,
      viewerState: value.snapshot.viewerState,
    }),
    [
      value.actions.openLocalBuffer,
      value.selectors.getViewerState,
      value.snapshot.viewerState,
    ],
  );
  const selectionValue = useMemo<PdfAdapterSelectionSlice>(
    () => ({ selectionPort: value.selectionPort }),
    [value.selectionPort],
  );

  return (
    <PdfAdapterDocumentContext.Provider value={documentValue}>
      <PdfAdapterGeometryContext.Provider value={geometryValue}>
        <PdfAdapterCurrentContext.Provider value={currentValue}>
          <PdfAdapterAnnotationContext.Provider value={annotationValue}>
            <PdfAdapterHighlightContext.Provider value={highlightValue}>
              <PdfAdapterUploadContext.Provider value={uploadValue}>
                <PdfAdapterSelectionContext.Provider value={selectionValue}>
                  {children}
                </PdfAdapterSelectionContext.Provider>
              </PdfAdapterUploadContext.Provider>
            </PdfAdapterHighlightContext.Provider>
          </PdfAdapterAnnotationContext.Provider>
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

export function usePdfAdapterSelection() {
  return useRequiredAdapterSlice(
    use(PdfAdapterSelectionContext),
    "usePdfAdapterSelection",
  );
}
