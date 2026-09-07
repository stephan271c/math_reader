"use client";

import { useMemo, type ReactNode } from "react";
import {
  PdfAdapterDocumentContext,
  PdfAdapterGeometryContext,
  PdfAdapterCurrentContext,
  PdfAdapterAnnotationContext,
  PdfAdapterHighlightContext,
  PdfAdapterUploadContext,
  PdfAdapterSelectionContext,
  type PdfViewerAdapterRuntimeValue,
} from "./pdf-viewer-adapter-context";
import type {
  PdfAdapterAnnotationSlice,
  PdfAdapterCurrentSlice,
  PdfAdapterDocumentSlice,
  PdfAdapterGeometrySlice,
  PdfAdapterHighlightSlice,
  PdfAdapterSelectionSlice,
  PdfAdapterUploadSlice,
} from "./types";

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
