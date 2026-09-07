"use client";

import { createContext, use } from "react";

import type { useEmbedPdfAdapter } from "./use-embedpdf-adapter";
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

export const PdfAdapterDocumentContext = createContext<
  PdfAdapterDocumentSlice | undefined
>(undefined);
export const PdfAdapterGeometryContext = createContext<
  PdfAdapterGeometrySlice | undefined
>(undefined);
export const PdfAdapterCurrentContext = createContext<
  PdfAdapterCurrentSlice | undefined
>(undefined);
export const PdfAdapterAnnotationContext = createContext<
  PdfAdapterAnnotationSlice | undefined
>(undefined);
export const PdfAdapterHighlightContext = createContext<
  PdfAdapterHighlightSlice | undefined
>(undefined);
export const PdfAdapterUploadContext = createContext<
  PdfAdapterUploadSlice | undefined
>(undefined);
export const PdfAdapterSelectionContext = createContext<
  PdfAdapterSelectionSlice | undefined
>(undefined);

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
