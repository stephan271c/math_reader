"use client";

import { createContext, use, type ReactNode } from "react";

import type { DrawableHighlightRegion } from "@/lib/pdf-highlights";
import type { DocumentHighlightFocusReservation } from "./highlights/transient-highlight-controller";
import type { ClearDocumentHighlightsTarget } from "./pdf-viewer-facade-types";

export interface PdfViewerHighlightContextValue {
  clearDocumentHighlights: (target: ClearDocumentHighlightsTarget) => boolean;
  highlightBackendDocumentRegions: (
    backendDocumentId: string,
    regions: DrawableHighlightRegion[],
    options?: {
      focusReservation?: DocumentHighlightFocusReservation;
      pageIndices?: number[];
    },
  ) => Promise<boolean>;
  reserveDocumentHighlightFocus: () => DocumentHighlightFocusReservation;
}

export const PdfViewerHighlightContext = createContext<
  PdfViewerHighlightContextValue | undefined
>(undefined);

export function PdfViewerHighlightProvider({
  children,
  value,
}: {
  children: ReactNode;
  value: PdfViewerHighlightContextValue;
}) {
  return (
    <PdfViewerHighlightContext.Provider value={value}>
      {children}
    </PdfViewerHighlightContext.Provider>
  );
}

export function usePdfViewerHighlights() {
  const context = use(PdfViewerHighlightContext);
  if (!context) {
    throw new Error(
      "usePdfViewerHighlights must be used within a PdfViewerProvider",
    );
  }
  return context;
}
