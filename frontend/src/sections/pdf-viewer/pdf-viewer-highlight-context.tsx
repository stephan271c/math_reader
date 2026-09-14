"use client";

import { createContext, use } from "react";

import type { DrawableHighlightRegion } from "@/lib/pdf/highlights";
import type {
  DocumentHighlightFocusReservation,
  DocumentNavigationOutcome,
} from "./highlights/transient-highlight-controller";
import type { TransientHighlightOwnerKey } from "./highlights/transient-highlights";
import type { ClearDocumentHighlightsTarget } from "./pdf-viewer-facade-types";

export interface PdfViewerHighlightContextValue {
  navigateBackendDocumentRegions: (
    backendDocumentId: string,
    regions: DrawableHighlightRegion[],
    options?: {
      focusReservation?: DocumentHighlightFocusReservation;
      pageIndices?: number[];
    },
  ) => Promise<DocumentNavigationOutcome>;
  clearTransientHighlightOwner: (
    target: ClearDocumentHighlightsTarget,
    ownerKey: TransientHighlightOwnerKey,
  ) => boolean;
  highlightBackendDocumentRegions: (
    backendDocumentId: string,
    regions: DrawableHighlightRegion[],
    options?: {
      focusReservation?: DocumentHighlightFocusReservation;
      navigationPageIndices?: number[];
      navigationRegions?: DrawableHighlightRegion[];
      pageIndices?: number[];
    },
  ) => Promise<boolean>;
  reserveDocumentHighlightFocus: () => DocumentHighlightFocusReservation;
}

export const PdfViewerHighlightContext = createContext<
  PdfViewerHighlightContextValue | undefined
>(undefined);

export function usePdfViewerHighlights() {
  const context = use(PdfViewerHighlightContext);
  if (!context) {
    throw new Error(
      "usePdfViewerHighlights must be used within a PdfViewerProvider",
    );
  }
  return context;
}
