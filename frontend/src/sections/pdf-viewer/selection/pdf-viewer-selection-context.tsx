"use client";

import { createContext, use } from "react";

import type {
  PendingSelectionAdmissionResult,
  PendingSelectionEntry,
} from "@/providers/selection";
import type { ViewerSelectionDraft } from "./selection-resolution-controller";

export interface PdfViewerSelectionContextValue {
  viewerSelectionDraft: ViewerSelectionDraft | null;
  addDraftToContext: (
    revision: number,
  ) => PendingSelectionAdmissionResult | null;
  removePendingEntries: (
    entries: readonly Pick<PendingSelectionEntry, "id">[],
  ) => void;
}

export const PdfViewerSelectionContext = createContext<
  PdfViewerSelectionContextValue | undefined
>(undefined);

export function usePdfViewerSelection() {
  const context = use(PdfViewerSelectionContext);
  if (!context) {
    throw new Error(
      "usePdfViewerSelection must be used within a PdfViewerSelectionRuntime",
    );
  }
  return context;
}
