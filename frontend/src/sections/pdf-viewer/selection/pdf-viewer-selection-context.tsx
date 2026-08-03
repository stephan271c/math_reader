"use client";

import { createContext, use } from "react";

import type {
  PendingSelectionAdmissionResult,
  PendingSelectionEntry,
} from "@/providers/selection";
import type { CanonicalThreadId } from "@/lib/chat/canonical-thread-id";
import type { ViewerSelectionDraft } from "./selection-resolution-controller";

export type ActiveThreadSelectionHandoff = Readonly<{
  apiUrl: string;
  entries: readonly PendingSelectionEntry[];
  projectId: string;
  revision: number;
  threadId: CanonicalThreadId;
}>;

export interface PdfViewerSelectionContextValue {
  activeThreadSelectionHandoff: ActiveThreadSelectionHandoff | null;
  acknowledgeActiveThreadSelectionHandoff: (revision: number) => void;
  viewerSelectionDraft: ViewerSelectionDraft | null;
  addDraftToContext: (
    revision: number,
  ) => PendingSelectionAdmissionResult | null;
  handoffPendingEntries: (
    scope: Readonly<{
      apiUrl: string;
      projectId: string;
      threadId: CanonicalThreadId;
    }>,
    entries: readonly PendingSelectionEntry[],
  ) => void;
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
