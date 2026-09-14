"use client";

import { createContext, use } from "react";

import type {
  PendingSelectionAdmissionResult,
  PendingSelectionEntry,
} from "@/providers/selection";
import type { CanonicalThreadId } from "@/lib/chat/canonical-thread-id";
import type { DocumentHighlightFailure } from "../highlights/transient-highlight-controller";
import type { ViewerSelectionDraft } from "./selection-resolution-controller";

export type ActiveThreadSelectionHandoff = Readonly<{
  entries: readonly PendingSelectionEntry[];
  localThreadId: string;
  projectId: string;
  revision: number;
  submissionId: string;
  threadId: CanonicalThreadId;
}>;

export type ActiveThreadSelectionHandoffAcknowledgement = Readonly<{
  entryId: string;
  regions: readonly PendingSelectionEntry["highlightRegions"][number][];
}>;

export type PdfCommentOpenOutcome =
  | { status: "opened" | "blocked" | "unavailable" | "cancelled" }
  | { status: "failed"; failure: DocumentHighlightFailure };

export interface PdfViewerSelectionContextValue {
  deletePendingSelectionComment: (id: string) => void;
  getPendingSelectionSourceRects: (id: string) => DOMRect[];
  activeThreadSelectionHandoff: ActiveThreadSelectionHandoff | null;
  acknowledgeActiveThreadSelectionHandoff: (
    revision: number,
    acknowledgements: readonly ActiveThreadSelectionHandoffAcknowledgement[],
  ) => void;
  viewerSelectionDraft: ViewerSelectionDraft | null;
  addDraftToContext: (
    revision: number,
  ) => PendingSelectionAdmissionResult | null;
  openPendingSelectionComment: (
    id: string,
    navigate?: boolean,
    returnFocus?: HTMLElement | null,
  ) => Promise<PdfCommentOpenOutcome>;
  handoffPendingEntries: (
    scope: Readonly<{
      localThreadId: string;
      projectId: string;
      submissionId: string;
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
