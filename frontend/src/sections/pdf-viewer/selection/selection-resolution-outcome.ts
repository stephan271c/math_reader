import type { ResolvedSelection } from "@/lib/api/backend";
import type { PendingSelection } from "@/lib/chat/scope";
import type { DrawableHighlightRegion } from "@/lib/pdf/highlights";
import {
  pendingSelectionFromResolvedSelection,
  pendingSelectionHighlightRegions,
} from "@/lib/pdf/selection";

export interface ResolvedSelectionData {
  pendingSelection: PendingSelection;
  highlightRegions: DrawableHighlightRegion[];
}

export function resolvedSelectionData(
  rawSelection: PendingSelection,
  backendDocumentId: string,
  resolved: ResolvedSelection,
): ResolvedSelectionData {
  if (resolved.document_id !== backendDocumentId) {
    throw new Error(
      `Resolved selection document identity mismatch: expected ${backendDocumentId}, received ${resolved.document_id}.`,
    );
  }
  const pendingSelection = pendingSelectionFromResolvedSelection(
    rawSelection,
    backendDocumentId,
    resolved,
  );
  return {
    pendingSelection,
    highlightRegions: pendingSelectionHighlightRegions(pendingSelection),
  };
}
