import type { ResolvedSelection } from "@/lib/api/backend";
import type { PendingSelection } from "@/lib/chat/scope";
import { pendingSelectionFromResolvedSelection } from "@/lib/pdf/selection";
import {
  normalizeRegions,
  type DrawableHighlightRegion,
} from "@/lib/pdf/highlights";

export interface ResolvedSelectionData {
  pendingSelection: PendingSelection;
  expansionHighlightRegions: DrawableHighlightRegion[] | null;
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
  return {
    pendingSelection: pendingSelectionFromResolvedSelection(
      rawSelection,
      backendDocumentId,
      resolved,
    ),
    expansionHighlightRegions: resolved.selection_expansion
      ? normalizeRegions(resolved.line_regions)
      : null,
  };
}
