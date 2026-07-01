import type { ResolvedSelection } from "@/lib/backend-api";
import type { PendingSelection } from "@/lib/chat-scope";
import {
  pendingSelectionFromResolutionFailure,
  pendingSelectionFromResolvedSelection,
} from "@/lib/embedpdf-selection";
import {
  normalizeRegions,
  type DrawableHighlightRegion,
} from "@/lib/pdf-highlights";

export interface ResolvedSelectionData {
  pendingSelection: PendingSelection;
  expansionHighlightRegions: DrawableHighlightRegion[] | null;
}

export function fallbackSelectionData(
  rawSelection: PendingSelection,
  backendDocumentId: string,
): PendingSelection {
  return pendingSelectionFromResolutionFailure(rawSelection, backendDocumentId);
}

export function resolvedSelectionData(
  rawSelection: PendingSelection,
  backendDocumentId: string,
  resolved: ResolvedSelection,
): ResolvedSelectionData {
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
