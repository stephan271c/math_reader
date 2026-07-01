import type { ResolvedSelection } from "@/lib/backend-api";
import {
  isPendingSelectionValidationError,
  type PendingSelection,
} from "@/lib/chat-scope";
import {
  pendingSelectionFromResolutionFailure,
  pendingSelectionFromResolvedSelection,
} from "@/lib/embedpdf-selection";
import {
  normalizeRegions,
  type DrawableHighlightRegion,
} from "@/lib/pdf-highlights";

export interface SelectionResolutionOutcome {
  pendingSelection: PendingSelection;
  highlightRegions: DrawableHighlightRegion[] | null;
  fallbackError: unknown | null;
}

export function selectionResolutionFailureOutcome(
  rawSelection: PendingSelection,
  backendDocumentId: string,
  fallbackError: unknown,
): SelectionResolutionOutcome {
  return {
    pendingSelection: pendingSelectionFromResolutionFailure(
      rawSelection,
      backendDocumentId,
    ),
    highlightRegions: null,
    fallbackError,
  };
}

export function selectionResolutionSuccessOutcome(
  rawSelection: PendingSelection,
  backendDocumentId: string,
  resolved: ResolvedSelection,
): SelectionResolutionOutcome {
  try {
    return {
      pendingSelection: pendingSelectionFromResolvedSelection(
        rawSelection,
        backendDocumentId,
        resolved,
      ),
      highlightRegions: resolved.selection_expansion
        ? normalizeRegions(resolved.line_regions)
        : null,
      fallbackError: null,
    };
  } catch (error) {
    if (!isPendingSelectionValidationError(error)) {
      throw error;
    }
    return selectionResolutionFailureOutcome(
      rawSelection,
      backendDocumentId,
      error,
    );
  }
}
