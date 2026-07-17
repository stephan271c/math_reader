import type { ResolvedSelection } from "@/lib/api/backend";
import {
  isPendingSelectionValidationError,
  type PendingSelection,
} from "@/lib/chat/scope";
import { buildPendingSelectionFromEmbedPdf } from "@/lib/pdf/selection";
import type { DrawableHighlightRegion } from "@/lib/pdf/highlights";
import type { ViewerState } from "@/lib/pdf/viewer-state";
import {
  selectionDocumentIdentitiesMatch,
  selectionDocumentIdentityForViewerId,
  type SelectionDocumentIdentity,
} from "@/lib/pdf/selection-document-identity";
import type { ViewerDocumentIdentityResolver } from "@/sections/pdf-viewer/pdf-viewer-document-identity";
import type { TransientHighlightOwnerMutationOutcome } from "@/sections/pdf-viewer/highlights/transient-highlight-controller";
import type { TransientHighlightOwnerKey } from "@/sections/pdf-viewer/highlights/transient-highlights";
import type {
  PdfFormattedSelection,
  PdfSelectionChange,
  PdfSelectionReader,
} from "@/sections/pdf-viewer/adapter/types";
import {
  fallbackSelectionData,
  resolvedSelectionData,
} from "./selection-resolution-outcome";

type SelectionResolutionViewerIdentity = Pick<
  ViewerDocumentIdentityResolver,
  "backendDocumentIdForViewerId" | "openViewerDocumentIdForBackendId"
>;

export type SelectionResolutionContext = Readonly<{
  apiUrl: string;
  clearTransientHighlightOwner: (
    viewerDocumentId: string,
    ownerKey: TransientHighlightOwnerKey,
  ) => boolean;
  clearPendingSelectionForDocument: (
    identity: SelectionDocumentIdentity,
  ) => void;
  getViewerState: () => ViewerState;
  replaceTransientHighlightOwner: (
    viewerDocumentId: string,
    ownerKey: TransientHighlightOwnerKey,
    regions: DrawableHighlightRegion[],
  ) => TransientHighlightOwnerMutationOutcome;
  publishPendingSelection: (selection: PendingSelection) => void;
  selectionHighlightOwnerKey: TransientHighlightOwnerKey;
  viewerIdentity: SelectionResolutionViewerIdentity;
}>;

export type SelectionResolutionReport =
  | Readonly<{
      error: unknown;
      identity: SelectionDocumentIdentity;
      type: "resolution-failed";
    }>
  | Readonly<{
      identity: SelectionDocumentIdentity;
      type: "annotations-unavailable";
    }>;

export type SelectionResolutionBackendPort = (input: {
  apiUrl: string;
  backendDocumentId: string;
  rawSelection: PendingSelection;
  signal: AbortSignal;
}) => Promise<ResolvedSelection>;

export type SelectionResolutionController = Readonly<{
  dispose(): void;
  handleSelectionChange(change: PdfSelectionChange): Promise<void>;
  reconcileContext(context: SelectionResolutionContext): void;
  reconcileOpenDocuments(): void;
}>;

type ActiveSelectionAttempt = Readonly<{
  context: SelectionResolutionContext;
  controller: AbortController;
  identity: SelectionDocumentIdentity;
}>;

function sameContext(
  left: SelectionResolutionContext,
  right: SelectionResolutionContext,
): boolean {
  return (
    left.apiUrl === right.apiUrl &&
    left.clearTransientHighlightOwner === right.clearTransientHighlightOwner &&
    left.clearPendingSelectionForDocument ===
      right.clearPendingSelectionForDocument &&
    left.getViewerState === right.getViewerState &&
    left.replaceTransientHighlightOwner ===
      right.replaceTransientHighlightOwner &&
    left.publishPendingSelection === right.publishPendingSelection &&
    left.selectionHighlightOwnerKey === right.selectionHighlightOwnerKey &&
    left.viewerIdentity === right.viewerIdentity
  );
}

export function createSelectionResolutionController({
  context: initialContext,
  report,
  resolveSelection,
}: {
  context: SelectionResolutionContext;
  report: (event: SelectionResolutionReport) => void;
  resolveSelection: SelectionResolutionBackendPort;
}): SelectionResolutionController {
  let activeAttempt: ActiveSelectionAttempt | null = null;
  let context: SelectionResolutionContext | null = initialContext;
  let disposed = false;

  const retireActiveAttempt = (): void => {
    while (activeAttempt) {
      const retiredAttempt = activeAttempt;
      activeAttempt = null;
      retiredAttempt.controller.abort();
    }
  };

  const releaseIfCurrent = (attempt: ActiveSelectionAttempt): void => {
    if (activeAttempt === attempt) {
      activeAttempt = null;
    }
  };

  const isDocumentOpen = (attempt: ActiveSelectionAttempt): boolean => {
    const viewerState = attempt.context.getViewerState();
    const viewerDocumentOpen = viewerState.openDocumentIds.includes(
      attempt.identity.viewerDocumentId,
    );
    const backendDocumentOpen = attempt.identity.backendDocumentId
      ? attempt.context.viewerIdentity.openViewerDocumentIdForBackendId(
          attempt.identity.backendDocumentId,
        ) !== null
      : false;

    return viewerDocumentOpen || backendDocumentOpen;
  };

  const isCurrent = (attempt: ActiveSelectionAttempt): boolean =>
    !disposed &&
    activeAttempt === attempt &&
    context === attempt.context &&
    isDocumentOpen(attempt);

  const clearSelectionArtifacts = (
    attemptContext: SelectionResolutionContext,
    identity: SelectionDocumentIdentity,
  ): void => {
    try {
      const cleared = attemptContext.clearTransientHighlightOwner(
        identity.viewerDocumentId,
        attemptContext.selectionHighlightOwnerKey,
      );
      if (!cleared) {
        report({ identity, type: "annotations-unavailable" });
      }
    } catch {
      report({ identity, type: "annotations-unavailable" });
    }
    attemptContext.clearPendingSelectionForDocument(identity);
  };

  const clearSelectionHighlight = (
    attempt: ActiveSelectionAttempt,
  ): boolean => {
    try {
      return attempt.context.clearTransientHighlightOwner(
        attempt.identity.viewerDocumentId,
        attempt.context.selectionHighlightOwnerKey,
      );
    } catch {
      return false;
    }
  };

  const publishFallback = (
    attempt: ActiveSelectionAttempt,
    rawSelection: PendingSelection,
    backendDocumentId: string,
    error: unknown,
  ): void => {
    const highlightCleared = clearSelectionHighlight(attempt);
    if (!isCurrent(attempt)) {
      return;
    }

    attempt.context.publishPendingSelection(
      fallbackSelectionData(rawSelection, backendDocumentId),
    );
    if (!isCurrent(attempt)) {
      return;
    }

    if (!highlightCleared) {
      report({
        identity: attempt.identity,
        type: "annotations-unavailable",
      });
    }

    report({ error, identity: attempt.identity, type: "resolution-failed" });
  };

  const resolveAttempt = async (
    attempt: ActiveSelectionAttempt,
    reader: PdfSelectionReader | null,
  ): Promise<void> => {
    if (!reader) {
      clearSelectionArtifacts(attempt.context, attempt.identity);
      releaseIfCurrent(attempt);
      return;
    }

    let formattedSelections: PdfFormattedSelection[];
    let textSegments: string[];
    try {
      formattedSelections = reader.getFormattedSelection();
      textSegments = await reader.getSelectedText();
    } catch {
      if (isCurrent(attempt)) {
        clearSelectionArtifacts(attempt.context, attempt.identity);
        releaseIfCurrent(attempt);
      }
      return;
    }

    if (!isCurrent(attempt)) {
      return;
    }

    let rawSelection: PendingSelection | null;
    try {
      rawSelection = buildPendingSelectionFromEmbedPdf(
        attempt.identity.viewerDocumentId,
        formattedSelections,
        textSegments,
        attempt.context.getViewerState().documents[
          attempt.identity.viewerDocumentId
        ]?.name,
      );
    } catch (error) {
      releaseIfCurrent(attempt);
      throw error;
    }

    if (!rawSelection) {
      clearSelectionArtifacts(attempt.context, attempt.identity);
      releaseIfCurrent(attempt);
      return;
    }

    const backendDocumentId = attempt.identity.backendDocumentId;
    if (!backendDocumentId) {
      const highlightCleared = clearSelectionHighlight(attempt);
      if (isCurrent(attempt)) {
        attempt.context.publishPendingSelection(rawSelection);
        if (isCurrent(attempt) && !highlightCleared) {
          report({
            identity: attempt.identity,
            type: "annotations-unavailable",
          });
        }
        releaseIfCurrent(attempt);
      }
      return;
    }

    let resolved: ResolvedSelection;
    try {
      resolved = await resolveSelection({
        apiUrl: attempt.context.apiUrl,
        backendDocumentId,
        rawSelection,
        signal: attempt.controller.signal,
      });
    } catch (error) {
      if (isCurrent(attempt)) {
        publishFallback(attempt, rawSelection, backendDocumentId, error);
        releaseIfCurrent(attempt);
      }
      return;
    }

    if (!isCurrent(attempt)) {
      return;
    }

    let resolvedData: ReturnType<typeof resolvedSelectionData>;
    try {
      resolvedData = resolvedSelectionData(
        rawSelection,
        backendDocumentId,
        resolved,
      );
    } catch (error) {
      if (!isPendingSelectionValidationError(error)) {
        releaseIfCurrent(attempt);
        throw error;
      }
      publishFallback(attempt, rawSelection, backendDocumentId, error);
      releaseIfCurrent(attempt);
      return;
    }

    let highlightApplied = true;
    if (resolvedData.expansionHighlightRegions !== null) {
      try {
        const outcome = attempt.context.replaceTransientHighlightOwner(
          attempt.identity.viewerDocumentId,
          attempt.context.selectionHighlightOwnerKey,
          resolvedData.expansionHighlightRegions,
        );
        highlightApplied = outcome.status === "applied";
      } catch {
        highlightApplied = false;
      }

      if (!isCurrent(attempt)) {
        return;
      }
    } else {
      highlightApplied = clearSelectionHighlight(attempt);
      if (!isCurrent(attempt)) {
        return;
      }
    }

    attempt.context.publishPendingSelection(resolvedData.pendingSelection);
    if (isCurrent(attempt) && !highlightApplied) {
      report({
        identity: attempt.identity,
        type: "annotations-unavailable",
      });
    }
    releaseIfCurrent(attempt);
  };

  const controller: SelectionResolutionController = {
    dispose: () => {
      if (disposed) {
        return;
      }
      disposed = true;
      context = null;
      retireActiveAttempt();
    },
    handleSelectionChange: async (change) => {
      const currentContext = context;
      if (disposed || !currentContext) {
        return;
      }

      const identity = selectionDocumentIdentityForViewerId(
        change.documentId,
        currentContext.viewerIdentity,
      );

      if (!change.hasSelection) {
        if (
          activeAttempt &&
          selectionDocumentIdentitiesMatch(activeAttempt.identity, identity)
        ) {
          retireActiveAttempt();
        }
        if (disposed || context !== currentContext) {
          return;
        }
        clearSelectionArtifacts(currentContext, identity);
        return;
      }

      retireActiveAttempt();
      if (disposed || context !== currentContext) {
        return;
      }
      const attempt: ActiveSelectionAttempt = Object.freeze({
        context: currentContext,
        controller: new AbortController(),
        identity,
      });
      activeAttempt = attempt;
      await resolveAttempt(attempt, change.reader);
    },
    reconcileContext: (nextContext) => {
      if (disposed || (context && sameContext(context, nextContext))) {
        return;
      }
      context = nextContext;
      retireActiveAttempt();
    },
    reconcileOpenDocuments: () => {
      if (activeAttempt && !isCurrent(activeAttempt)) {
        retireActiveAttempt();
      }
    },
  };

  return controller;
}
