import type { ResolvedSelection } from "@/lib/api/backend";
import type { PendingSelection } from "@/lib/chat/scope";
import type { DrawableHighlightRegion } from "@/lib/pdf/highlights";
import {
  buildPendingSelectionFromEmbedPdf,
  pendingSelectionHighlightRegions,
} from "@/lib/pdf/selection";
import type { ViewerState } from "@/lib/pdf/viewer-state";
import type {
  PendingSelectionAdmissionFailure,
  PendingSelectionAdmissionResult,
  PendingSelectionEntry,
  PendingSelectionResolutionResult,
} from "@/providers/selection";
import type { PdfSelectionEvent } from "@/sections/pdf-viewer/adapter/types";
import type { ViewerDocumentIdentityResolver } from "@/sections/pdf-viewer/pdf-viewer-document-identity";
import type { TransientHighlightOwnerMutationOutcome } from "@/sections/pdf-viewer/highlights/transient-highlight-controller";
import type { TransientHighlightOwnerKey } from "@/sections/pdf-viewer/highlights/transient-highlights";
import { resolvedSelectionData } from "./selection-resolution-outcome";

type SelectionViewerIdentity = Pick<
  ViewerDocumentIdentityResolver,
  "backendDocumentIdForViewerId" | "openViewerDocumentIdForBackendId"
>;

export interface ViewerSelectionDraft {
  backendDocumentId: string | null;
  rawSelection: PendingSelection;
  revision: number;
  viewerDocumentId: string;
}

export type SelectionResolutionContext = Readonly<{
  apiUrl: string;
  projectId: string;
  clearNativeSelection: (viewerDocumentId: string) => boolean;
  clearTransientHighlightOwner: (
    viewerDocumentId: string,
    ownerKey: TransientHighlightOwnerKey,
  ) => boolean;
  completePendingSelectionWithRawFallback: (id: string) => boolean;
  getViewerState: () => ViewerState;
  publishViewerSelectionDraft: (draft: ViewerSelectionDraft | null) => void;
  removeCapturedPendingSelections: (
    ids: readonly string[],
  ) => PendingSelectionEntry[];
  replaceTransientHighlightOwner: (
    viewerDocumentId: string,
    ownerKey: TransientHighlightOwnerKey,
    regions: DrawableHighlightRegion[],
  ) => TransientHighlightOwnerMutationOutcome;
  reservePendingSelection: (input: {
    backendDocumentId: string;
    rawSelection: PendingSelection;
    highlightRegions: DrawableHighlightRegion[];
  }) => PendingSelectionAdmissionResult;
  resolvePendingSelection: (
    id: string,
    input: {
      highlightRegions: DrawableHighlightRegion[];
      selection: PendingSelection;
    },
  ) => PendingSelectionResolutionResult;
  viewerIdentity: SelectionViewerIdentity;
}>;

export type SelectionResolutionReport =
  | Readonly<{
      type: "admission-rejected";
      reason: PendingSelectionAdmissionFailure;
    }>
  | Readonly<{
      type: "native-clear-failed";
      viewerDocumentId: string;
    }>
  | Readonly<{
      type: "resolution-failed";
      error: unknown;
      entryId: string;
    }>
  | Readonly<{
      type: "resolution-limit-fallback";
      entryId: string;
    }>
  | Readonly<{
      type: "annotations-unavailable";
      entryId: string;
    }>
  | Readonly<{
      type: "pending-cleanup-failed";
      entryCount: number;
      error: unknown;
    }>
  | Readonly<{
      type: "owner-cleanup-failed";
      backendDocumentId: string;
      entryId: string;
      error: unknown;
    }>;

export type SelectionResolutionBackendPort = (input: {
  apiUrl: string;
  backendDocumentId: string;
  rawSelection: PendingSelection;
  signal: AbortSignal;
}) => Promise<ResolvedSelection>;

export type SelectionResolutionController = Readonly<{
  addDraftToContext(revision: number): PendingSelectionAdmissionResult | null;
  dispose(): void;
  getDraft(): ViewerSelectionDraft | null;
  handleSelectionEvent(event: PdfSelectionEvent): void;
  reconcileContext(context: SelectionResolutionContext): void;
  reconcileOpenDocuments(): void;
  removeEntries(entries: readonly Pick<PendingSelectionEntry, "id">[]): void;
}>;

type DraftCapture = Readonly<{
  contextKey: string;
  documentId: string;
  revision: number;
}>;

type EntryAttempt = Readonly<{
  apiUrl: string;
  contextKey: string;
  controller: AbortController;
  entry: PendingSelectionEntry;
}>;

function contextKey(context: SelectionResolutionContext): string {
  return JSON.stringify([context.apiUrl, context.projectId]);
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
  let context: SelectionResolutionContext | null = initialContext;
  let disposed = false;
  let draft: ViewerSelectionDraft | null = null;
  let capture: DraftCapture | null = null;
  let consumedRevision: number | null = null;
  const attempts = new Map<string, EntryAttempt>();

  const publishDraft = (nextDraft: ViewerSelectionDraft | null): void => {
    draft = nextDraft;
    context?.publishViewerSelectionDraft(nextDraft);
  };

  const reconcileDraftBackendDocumentId = (
    currentContext: SelectionResolutionContext,
  ): ViewerSelectionDraft | null => {
    if (!draft) return null;
    const backendDocumentId =
      currentContext.viewerIdentity.backendDocumentIdForViewerId(
        draft.viewerDocumentId,
      );
    if (backendDocumentId !== draft.backendDocumentId) {
      publishDraft({ ...draft, backendDocumentId });
    }
    return draft;
  };

  const documentOpen = (
    currentContext: SelectionResolutionContext,
    viewerDocumentId: string,
    backendDocumentId?: string | null,
  ): boolean => {
    const viewerState = currentContext.getViewerState();
    if (viewerState.openDocumentIds.includes(viewerDocumentId)) {
      return true;
    }
    return backendDocumentId
      ? currentContext.viewerIdentity.openViewerDocumentIdForBackendId(
          backendDocumentId,
        ) !== null
      : false;
  };

  const attemptCurrent = (attempt: EntryAttempt): boolean =>
    !disposed &&
    context !== null &&
    contextKey(context) === attempt.contextKey &&
    attempts.get(attempt.entry.id) === attempt &&
    documentOpen(
      context,
      attempt.entry.viewerDocumentId,
      attempt.entry.backendDocumentId,
    );

  const reportHighlightFailure = (entryId: string): void => {
    report({ type: "annotations-unavailable", entryId });
  };

  const installHighlight = (
    attempt: EntryAttempt,
    regions: DrawableHighlightRegion[],
  ): void => {
    if (!attemptCurrent(attempt) || !context) return;
    let applied = false;
    try {
      applied =
        context.replaceTransientHighlightOwner(
          attempt.entry.viewerDocumentId,
          attempt.entry.highlightOwner,
          regions,
        ).status === "applied";
    } catch {
      applied = false;
    }
    if (attemptCurrent(attempt) && !applied) {
      reportHighlightFailure(attempt.entry.id);
    }
  };

  const finishAttempt = (attempt: EntryAttempt): void => {
    if (attempts.get(attempt.entry.id) === attempt) {
      attempts.delete(attempt.entry.id);
    }
  };

  const retireEntries = (
    currentContext: SelectionResolutionContext,
    entries: readonly Pick<PendingSelectionEntry, "id">[],
  ): void => {
    if (entries.length === 0) return;
    const ids = [...new Set(entries.map((entry) => entry.id))];
    ids.forEach((id) => {
      const attempt = attempts.get(id);
      if (!attempt) return;
      attempts.delete(id);
      attempt.controller.abort();
    });

    let removed: PendingSelectionEntry[];
    try {
      removed = currentContext.removeCapturedPendingSelections(ids);
    } catch (error) {
      report({
        type: "pending-cleanup-failed",
        entryCount: ids.length,
        error,
      });
      return;
    }

    removed.forEach((entry) => {
      try {
        // False is an expected inert result for an already disposed/stale
        // viewer owner. The highlight controller logs actual purge failures
        // and retains its own cleanup debt.
        currentContext.clearTransientHighlightOwner(
          entry.viewerDocumentId,
          entry.highlightOwner,
        );
      } catch (error) {
        report({
          type: "owner-cleanup-failed",
          backendDocumentId: entry.backendDocumentId,
          entryId: entry.id,
          error,
        });
      }
    });
  };

  const publishRawFallback = (attempt: EntryAttempt, error?: unknown): void => {
    if (!attemptCurrent(attempt) || !context) return;
    if (!context.completePendingSelectionWithRawFallback(attempt.entry.id)) {
      finishAttempt(attempt);
      return;
    }
    installHighlight(attempt, attempt.entry.highlightRegions);
    if (attemptCurrent(attempt) && error !== undefined) {
      report({
        type: "resolution-failed",
        entryId: attempt.entry.id,
        error,
      });
    }
    finishAttempt(attempt);
  };

  const resolveEntry = async (attempt: EntryAttempt): Promise<void> => {
    let resolved: ResolvedSelection;
    try {
      resolved = await resolveSelection({
        apiUrl: attempt.apiUrl,
        backendDocumentId: attempt.entry.backendDocumentId,
        rawSelection: attempt.entry.rawSelection,
        signal: attempt.controller.signal,
      });
    } catch (error) {
      if (attemptCurrent(attempt)) {
        publishRawFallback(attempt, error);
      }
      return;
    }

    if (!attemptCurrent(attempt) || !context) return;

    let resolvedData: ReturnType<typeof resolvedSelectionData>;
    try {
      resolvedData = resolvedSelectionData(
        attempt.entry.rawSelection,
        attempt.entry.backendDocumentId,
        resolved,
      );
    } catch (error) {
      publishRawFallback(attempt, error);
      return;
    }

    const highlightRegions = resolvedData.expansionHighlightRegions?.length
      ? resolvedData.expansionHighlightRegions
      : attempt.entry.highlightRegions;
    const outcome = context.resolvePendingSelection(attempt.entry.id, {
      highlightRegions,
      selection: resolvedData.pendingSelection,
    });
    if (outcome === "missing") {
      finishAttempt(attempt);
      return;
    }
    if (outcome === "limit-fallback") {
      installHighlight(attempt, attempt.entry.highlightRegions);
      if (attemptCurrent(attempt)) {
        report({
          type: "resolution-limit-fallback",
          entryId: attempt.entry.id,
        });
      }
    } else {
      installHighlight(attempt, highlightRegions);
    }
    finishAttempt(attempt);
  };

  const materializeDraft = async (
    event: Extract<PdfSelectionEvent, { type: "end" }>,
    currentCapture: DraftCapture,
  ): Promise<void> => {
    let textSegments: string[];
    try {
      textSegments = await event.selectedText;
    } catch {
      if (capture === currentCapture) {
        capture = null;
        publishDraft(null);
      }
      return;
    }
    const currentContext = context;
    if (
      disposed ||
      !currentContext ||
      capture !== currentCapture ||
      contextKey(currentContext) !== currentCapture.contextKey ||
      !documentOpen(currentContext, event.documentId) ||
      currentContext.getViewerState().activeDocumentId !== event.documentId
    ) {
      return;
    }
    const rawSelection = buildPendingSelectionFromEmbedPdf(
      event.documentId,
      event.formattedSelection,
      textSegments,
      currentContext.getViewerState().documents[event.documentId]?.name,
    );
    if (!rawSelection || capture !== currentCapture) {
      capture = null;
      publishDraft(null);
      return;
    }
    capture = null;
    consumedRevision = null;
    publishDraft({
      backendDocumentId:
        currentContext.viewerIdentity.backendDocumentIdForViewerId(
          event.documentId,
        ),
      rawSelection,
      revision: event.revision,
      viewerDocumentId: event.documentId,
    });
  };

  const controller: SelectionResolutionController = {
    addDraftToContext: (revision) => {
      const currentContext = context;
      let currentDraft = draft;
      if (
        disposed ||
        !currentContext ||
        !currentDraft ||
        currentDraft.revision !== revision ||
        consumedRevision === revision ||
        currentContext.getViewerState().activeDocumentId !==
          currentDraft.viewerDocumentId
      ) {
        return null;
      }

      currentDraft = reconcileDraftBackendDocumentId(currentContext);
      if (!currentDraft?.backendDocumentId) return null;

      const result = currentContext.reservePendingSelection({
        backendDocumentId: currentDraft.backendDocumentId,
        rawSelection: currentDraft.rawSelection,
        highlightRegions: pendingSelectionHighlightRegions(
          currentDraft.rawSelection,
        ),
      });
      if (!result.ok) {
        report({ type: "admission-rejected", reason: result.reason });
        return result;
      }

      consumedRevision = revision;
      capture = null;
      if (!currentContext.clearNativeSelection(currentDraft.viewerDocumentId)) {
        report({
          type: "native-clear-failed",
          viewerDocumentId: currentDraft.viewerDocumentId,
        });
      }
      publishDraft(null);

      const attempt: EntryAttempt = {
        apiUrl: currentContext.apiUrl,
        contextKey: contextKey(currentContext),
        controller: new AbortController(),
        entry: result.entry,
      };
      attempts.set(result.entry.id, attempt);
      void resolveEntry(attempt);
      return result;
    },
    dispose: () => {
      if (disposed) return;
      const retiringContext = context;
      const retiringEntries = [...attempts.values()].map(
        (attempt) => attempt.entry,
      );
      disposed = true;
      capture = null;
      consumedRevision = null;
      publishDraft(null);
      if (retiringContext) {
        retireEntries(retiringContext, retiringEntries);
      } else {
        attempts.forEach((attempt) => attempt.controller.abort());
        attempts.clear();
      }
      context = null;
    },
    getDraft: () => draft,
    handleSelectionEvent: (event) => {
      if (disposed || !context) return;
      if (event.type === "change") {
        const eventDocumentActive =
          context.getViewerState().activeDocumentId === event.documentId;
        const affectsDraft =
          (event.hasSelection && eventDocumentActive) ||
          draft?.viewerDocumentId === event.documentId;
        const affectsCapture =
          (event.hasSelection && eventDocumentActive) ||
          capture?.documentId === event.documentId;
        if (affectsCapture) capture = null;
        if (affectsDraft) publishDraft(null);
        return;
      }

      if (context.getViewerState().activeDocumentId !== event.documentId) {
        return;
      }

      publishDraft(null);
      const nextCapture: DraftCapture = {
        contextKey: contextKey(context),
        documentId: event.documentId,
        revision: event.revision,
      };
      capture = nextCapture;
      void materializeDraft(event, nextCapture);
    },
    reconcileContext: (nextContext) => {
      if (disposed) return;
      if (context && contextKey(context) !== contextKey(nextContext)) {
        const previousContext = context;
        const retiringEntries = [...attempts.values()].map(
          (attempt) => attempt.entry,
        );
        capture = null;
        consumedRevision = null;
        publishDraft(null);
        retireEntries(previousContext, retiringEntries);
      }
      context = nextContext;
      reconcileDraftBackendDocumentId(nextContext);
    },
    reconcileOpenDocuments: () => {
      if (!context) return;
      reconcileDraftBackendDocumentId(context);
      const activeDocumentId = context.getViewerState().activeDocumentId;
      if (
        draft &&
        (draft.viewerDocumentId !== activeDocumentId ||
          !documentOpen(
            context,
            draft.viewerDocumentId,
            draft.backendDocumentId,
          ))
      ) {
        publishDraft(null);
      }
      if (
        capture &&
        (capture.documentId !== activeDocumentId ||
          !documentOpen(context, capture.documentId))
      ) {
        capture = null;
      }
      const retiredEntries = [...attempts.values()]
        .filter((attempt) => !attemptCurrent(attempt))
        .map((attempt) => attempt.entry);
      retireEntries(context, retiredEntries);
    },
    removeEntries: (entries) => {
      const currentContext = context;
      if (!currentContext || entries.length === 0) return;
      retireEntries(currentContext, entries);
    },
  };

  return controller;
}
