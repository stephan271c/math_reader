import type { ResolvedSelection } from "@/lib/api/backend";
import type { PendingSelection } from "@/lib/chat/scope";
import type { DrawableHighlightRegion } from "@/lib/pdf/highlights";
import {
  buildPendingSelectionFromEmbedPdf,
  pendingSelectionFromResolvedSelection,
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
  transportApiUrl: string;
  viewerIdentity: SelectionViewerIdentity;
}>;

export type SelectionResolutionReport =
  | Readonly<{
      type: "draft-settled";
      revision: number;
    }>
  | Readonly<{
      type: "attempt-settled";
      entryId: string;
    }>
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
    }>;

export type SelectionResolutionBackendPort = (input: {
  backendDocumentId: string;
  rawSelection: PendingSelection;
  signal: AbortSignal;
  transportApiUrl: string;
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
  contextKey: string;
  controller: AbortController;
  entry: PendingSelectionEntry;
  transportApiUrl: string;
}>;

function contextKey(context: SelectionResolutionContext): string {
  return context.projectId;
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

    const removed = currentContext.removeCapturedPendingSelections(ids);

    removed.forEach((entry) => {
      // The provider removal is authoritative. False is an expected inert
      // result when the viewer owner is unavailable, stale, or disposed.
      currentContext.clearTransientHighlightOwner(
        entry.viewerDocumentId,
        entry.highlightOwner,
      );
    });
  };

  const suspendAttempts = (
    currentContext: SelectionResolutionContext,
  ): void => {
    for (const attempt of attempts.values()) {
      attempt.controller.abort();
      currentContext.completePendingSelectionWithRawFallback(attempt.entry.id);
      currentContext.clearTransientHighlightOwner(
        attempt.entry.viewerDocumentId,
        attempt.entry.highlightOwner,
      );
    }
    attempts.clear();
  };

  const publishRawFallback = (attempt: EntryAttempt, error?: unknown): void => {
    if (!attemptCurrent(attempt) || !context) return;
    if (!context.completePendingSelectionWithRawFallback(attempt.entry.id)) {
      finishAttempt(attempt);
      return;
    }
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
    try {
      let resolved: ResolvedSelection;
      try {
        resolved = await resolveSelection({
          backendDocumentId: attempt.entry.backendDocumentId,
          rawSelection: attempt.entry.rawSelection,
          signal: attempt.controller.signal,
          transportApiUrl: attempt.transportApiUrl,
        });
      } catch (error) {
        if (attemptCurrent(attempt)) {
          publishRawFallback(attempt, error);
        }
        return;
      }

      if (!attemptCurrent(attempt) || !context) return;

      let pendingSelection: PendingSelection;
      try {
        pendingSelection = pendingSelectionFromResolvedSelection(
          attempt.entry.rawSelection,
          attempt.entry.backendDocumentId,
          resolved,
        );
      } catch (error) {
        publishRawFallback(attempt, error);
        return;
      }

      const highlightRegions =
        pendingSelectionHighlightRegions(pendingSelection);
      const outcome = context.resolvePendingSelection(attempt.entry.id, {
        highlightRegions,
        selection: pendingSelection,
      });
      if (outcome === "missing") {
        finishAttempt(attempt);
        return;
      }
      if (outcome === "limit-fallback") {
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
    } finally {
      report({ type: "attempt-settled", entryId: attempt.entry.id });
    }
  };

  const materializeDraft = async (
    event: Extract<PdfSelectionEvent, { type: "end" }>,
    currentCapture: DraftCapture,
  ): Promise<void> => {
    try {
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
    } finally {
      report({ type: "draft-settled", revision: event.revision });
    }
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
        contextKey: contextKey(currentContext),
        controller: new AbortController(),
        entry: result.entry,
        transportApiUrl: currentContext.transportApiUrl,
      };
      attempts.set(result.entry.id, attempt);
      installHighlight(attempt, result.entry.highlightRegions);
      void resolveEntry(attempt);
      return result;
    },
    dispose: () => {
      if (disposed) return;
      const retiringContext = context;
      disposed = true;
      capture = null;
      consumedRevision = null;
      publishDraft(null);
      if (retiringContext) {
        suspendAttempts(retiringContext);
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
        capture = null;
        consumedRevision = null;
        publishDraft(null);
        suspendAttempts(previousContext);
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
