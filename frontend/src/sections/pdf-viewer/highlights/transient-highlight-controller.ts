import type { DrawableHighlightRegion } from "@/lib/pdf/highlights";
import { highlightScrollTargetFromRegions } from "@/lib/pdf/highlights";
import { logApiError } from "@/lib/frontend-logger";
import type {
  CitationHighlightAdapterPort,
  TransientAnnotationAdapterPort,
} from "@/sections/pdf-viewer/adapter/types";
import type { ViewerDocumentIdentityResolver } from "@/sections/pdf-viewer/pdf-viewer-document-identity";
import type {
  ClearDocumentHighlightsTarget,
  ViewerHighlightAnnotationRef,
} from "@/sections/pdf-viewer/pdf-viewer-facade-types";
import {
  buildTransientHighlightsFromRegions,
  TRANSIENT_HIGHLIGHT_CONTENTS,
  transientHighlightRefFor,
  type DesiredTransientHighlight,
} from "./transient-highlights";

type DocumentTransientHighlightInventory = {
  desired: DesiredTransientHighlight[];
  appliedRefs: ViewerHighlightAnnotationRef[];
};

type DocumentTransientHighlightState = {
  activeLease: symbol | null;
  generation: number;
  inventory: DocumentTransientHighlightInventory;
  open: boolean;
  revision: number;
};

type ClosedDocumentCleanupDebt = {
  generation: number;
  inventory: DocumentTransientHighlightInventory;
};

type PurgeResult = {
  firstError: unknown;
  hadError: boolean;
  hadRejection: boolean;
  remainingRefs: ViewerHighlightAnnotationRef[];
};

export type WithTransientHighlightsSuspended = <T>({
  isCurrent,
  run,
  viewerDocumentId,
}: {
  isCurrent: () => boolean;
  run: () => Promise<T>;
  viewerDocumentId: string;
}) => Promise<T | undefined>;

export type ReplaceDocumentHighlights = (
  viewerDocumentId: string,
  regions: DrawableHighlightRegion[],
  options: { contents: string },
) => boolean;

export type DocumentHighlightFailure =
  | { kind: "annotation-unavailable"; cause?: unknown }
  | { kind: "document-open-failed"; cause: unknown }
  | { kind: "no-geometry"; scrollable: boolean }
  | { kind: "viewer-document-unavailable" };

export type DocumentHighlightOutcome =
  | { status: "applied" }
  | { status: "failed"; failure: DocumentHighlightFailure }
  | { status: "stale" };

export interface DocumentHighlightFocusReservation {
  isCurrent: () => boolean;
}

export interface DocumentHighlightFocusPorts {
  adapter: CitationHighlightAdapterPort;
  ensureBackendDocumentOpen: (backendDocumentId: string) => Promise<void>;
  reportFailure: (failure: DocumentHighlightFailure) => void;
}

interface TransientHighlightControllerOptions {
  annotationPort: TransientAnnotationAdapterPort;
  initialOpenDocumentIds?: readonly string[];
  viewerIdentity: ViewerDocumentIdentityResolver;
}

function pdfAnnotationsInitializingError(): Error {
  return new Error("PDF annotations are still initializing.");
}

function cloneHighlightRef(
  ref: ViewerHighlightAnnotationRef,
): ViewerHighlightAnnotationRef {
  return {
    ...ref,
    rect: {
      origin: { ...ref.rect.origin },
      size: { ...ref.rect.size },
    },
    segmentRects: ref.segmentRects.map((rect) => ({
      origin: { ...rect.origin },
      size: { ...rect.size },
    })),
  };
}

function cloneInventory(
  inventory: DocumentTransientHighlightInventory,
): DocumentTransientHighlightInventory {
  return {
    desired: [...inventory.desired],
    appliedRefs: inventory.appliedRefs.map(cloneHighlightRef),
  };
}

function emptyInventory(): DocumentTransientHighlightInventory {
  return { desired: [], appliedRefs: [] };
}

function desiredHighlightsForRefs(
  desired: DesiredTransientHighlight[],
  refs: ViewerHighlightAnnotationRef[],
): DesiredTransientHighlight[] {
  const refIds = new Set(refs.map((ref) => ref.id));
  return desired.filter((highlight) => refIds.has(highlight.annotation.id));
}

export class TransientHighlightController {
  private annotationPort: TransientAnnotationAdapterPort;
  private viewerIdentity: ViewerDocumentIdentityResolver;
  private readonly documentStates = new Map<
    string,
    DocumentTransientHighlightState
  >();
  private readonly closedCleanupDebts = new Map<
    string,
    ClosedDocumentCleanupDebt[]
  >();
  private readonly openDocumentIds = new Set<string>();
  private readonly suspensionTails = new Map<string, Promise<void>>();
  private disposed = false;
  private focusCommandRevision = 0;
  private nextDocumentGeneration = 1;

  constructor({
    annotationPort,
    initialOpenDocumentIds = [],
    viewerIdentity,
  }: TransientHighlightControllerOptions) {
    this.annotationPort = annotationPort;
    this.viewerIdentity = viewerIdentity;
    for (const documentId of initialOpenDocumentIds) {
      this.openDocumentIds.add(documentId);
    }
  }

  readonly getTransientHighlightRefs = (
    viewerDocumentId: string,
  ): ViewerHighlightAnnotationRef[] => [
    ...(this.documentStates
      .get(viewerDocumentId)
      ?.inventory.appliedRefs.map(cloneHighlightRef) ?? []),
    ...(this.closedCleanupDebts.get(viewerDocumentId) ?? []).flatMap((debt) =>
      debt.inventory.appliedRefs.map(cloneHighlightRef),
    ),
  ];

  readonly clearDocumentHighlights = (
    target: ClearDocumentHighlightsTarget,
  ): boolean => {
    if (this.disposed) return false;
    this.invalidateFocusCommands();

    const documentIds =
      target.type === "all"
        ? [
            ...new Set([
              ...this.documentStates.keys(),
              ...this.closedCleanupDebts.keys(),
            ]),
          ]
        : target.type === "viewer"
          ? [target.viewerDocumentId]
          : this.viewerIdentity.viewerDocumentIdsForBackendId(
              target.backendDocumentId,
            );
    let firstError: unknown = null;
    let hadError = false;
    let hadRejection = false;

    for (const documentId of documentIds) {
      const state = this.documentStates.get(documentId);
      if (state) {
        state.revision += 1;
        const purge = this.purgeInventory(documentId, state);
        if (!hadError && purge.hadError) {
          firstError = purge.firstError;
          hadError = true;
        }
        hadRejection ||= purge.hadRejection;
      }
      const cleanup = this.purgeClosedCleanupDebts(documentId);
      if (!hadError && cleanup.hadError) {
        firstError = cleanup.firstError;
        hadError = true;
      }
      hadRejection ||= cleanup.hadRejection;
    }

    if (hadError) throw firstError;
    return !hadRejection;
  };

  readonly replaceDocumentHighlights: ReplaceDocumentHighlights = (
    viewerDocumentId,
    regions,
    options,
  ) => {
    if (this.disposed) return false;
    this.invalidateFocusCommands();
    return this.replaceDocumentHighlightsOwned(
      viewerDocumentId,
      regions,
      options,
    );
  };

  readonly highlightOpenDocumentRegions = (
    viewerDocumentId: string,
    regions: DrawableHighlightRegion[],
  ): boolean =>
    this.replaceDocumentHighlights(viewerDocumentId, regions, {
      contents: TRANSIENT_HIGHLIGHT_CONTENTS.expandedSelection,
    });

  readonly withTransientHighlightsSuspended: WithTransientHighlightsSuspended =
    async ({ isCurrent, run, viewerDocumentId }) => {
      if (this.disposed) return undefined;
      const requestedState = this.documentStateFor(viewerDocumentId);
      const requestedGeneration = requestedState.generation;
      const predecessor = this.suspensionTails.get(viewerDocumentId);
      let releaseQueue!: () => void;
      const queueGate = new Promise<void>((resolve) => {
        releaseQueue = resolve;
      });
      const normalizedPredecessor = predecessor?.catch(() => undefined);
      const queueTail = (normalizedPredecessor ?? Promise.resolve()).then(
        async () => await queueGate,
      );
      this.suspensionTails.set(viewerDocumentId, queueTail);

      await normalizedPredecessor;
      let lease: symbol | null = null;
      try {
        const state = this.documentStates.get(viewerDocumentId);
        if (
          this.disposed ||
          !isCurrent() ||
          !state ||
          !state.open ||
          state.generation !== requestedGeneration
        ) {
          return undefined;
        }

        const cleanup = this.purgeClosedCleanupDebts(viewerDocumentId);
        if (cleanup.hadError) throw cleanup.firstError;
        if (cleanup.hadRejection) throw pdfAnnotationsInitializingError();

        const suspendedInventory = cloneInventory(state.inventory);
        const suspendedRevision = state.revision;
        lease = Symbol(`transient-highlight-suspension:${viewerDocumentId}`);
        state.activeLease = lease;

        const purge = this.purgeInventory(viewerDocumentId, state);
        if (purge.hadError || purge.hadRejection) {
          const primaryError = purge.hadError
            ? purge.firstError
            : pdfAnnotationsInitializingError();
          try {
            this.restoreInventory(viewerDocumentId, state, suspendedInventory);
          } catch (rollbackError) {
            logApiError(
              "Failed to restore transient highlights",
              rollbackError,
            );
          }
          throw primaryError;
        }

        let result: Awaited<ReturnType<typeof run>> | undefined;
        let primaryError: unknown;
        let hadPrimaryError = false;
        try {
          result = await run();
        } catch (error) {
          primaryError = error;
          hadPrimaryError = true;
        }

        if (
          !this.disposed &&
          isCurrent() &&
          state.open &&
          state.generation === requestedGeneration &&
          state.revision === suspendedRevision &&
          state.activeLease === lease
        ) {
          try {
            this.restoreInventory(viewerDocumentId, state, suspendedInventory);
          } catch (restoreError) {
            if (hadPrimaryError) {
              logApiError(
                "Failed to restore transient highlights",
                restoreError,
              );
            } else {
              throw restoreError;
            }
          }
        }

        if (hadPrimaryError) throw primaryError;
        return result;
      } finally {
        const currentState = this.documentStates.get(viewerDocumentId);
        if (lease && currentState?.activeLease === lease) {
          currentState.activeLease = null;
        }
        releaseQueue();
        void queueTail.then(() => {
          if (this.suspensionTails.get(viewerDocumentId) === queueTail) {
            this.suspensionTails.delete(viewerDocumentId);
          }
        });
      }
    };

  readonly highlightBackendDocumentRegions = async ({
    backendDocumentId,
    focusPorts,
    focusReservation,
    options,
    regions,
  }: {
    backendDocumentId: string;
    focusPorts: DocumentHighlightFocusPorts;
    focusReservation?: DocumentHighlightFocusReservation;
    options?: { pageIndices?: number[] };
    regions: DrawableHighlightRegion[];
  }): Promise<DocumentHighlightOutcome> => {
    const reservation =
      focusReservation ?? this.reserveDocumentHighlightFocus();
    const isCurrent = reservation.isCurrent;
    if (!isCurrent()) return { status: "stale" };
    const fail = (
      failure: DocumentHighlightFailure,
    ): DocumentHighlightOutcome => {
      if (!isCurrent()) return { status: "stale" };
      focusPorts.reportFailure(failure);
      return { status: "failed", failure };
    };

    const scrollTarget = highlightScrollTargetFromRegions(regions);
    const firstPageIndex =
      scrollTarget?.pageIndex ??
      options?.pageIndices?.find((pageIndex) => Number.isInteger(pageIndex));
    const scrollTargetOptions = scrollTarget
      ? {
          pageCoordinates: scrollTarget.pageCoordinates,
          alignX: 50,
          alignY: 20,
        }
      : undefined;

    try {
      await focusPorts.ensureBackendDocumentOpen(backendDocumentId);
    } catch (cause) {
      return fail({ kind: "document-open-failed", cause });
    }
    if (!isCurrent()) return { status: "stale" };

    const viewerDocumentId =
      this.viewerIdentity.openViewerDocumentIdForBackendId(backendDocumentId);
    if (!viewerDocumentId) return fail({ kind: "viewer-document-unavailable" });
    if (!isCurrent()) return { status: "stale" };
    if (!focusPorts.adapter.isViewerDocumentAvailable(viewerDocumentId)) {
      return fail({ kind: "viewer-document-unavailable" });
    }
    if (!isCurrent()) return { status: "stale" };
    if (!focusPorts.adapter.activateViewerDocument(viewerDocumentId)) {
      return fail({ kind: "viewer-document-unavailable" });
    }
    if (!isCurrent()) return { status: "stale" };

    let replaced: boolean;
    try {
      replaced = this.replaceDocumentHighlightsOwned(
        viewerDocumentId,
        regions,
        { contents: TRANSIENT_HIGHLIGHT_CONTENTS.citation },
      );
    } catch (cause) {
      if (!isCurrent()) return { status: "stale" };
      if (firstPageIndex !== undefined && isCurrent()) {
        focusPorts.adapter.scrollToPage(
          viewerDocumentId,
          firstPageIndex,
          scrollTargetOptions,
        );
      }
      return fail({ kind: "annotation-unavailable", cause });
    }
    if (!isCurrent()) return { status: "stale" };
    if (!replaced) {
      if (firstPageIndex !== undefined && isCurrent()) {
        focusPorts.adapter.scrollToPage(
          viewerDocumentId,
          firstPageIndex,
          scrollTargetOptions,
        );
      }
      return fail({ kind: "annotation-unavailable" });
    }

    if (!regions.length) {
      if (firstPageIndex !== undefined && isCurrent()) {
        focusPorts.adapter.scrollToPage(
          viewerDocumentId,
          firstPageIndex,
          scrollTargetOptions,
        );
      }
      if (!isCurrent()) return { status: "stale" };
      focusPorts.reportFailure({
        kind: "no-geometry",
        scrollable: firstPageIndex !== undefined,
      });
      return { status: "applied" };
    }

    if (process.env.NODE_ENV !== "production" && isCurrent()) {
      (
        window as typeof window & {
          __mathReaderLastHighlight?: {
            documentId: string;
            refCount: number;
          };
        }
      ).__mathReaderLastHighlight = {
        documentId: viewerDocumentId,
        refCount: new Set(regions.map((region) => region.page_index)).size,
      };
    }
    if (firstPageIndex !== undefined && isCurrent()) {
      focusPorts.adapter.scrollToPage(
        viewerDocumentId,
        firstPageIndex,
        scrollTargetOptions,
      );
    }
    return isCurrent() ? { status: "applied" } : { status: "stale" };
  };

  readonly reserveDocumentHighlightFocus =
    (): DocumentHighlightFocusReservation => {
      const commandRevision = ++this.focusCommandRevision;
      return {
        isCurrent: () =>
          !this.disposed && commandRevision === this.focusCommandRevision,
      };
    };

  updatePorts({
    annotationPort,
    viewerIdentity,
  }: Pick<
    TransientHighlightControllerOptions,
    "annotationPort" | "viewerIdentity"
  >): void {
    if (
      this.annotationPort !== annotationPort ||
      this.viewerIdentity !== viewerIdentity
    ) {
      this.invalidateFocusCommands();
    }
    this.annotationPort = annotationPort;
    this.viewerIdentity = viewerIdentity;
  }

  startLifetime(openIds: readonly string[]): void {
    if (this.disposed) this.disposed = false;
    this.reconcileOpenDocuments(openIds);
  }

  reconcileOpenDocuments(openIds: readonly string[]): void {
    if (this.disposed) return;
    const nextOpenIds = new Set(openIds);
    const closedAnyDocument = [...this.openDocumentIds].some(
      (documentId) => !nextOpenIds.has(documentId),
    );
    if (closedAnyDocument) this.invalidateFocusCommands();

    for (const [documentId, state] of this.documentStates) {
      if (!state.open && nextOpenIds.has(documentId)) {
        state.open = true;
        state.generation = this.nextDocumentGeneration++;
        state.revision += 1;
        state.activeLease = null;
        continue;
      }
      if (state.open && !nextOpenIds.has(documentId)) {
        state.open = false;
        state.generation = this.nextDocumentGeneration++;
        state.revision += 1;
        state.activeLease = null;
        const purge = this.purgeInventory(documentId, state);
        if (purge.hadError) {
          logApiError(
            "Failed to clear closed document highlights",
            purge.firstError,
          );
        }
        if (state.inventory.appliedRefs.length) {
          const debts = this.closedCleanupDebts.get(documentId) ?? [];
          debts.push({
            generation: state.generation,
            inventory: cloneInventory(state.inventory),
          });
          this.closedCleanupDebts.set(documentId, debts);
        }
        this.documentStates.delete(documentId);
      }
    }

    this.openDocumentIds.clear();
    for (const documentId of nextOpenIds) this.openDocumentIds.add(documentId);
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.invalidateFocusCommands();
    for (const state of this.documentStates.values()) {
      state.open = false;
      state.generation = this.nextDocumentGeneration++;
      state.revision += 1;
      state.activeLease = null;
    }
    for (const [documentId, state] of this.documentStates) {
      const purge = this.purgeInventory(documentId, state);
      if (purge.hadError) {
        logApiError("Failed to dispose transient highlights", purge.firstError);
      }
    }
    for (const documentId of this.closedCleanupDebts.keys()) {
      const purge = this.purgeClosedCleanupDebts(documentId);
      if (purge.hadError) {
        logApiError(
          "Failed to dispose closed transient highlights",
          purge.firstError,
        );
      }
    }
    this.documentStates.clear();
    this.closedCleanupDebts.clear();
    this.openDocumentIds.clear();
    this.suspensionTails.clear();
  }

  private invalidateFocusCommands(): void {
    this.focusCommandRevision += 1;
  }

  private documentStateFor(
    viewerDocumentId: string,
  ): DocumentTransientHighlightState {
    const existing = this.documentStates.get(viewerDocumentId);
    if (existing) return existing;
    const state: DocumentTransientHighlightState = {
      activeLease: null,
      generation: this.nextDocumentGeneration++,
      inventory: emptyInventory(),
      open: this.openDocumentIds.has(viewerDocumentId),
      revision: 0,
    };
    this.documentStates.set(viewerDocumentId, state);
    return state;
  }

  private commitInventory(
    state: DocumentTransientHighlightState,
    inventory: DocumentTransientHighlightInventory,
  ): void {
    state.inventory = cloneInventory(inventory);
  }

  private purgeInventory(
    viewerDocumentId: string,
    state: DocumentTransientHighlightState,
  ): PurgeResult {
    const currentInventory = cloneInventory(state.inventory);
    const purgedRefIds = new Set<string>();
    let firstError: unknown = null;
    let hadError = false;
    let hadRejection = false;

    for (const ref of currentInventory.appliedRefs) {
      try {
        const purged = this.annotationPort.purgeAnnotation(
          viewerDocumentId,
          ref.pageIndex,
          ref.id,
        );
        if (!purged) {
          hadRejection = true;
          continue;
        }
        purgedRefIds.add(ref.id);
      } catch (error) {
        if (!hadError) {
          firstError = error;
          hadError = true;
        }
      }
    }
    const remainingRefs = currentInventory.appliedRefs.filter(
      (ref) => !purgedRefIds.has(ref.id),
    );

    this.commitInventory(state, {
      desired: desiredHighlightsForRefs(
        currentInventory.desired,
        remainingRefs,
      ),
      appliedRefs: remainingRefs,
    });
    return { firstError, hadError, hadRejection, remainingRefs };
  }

  private purgeClosedCleanupDebts(viewerDocumentId: string): PurgeResult {
    const debts = this.closedCleanupDebts.get(viewerDocumentId) ?? [];
    let firstError: unknown = null;
    let hadError = false;
    let hadRejection = false;
    const remainingDebts: ClosedDocumentCleanupDebt[] = [];

    for (const debt of debts) {
      const debtState: DocumentTransientHighlightState = {
        activeLease: null,
        generation: debt.generation,
        inventory: cloneInventory(debt.inventory),
        open: false,
        revision: 0,
      };
      const purge = this.purgeInventory(viewerDocumentId, debtState);
      if (!hadError && purge.hadError) {
        firstError = purge.firstError;
        hadError = true;
      }
      hadRejection ||= purge.hadRejection;
      if (debtState.inventory.appliedRefs.length) {
        remainingDebts.push({
          generation: debt.generation,
          inventory: cloneInventory(debtState.inventory),
        });
      }
    }

    if (remainingDebts.length) {
      this.closedCleanupDebts.set(viewerDocumentId, remainingDebts);
    } else {
      this.closedCleanupDebts.delete(viewerDocumentId);
    }
    return {
      firstError,
      hadError,
      hadRejection,
      remainingRefs: remainingDebts.flatMap((debt) =>
        debt.inventory.appliedRefs.map(cloneHighlightRef),
      ),
    };
  }

  private createTransientHighlight(
    viewerDocumentId: string,
    highlight: DesiredTransientHighlight,
  ): ViewerHighlightAnnotationRef | null {
    const created = this.annotationPort.createAnnotation(
      viewerDocumentId,
      highlight.pageIndex,
      highlight.annotation,
    );
    return created ? transientHighlightRefFor(highlight) : null;
  }

  private rollbackCreatedHighlights(
    viewerDocumentId: string,
    refs: ViewerHighlightAnnotationRef[],
  ): PurgeResult {
    const temporaryState: DocumentTransientHighlightState = {
      activeLease: null,
      generation: 0,
      inventory: { desired: [], appliedRefs: refs },
      open: false,
      revision: 0,
    };
    return this.purgeInventory(viewerDocumentId, temporaryState);
  }

  private applyDesiredHighlights(
    viewerDocumentId: string,
    state: DocumentTransientHighlightState,
    desired: DesiredTransientHighlight[],
  ): boolean {
    const createdRefs: ViewerHighlightAnnotationRef[] = [];
    for (const highlight of desired) {
      let created: ViewerHighlightAnnotationRef | null;
      try {
        created = this.createTransientHighlight(viewerDocumentId, highlight);
      } catch (error) {
        const rollback = this.rollbackCreatedHighlights(
          viewerDocumentId,
          createdRefs,
        );
        this.commitInventory(state, {
          desired: desiredHighlightsForRefs(desired, rollback.remainingRefs),
          appliedRefs: rollback.remainingRefs,
        });
        if (rollback.hadError || rollback.hadRejection) {
          logApiError(
            "Failed to roll back transient highlights",
            rollback.hadError
              ? rollback.firstError
              : pdfAnnotationsInitializingError(),
          );
        }
        throw error;
      }

      if (!created) {
        const rollback = this.rollbackCreatedHighlights(
          viewerDocumentId,
          createdRefs,
        );
        this.commitInventory(state, {
          desired: desiredHighlightsForRefs(desired, rollback.remainingRefs),
          appliedRefs: rollback.remainingRefs,
        });
        if (rollback.hadError) {
          logApiError(
            "Failed to roll back transient highlights",
            rollback.firstError,
          );
        }
        if (rollback.hadError || rollback.hadRejection) {
          throw pdfAnnotationsInitializingError();
        }
        return false;
      }
      createdRefs.push(created);
    }

    this.commitInventory(state, { desired, appliedRefs: createdRefs });
    return true;
  }

  private replaceDocumentHighlightsOwned(
    viewerDocumentId: string,
    regions: DrawableHighlightRegion[],
    options: { contents: string },
  ): boolean {
    const state = this.documentStateFor(viewerDocumentId);
    state.revision += 1;
    const purge = this.purgeInventory(viewerDocumentId, state);
    if (purge.hadError) throw purge.firstError;
    if (purge.hadRejection) return false;

    const desired = buildTransientHighlightsFromRegions(regions, options);
    if (!desired.length) {
      this.commitInventory(state, emptyInventory());
      return true;
    }
    return this.applyDesiredHighlights(viewerDocumentId, state, desired);
  }

  private restoreInventory(
    viewerDocumentId: string,
    state: DocumentTransientHighlightState,
    suspendedInventory: DocumentTransientHighlightInventory,
  ): void {
    if (!suspendedInventory.desired.length) return;
    const desiredIds = new Set(
      suspendedInventory.desired.map((highlight) => highlight.annotation.id),
    );
    const restoredRefsById = new Map(
      state.inventory.appliedRefs
        .filter((ref) => desiredIds.has(ref.id))
        .map((ref): [string, ViewerHighlightAnnotationRef] => [ref.id, ref]),
    );
    const restoredRefs = () =>
      suspendedInventory.desired.flatMap((highlight) => {
        const ref = restoredRefsById.get(highlight.annotation.id);
        return ref ? [ref] : [];
      });
    const commitProgress = () => {
      const refs = restoredRefs();
      this.commitInventory(state, {
        desired: desiredHighlightsForRefs(suspendedInventory.desired, refs),
        appliedRefs: refs,
      });
    };

    for (const highlight of suspendedInventory.desired) {
      if (restoredRefsById.has(highlight.annotation.id)) continue;
      let created: ViewerHighlightAnnotationRef | null;
      try {
        created = this.createTransientHighlight(viewerDocumentId, highlight);
      } catch (error) {
        commitProgress();
        throw error;
      }
      if (!created) {
        commitProgress();
        throw pdfAnnotationsInitializingError();
      }
      restoredRefsById.set(created.id, created);
    }
    commitProgress();
  }
}
