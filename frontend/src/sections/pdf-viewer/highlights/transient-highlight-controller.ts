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
  CITATION_FOCUS_HIGHLIGHT_OWNER,
  TRANSIENT_HIGHLIGHT_CONTENTS,
  transientHighlightRefFor,
  type DesiredTransientHighlight,
  type TransientHighlightOwnerKey,
} from "./transient-highlights";

type DocumentTransientHighlightInventory = {
  desired: DesiredTransientHighlight[];
  appliedRefs: ViewerHighlightAnnotationRef[];
};

type DocumentTransientHighlightState = {
  activeLease: symbol | null;
  generation: number;
  lifecycleRevision: number;
  open: boolean;
  ownerInventories: Map<
    TransientHighlightOwnerKey,
    DocumentTransientHighlightInventory
  >;
  ownerRevisions: Map<TransientHighlightOwnerKey, number>;
};

type ClosedDocumentCleanupDebt = {
  annotationPort: TransientAnnotationAdapterPort;
  generation: number;
  inventory: DocumentTransientHighlightInventory;
  ownerKey: TransientHighlightOwnerKey;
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

export type TransientHighlightOwnerMutationOutcome =
  | { status: "applied" }
  | { status: "failed"; cause?: unknown };

export type ReplaceTransientHighlightOwner = (
  viewerDocumentId: string,
  ownerKey: TransientHighlightOwnerKey,
  regions: DrawableHighlightRegion[],
  options: { contents: string },
) => TransientHighlightOwnerMutationOutcome;

export type ClearTransientHighlightOwner = (
  target: ClearDocumentHighlightsTarget,
  ownerKey: TransientHighlightOwnerKey,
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

function appliedOutcome(): TransientHighlightOwnerMutationOutcome {
  return { status: "applied" };
}

function failedOutcome(
  cause?: unknown,
): TransientHighlightOwnerMutationOutcome {
  return cause === undefined
    ? { status: "failed" }
    : { status: "failed", cause };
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

function cloneOwnerInventories(
  inventories: ReadonlyMap<
    TransientHighlightOwnerKey,
    DocumentTransientHighlightInventory
  >,
): Map<TransientHighlightOwnerKey, DocumentTransientHighlightInventory> {
  return new Map(
    [...inventories].map(([ownerKey, inventory]) => [
      ownerKey,
      cloneInventory(inventory),
    ]),
  );
}

function emptyInventory(): DocumentTransientHighlightInventory {
  return { desired: [], appliedRefs: [] };
}

function emptyPurgeResult(): PurgeResult {
  return {
    firstError: null,
    hadError: false,
    hadRejection: false,
    remainingRefs: [],
  };
}

function combinePurgeResults(
  aggregate: PurgeResult,
  next: PurgeResult,
): PurgeResult {
  return {
    firstError:
      aggregate.hadError || !next.hadError
        ? aggregate.firstError
        : next.firstError,
    hadError: aggregate.hadError || next.hadError,
    hadRejection: aggregate.hadRejection || next.hadRejection,
    remainingRefs: [
      ...aggregate.remainingRefs.map(cloneHighlightRef),
      ...next.remainingRefs.map(cloneHighlightRef),
    ],
  };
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
    ownerKey?: TransientHighlightOwnerKey,
  ): ViewerHighlightAnnotationRef[] => [
    ...[...(this.documentStates.get(viewerDocumentId)?.ownerInventories ?? [])]
      .filter(([inventoryOwner]) =>
        ownerKey === undefined ? true : inventoryOwner === ownerKey,
      )
      .flatMap(([, inventory]) => inventory.appliedRefs.map(cloneHighlightRef)),
    ...(this.closedCleanupDebts.get(viewerDocumentId) ?? [])
      .filter((debt) => ownerKey === undefined || debt.ownerKey === ownerKey)
      .flatMap((debt) => debt.inventory.appliedRefs.map(cloneHighlightRef)),
  ];

  readonly clearDocumentHighlights = (
    target: ClearDocumentHighlightsTarget,
  ): boolean => {
    if (this.disposed) return false;
    this.invalidateFocusCommands();
    const result = this.clearDocumentHighlightsInternal(target);
    if (result.hadError) throw result.firstError;
    return !result.hadRejection;
  };

  readonly clearTransientHighlightOwner: ClearTransientHighlightOwner = (
    target,
    ownerKey,
  ) => {
    if (this.disposed) return false;
    this.invalidateFocusCommands();
    const result = this.clearTransientHighlightOwnerInternal(target, ownerKey);
    if (result.hadError) {
      logApiError(
        "Failed to clear transient highlight owner",
        result.firstError,
      );
    }
    return !result.hadError && !result.hadRejection;
  };

  readonly replaceTransientHighlightOwner: ReplaceTransientHighlightOwner = (
    viewerDocumentId,
    ownerKey,
    regions,
    options,
  ) => {
    if (this.disposed) return failedOutcome();
    this.invalidateFocusCommands();
    return this.replaceTransientHighlightOwnerInternal(
      viewerDocumentId,
      ownerKey,
      regions,
      options,
    );
  };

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

        const suspendedInventories = cloneOwnerInventories(
          state.ownerInventories,
        );
        const suspendedOwnerRevisions = new Map(
          [...suspendedInventories.keys()].map((ownerKey) => [
            ownerKey,
            this.ownerRevision(state, ownerKey),
          ]),
        );
        const suspendedLifecycleRevision = state.lifecycleRevision;
        lease = Symbol(`transient-highlight-suspension:${viewerDocumentId}`);
        state.activeLease = lease;

        const purge = this.purgeDocumentInventories(
          viewerDocumentId,
          state,
          this.annotationPort,
        );
        if (purge.hadError || purge.hadRejection) {
          const primaryError = purge.hadError
            ? purge.firstError
            : pdfAnnotationsInitializingError();
          try {
            this.restoreOwnerInventories({
              expectedLease: lease,
              expectedLifecycleRevision: suspendedLifecycleRevision,
              expectedOwnerRevisions: suspendedOwnerRevisions,
              state,
              suspendedInventories,
              viewerDocumentId,
            });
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
          state.lifecycleRevision === suspendedLifecycleRevision &&
          state.activeLease === lease
        ) {
          try {
            this.restoreOwnerInventories({
              expectedLease: lease,
              expectedLifecycleRevision: suspendedLifecycleRevision,
              expectedOwnerRevisions: suspendedOwnerRevisions,
              state,
              suspendedInventories,
              viewerDocumentId,
            });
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

    const clearedCitation = this.clearTransientHighlightOwnerInternal(
      { type: "all" },
      CITATION_FOCUS_HIGHLIGHT_OWNER,
    );
    const replacement =
      clearedCitation.hadError || clearedCitation.hadRejection
        ? failedOutcome(
            clearedCitation.hadError ? clearedCitation.firstError : undefined,
          )
        : this.replaceTransientHighlightOwnerInternal(
            viewerDocumentId,
            CITATION_FOCUS_HIGHLIGHT_OWNER,
            regions,
            { contents: TRANSIENT_HIGHLIGHT_CONTENTS.citation },
          );
    if (!isCurrent()) return { status: "stale" };
    if (replacement.status === "failed") {
      if (firstPageIndex !== undefined && isCurrent()) {
        focusPorts.adapter.scrollToPage(
          viewerDocumentId,
          firstPageIndex,
          scrollTargetOptions,
        );
      }
      return fail({
        kind: "annotation-unavailable",
        ...(replacement.cause === undefined
          ? {}
          : { cause: replacement.cause }),
      });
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
      this.annotationPort === annotationPort &&
      this.viewerIdentity === viewerIdentity
    ) {
      return;
    }

    this.invalidateFocusCommands();
    for (const documentId of [...this.closedCleanupDebts.keys()]) {
      const cleanup = this.purgeClosedCleanupDebts(documentId);
      if (cleanup.hadError) {
        logApiError(
          "Failed to settle remounted transient highlights",
          cleanup.firstError,
        );
      }
    }
    for (const [documentId, state] of this.documentStates) {
      state.activeLease = null;
      state.generation = this.nextDocumentGeneration++;
      state.lifecycleRevision += 1;
      const purge = this.purgeDocumentInventories(
        documentId,
        state,
        this.annotationPort,
      );
      if (purge.hadError) {
        logApiError(
          "Failed to settle remounted transient highlights",
          purge.firstError,
        );
      }
      this.retainStateCleanupDebt(documentId, state, this.annotationPort);
      state.ownerInventories.clear();
      state.ownerRevisions.clear();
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
        state.lifecycleRevision += 1;
        state.activeLease = null;
        continue;
      }
      if (state.open && !nextOpenIds.has(documentId)) {
        state.open = false;
        state.generation = this.nextDocumentGeneration++;
        state.lifecycleRevision += 1;
        state.activeLease = null;
        const purge = this.purgeDocumentInventories(
          documentId,
          state,
          this.annotationPort,
        );
        if (purge.hadError) {
          logApiError(
            "Failed to clear closed document highlights",
            purge.firstError,
          );
        }
        this.retainStateCleanupDebt(documentId, state, this.annotationPort);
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
      state.lifecycleRevision += 1;
      state.activeLease = null;
    }
    for (const [documentId, state] of this.documentStates) {
      const purge = this.purgeDocumentInventories(
        documentId,
        state,
        this.annotationPort,
      );
      if (purge.hadError) {
        logApiError("Failed to dispose transient highlights", purge.firstError);
      }
    }
    for (const documentId of [...this.closedCleanupDebts.keys()]) {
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

  private documentIdsForTarget(
    target: ClearDocumentHighlightsTarget,
  ): string[] {
    if (target.type === "all") {
      return [
        ...new Set([
          ...this.documentStates.keys(),
          ...this.closedCleanupDebts.keys(),
        ]),
      ];
    }
    if (target.type === "viewer") return [target.viewerDocumentId];
    return this.viewerIdentity.viewerDocumentIdsForBackendId(
      target.backendDocumentId,
    );
  }

  private documentStateFor(
    viewerDocumentId: string,
  ): DocumentTransientHighlightState {
    const existing = this.documentStates.get(viewerDocumentId);
    if (existing) return existing;
    const state: DocumentTransientHighlightState = {
      activeLease: null,
      generation: this.nextDocumentGeneration++,
      lifecycleRevision: 0,
      open: this.openDocumentIds.has(viewerDocumentId),
      ownerInventories: new Map(),
      ownerRevisions: new Map(),
    };
    this.documentStates.set(viewerDocumentId, state);
    return state;
  }

  private ownerRevision(
    state: DocumentTransientHighlightState,
    ownerKey: TransientHighlightOwnerKey,
  ): number {
    return state.ownerRevisions.get(ownerKey) ?? 0;
  }

  private bumpOwnerRevision(
    state: DocumentTransientHighlightState,
    ownerKey: TransientHighlightOwnerKey,
  ): void {
    state.ownerRevisions.set(ownerKey, this.ownerRevision(state, ownerKey) + 1);
  }

  private commitOwnerInventory(
    state: DocumentTransientHighlightState,
    ownerKey: TransientHighlightOwnerKey,
    inventory: DocumentTransientHighlightInventory,
  ): void {
    if (!inventory.desired.length && !inventory.appliedRefs.length) {
      state.ownerInventories.delete(ownerKey);
      return;
    }
    state.ownerInventories.set(ownerKey, cloneInventory(inventory));
  }

  private purgeInventory(
    viewerDocumentId: string,
    inventory: DocumentTransientHighlightInventory,
    annotationPort: TransientAnnotationAdapterPort,
  ): PurgeResult & { inventory: DocumentTransientHighlightInventory } {
    const currentInventory = cloneInventory(inventory);
    const purgedRefIds = new Set<string>();
    let firstError: unknown = null;
    let hadError = false;
    let hadRejection = false;

    for (const ref of currentInventory.appliedRefs) {
      try {
        const purged = annotationPort.purgeAnnotation(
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
    const remainingInventory = {
      desired: desiredHighlightsForRefs(
        currentInventory.desired,
        remainingRefs,
      ),
      appliedRefs: remainingRefs,
    };
    return {
      firstError,
      hadError,
      hadRejection,
      inventory: remainingInventory,
      remainingRefs,
    };
  }

  private purgeOwnerInventory(
    viewerDocumentId: string,
    state: DocumentTransientHighlightState,
    ownerKey: TransientHighlightOwnerKey,
    annotationPort: TransientAnnotationAdapterPort,
  ): PurgeResult {
    const currentInventory =
      state.ownerInventories.get(ownerKey) ?? emptyInventory();
    const purge = this.purgeInventory(
      viewerDocumentId,
      currentInventory,
      annotationPort,
    );
    this.commitOwnerInventory(state, ownerKey, purge.inventory);
    return purge;
  }

  private purgeDocumentInventories(
    viewerDocumentId: string,
    state: DocumentTransientHighlightState,
    annotationPort: TransientAnnotationAdapterPort,
  ): PurgeResult {
    let aggregate = emptyPurgeResult();
    for (const ownerKey of [...state.ownerInventories.keys()]) {
      aggregate = combinePurgeResults(
        aggregate,
        this.purgeOwnerInventory(
          viewerDocumentId,
          state,
          ownerKey,
          annotationPort,
        ),
      );
    }
    return aggregate;
  }

  private purgeClosedCleanupDebts(
    viewerDocumentId: string,
    ownerKey?: TransientHighlightOwnerKey,
  ): PurgeResult {
    const debts = this.closedCleanupDebts.get(viewerDocumentId) ?? [];
    let aggregate = emptyPurgeResult();
    const remainingDebts: ClosedDocumentCleanupDebt[] = [];

    for (const debt of debts) {
      if (ownerKey !== undefined && debt.ownerKey !== ownerKey) {
        remainingDebts.push(debt);
        continue;
      }
      const purge = this.purgeInventory(
        viewerDocumentId,
        debt.inventory,
        debt.annotationPort,
      );
      aggregate = combinePurgeResults(aggregate, purge);
      if (purge.inventory.appliedRefs.length) {
        remainingDebts.push({
          ...debt,
          inventory: cloneInventory(purge.inventory),
        });
      }
    }

    if (remainingDebts.length) {
      this.closedCleanupDebts.set(viewerDocumentId, remainingDebts);
    } else {
      this.closedCleanupDebts.delete(viewerDocumentId);
    }
    return aggregate;
  }

  private retainStateCleanupDebt(
    viewerDocumentId: string,
    state: DocumentTransientHighlightState,
    annotationPort: TransientAnnotationAdapterPort,
  ): void {
    const retained = [...state.ownerInventories].flatMap(
      ([ownerKey, inventory]): ClosedDocumentCleanupDebt[] =>
        inventory.appliedRefs.length
          ? [
              {
                annotationPort,
                generation: state.generation,
                inventory: cloneInventory(inventory),
                ownerKey,
              },
            ]
          : [],
    );
    if (!retained.length) return;
    this.closedCleanupDebts.set(viewerDocumentId, [
      ...(this.closedCleanupDebts.get(viewerDocumentId) ?? []),
      ...retained,
    ]);
  }

  private createTransientHighlight(
    annotationPort: TransientAnnotationAdapterPort,
    viewerDocumentId: string,
    highlight: DesiredTransientHighlight,
  ): ViewerHighlightAnnotationRef | null {
    const created = annotationPort.createAnnotation(
      viewerDocumentId,
      highlight.pageIndex,
      highlight.annotation,
    );
    return created ? transientHighlightRefFor(highlight) : null;
  }

  private rollbackCreatedHighlights(
    annotationPort: TransientAnnotationAdapterPort,
    viewerDocumentId: string,
    desired: DesiredTransientHighlight[],
    refs: ViewerHighlightAnnotationRef[],
  ): PurgeResult & { inventory: DocumentTransientHighlightInventory } {
    return this.purgeInventory(
      viewerDocumentId,
      { desired, appliedRefs: refs },
      annotationPort,
    );
  }

  private applyDesiredHighlights(
    viewerDocumentId: string,
    state: DocumentTransientHighlightState,
    ownerKey: TransientHighlightOwnerKey,
    desired: DesiredTransientHighlight[],
  ): TransientHighlightOwnerMutationOutcome {
    const createdRefs: ViewerHighlightAnnotationRef[] = [];
    for (const highlight of desired) {
      let created: ViewerHighlightAnnotationRef | null;
      try {
        created = this.createTransientHighlight(
          this.annotationPort,
          viewerDocumentId,
          highlight,
        );
      } catch (error) {
        const rollback = this.rollbackCreatedHighlights(
          this.annotationPort,
          viewerDocumentId,
          desired,
          createdRefs,
        );
        this.commitOwnerInventory(state, ownerKey, rollback.inventory);
        if (rollback.hadError || rollback.hadRejection) {
          logApiError(
            "Failed to roll back transient highlights",
            rollback.hadError
              ? rollback.firstError
              : pdfAnnotationsInitializingError(),
          );
        }
        return failedOutcome(error);
      }

      if (!created) {
        const rollback = this.rollbackCreatedHighlights(
          this.annotationPort,
          viewerDocumentId,
          desired,
          createdRefs,
        );
        this.commitOwnerInventory(state, ownerKey, rollback.inventory);
        if (rollback.hadError) {
          logApiError(
            "Failed to roll back transient highlights",
            rollback.firstError,
          );
        }
        return failedOutcome(
          rollback.hadError || rollback.hadRejection
            ? rollback.hadError
              ? rollback.firstError
              : pdfAnnotationsInitializingError()
            : undefined,
        );
      }
      createdRefs.push(created);
    }

    this.commitOwnerInventory(state, ownerKey, {
      desired,
      appliedRefs: createdRefs,
    });
    return appliedOutcome();
  }

  private replaceTransientHighlightOwnerInternal(
    viewerDocumentId: string,
    ownerKey: TransientHighlightOwnerKey,
    regions: DrawableHighlightRegion[],
    options: { contents: string },
  ): TransientHighlightOwnerMutationOutcome {
    const state = this.documentStateFor(viewerDocumentId);
    this.bumpOwnerRevision(state, ownerKey);

    const purge = this.purgeOwnerInventory(
      viewerDocumentId,
      state,
      ownerKey,
      this.annotationPort,
    );
    if (purge.hadError || purge.hadRejection) {
      return failedOutcome(purge.hadError ? purge.firstError : undefined);
    }

    let desired: DesiredTransientHighlight[];
    try {
      desired = buildTransientHighlightsFromRegions(regions, options);
    } catch (cause) {
      return failedOutcome(cause);
    }
    if (!desired.length) {
      this.commitOwnerInventory(state, ownerKey, emptyInventory());
      return appliedOutcome();
    }
    return this.applyDesiredHighlights(
      viewerDocumentId,
      state,
      ownerKey,
      desired,
    );
  }

  private clearTransientHighlightOwnerInternal(
    target: ClearDocumentHighlightsTarget,
    ownerKey: TransientHighlightOwnerKey,
  ): PurgeResult {
    let aggregate = emptyPurgeResult();
    for (const documentId of this.documentIdsForTarget(target)) {
      const state = this.documentStates.get(documentId);
      if (state) {
        this.bumpOwnerRevision(state, ownerKey);
        aggregate = combinePurgeResults(
          aggregate,
          this.purgeOwnerInventory(
            documentId,
            state,
            ownerKey,
            this.annotationPort,
          ),
        );
      }
      aggregate = combinePurgeResults(
        aggregate,
        this.purgeClosedCleanupDebts(documentId, ownerKey),
      );
    }
    return aggregate;
  }

  private clearDocumentHighlightsInternal(
    target: ClearDocumentHighlightsTarget,
  ): PurgeResult {
    let aggregate = emptyPurgeResult();
    for (const documentId of this.documentIdsForTarget(target)) {
      const state = this.documentStates.get(documentId);
      if (state) {
        state.lifecycleRevision += 1;
        state.activeLease = null;
        aggregate = combinePurgeResults(
          aggregate,
          this.purgeDocumentInventories(documentId, state, this.annotationPort),
        );
      }
      aggregate = combinePurgeResults(
        aggregate,
        this.purgeClosedCleanupDebts(documentId),
      );
    }
    return aggregate;
  }

  private restoreOwnerInventories({
    expectedLease,
    expectedLifecycleRevision,
    expectedOwnerRevisions,
    state,
    suspendedInventories,
    viewerDocumentId,
  }: {
    expectedLease: symbol;
    expectedLifecycleRevision: number;
    expectedOwnerRevisions: ReadonlyMap<TransientHighlightOwnerKey, number>;
    state: DocumentTransientHighlightState;
    suspendedInventories: ReadonlyMap<
      TransientHighlightOwnerKey,
      DocumentTransientHighlightInventory
    >;
    viewerDocumentId: string;
  }): void {
    if (
      state.activeLease !== expectedLease ||
      state.lifecycleRevision !== expectedLifecycleRevision
    ) {
      return;
    }

    let firstError: unknown = null;
    let hadError = false;
    for (const [ownerKey, suspendedInventory] of suspendedInventories) {
      if (
        this.ownerRevision(state, ownerKey) !==
        expectedOwnerRevisions.get(ownerKey)
      ) {
        continue;
      }
      try {
        this.restoreOwnerInventory(
          viewerDocumentId,
          state,
          ownerKey,
          suspendedInventory,
        );
      } catch (error) {
        if (!hadError) {
          firstError = error;
          hadError = true;
        }
      }
    }
    if (hadError) throw firstError;
  }

  private restoreOwnerInventory(
    viewerDocumentId: string,
    state: DocumentTransientHighlightState,
    ownerKey: TransientHighlightOwnerKey,
    suspendedInventory: DocumentTransientHighlightInventory,
  ): void {
    if (!suspendedInventory.desired.length) return;
    const desiredIds = new Set(
      suspendedInventory.desired.map((highlight) => highlight.annotation.id),
    );
    const restoredRefsById = new Map(
      (state.ownerInventories.get(ownerKey)?.appliedRefs ?? [])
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
      this.commitOwnerInventory(state, ownerKey, {
        desired: desiredHighlightsForRefs(suspendedInventory.desired, refs),
        appliedRefs: refs,
      });
    };

    for (const highlight of suspendedInventory.desired) {
      if (restoredRefsById.has(highlight.annotation.id)) continue;
      let created: ViewerHighlightAnnotationRef | null;
      try {
        created = this.createTransientHighlight(
          this.annotationPort,
          viewerDocumentId,
          highlight,
        );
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
