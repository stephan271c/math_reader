import type {
  AnnotationAutosaveAdapterPort,
  PdfAnnotationEvent,
} from "@/sections/pdf-viewer/adapter/types";
import type { ViewerDocumentIdentityResolver } from "@/sections/pdf-viewer/pdf-viewer-document-identity";
import {
  autosaveAttempt,
  autosaveDebounceTimer,
  cleanAutosaveState,
  clearAutosaveDebounce,
  completeAutosaveAttempt,
  isAutosaveStateTracked,
  isCurrentAutosaveAttempt,
  markAutosaveDebouncing,
  markAutosaveDirty,
  retireAutosaveAttempt,
  shouldScheduleAutosave,
  startAutosaveAttempt,
  type AnnotationAutosaveAttempt,
  type AnnotationAutosaveDocumentState,
} from "./annotation-autosave-lifecycle";
import {
  assertBoundedAnnotationSnapshot,
  emptyAnnotationSnapshot,
  persistedAnnotationId,
  type AnnotationSnapshot,
  type PersistedAnnotation,
  type AnnotationSnapshotRead,
} from "./annotation-snapshot";

const ANNOTATION_AUTOSAVE_DELAY_MS = 900;

export type AnnotationAutosaveContext = Readonly<{
  annotationAutosavePort: AnnotationAutosaveAdapterPort;
  apiUrl: string;
  viewerIdentity: ViewerDocumentIdentityResolver;
}>;

export type AnnotationAutosaveFailure = Readonly<{
  error: unknown;
  type: "save-failed" | "hydration-failed" | "revision-conflict";
  viewerDocumentId: string;
}>;

export type AnnotationReadResult =
  | Readonly<{ etag: string; status: "not-modified" }>
  | Readonly<{ etag: string; status: "ok"; value: AnnotationSnapshotRead }>;

export type AnnotationAutosaveReadPort = (input: {
  apiUrl: string;
  backendDocumentId: string;
  etag?: string;
  signal: AbortSignal;
}) => Promise<AnnotationReadResult>;

export type AnnotationAutosaveSavePort = (input: {
  apiUrl: string;
  backendDocumentId: string;
  expectedRevision: number;
  signal: AbortSignal;
  snapshot: AnnotationSnapshot;
}) => Promise<Readonly<{ etag: string; revision: number }>>;

export type AnnotationAutosaveClock = Readonly<{
  cancel: (timer: number) => void;
  schedule: (callback: () => void, delayMs: number) => number;
}>;

const browserClock: AnnotationAutosaveClock = {
  cancel: (timer) => window.clearTimeout(timer),
  schedule: (callback, delayMs) => window.setTimeout(callback, delayMs),
};

export class AnnotationRevisionConflictError extends Error {
  readonly code = "document_annotation_revision_conflict";

  constructor(
    readonly currentRevision: number | null,
    readonly expectedRevision: number,
  ) {
    super(
      "Document annotations changed elsewhere. The latest annotations were reloaded.",
    );
    this.name = "AnnotationRevisionConflictError";
  }
}

type CachedAnnotations = Readonly<{
  etag: string;
  revision: number;
  snapshot: AnnotationSnapshot;
}>;

type HydrationAttempt = Readonly<{
  apiUrl: string;
  backendDocumentId: string;
  controller: AbortController;
}>;

type SnapshotEntry =
  | Readonly<{ annotation: PersistedAnnotation; kind: "annotation" }>
  | Readonly<{ kind: "deleted" }>;

type ConflictReloadOutcome = "failed" | "replay-ready" | "resolved" | "stale";

function snapshotEntries(
  snapshot: AnnotationSnapshot,
): Map<string, SnapshotEntry> {
  const entries = new Map<string, SnapshotEntry>();
  snapshot.annotations.forEach((annotation) =>
    entries.set(persistedAnnotationId(annotation), {
      annotation,
      kind: "annotation",
    }),
  );
  snapshot.deleted_annotation_ids.forEach((id) =>
    entries.set(id, { kind: "deleted" }),
  );
  return entries;
}

function snapshotEntriesEqual(
  left: SnapshotEntry | undefined,
  right: SnapshotEntry | undefined,
): boolean {
  if (left?.kind !== right?.kind) return false;
  if (!left || !right || left.kind === "deleted" || right.kind === "deleted")
    return true;
  return jsonValuesEqual(left.annotation, right.annotation);
}

function jsonValuesEqual(left: unknown, right: unknown): boolean {
  if (Object.is(left, right)) return true;
  if (Array.isArray(left) || Array.isArray(right)) {
    return (
      Array.isArray(left) &&
      Array.isArray(right) &&
      left.length === right.length &&
      left.every((value, index) => jsonValuesEqual(value, right[index]))
    );
  }
  if (
    left === null ||
    right === null ||
    typeof left !== "object" ||
    typeof right !== "object"
  )
    return false;
  const leftRecord = left as Readonly<Record<string, unknown>>;
  const rightRecord = right as Readonly<Record<string, unknown>>;
  const leftKeys = Object.keys(leftRecord).sort();
  const rightKeys = Object.keys(rightRecord).sort();
  return (
    leftKeys.length === rightKeys.length &&
    leftKeys.every(
      (key, index) =>
        key === rightKeys[index] &&
        jsonValuesEqual(leftRecord[key], rightRecord[key]),
    )
  );
}

function annotationSnapshotsEqual(
  left: AnnotationSnapshot,
  right: AnnotationSnapshot,
): boolean {
  const leftEntries = snapshotEntries(left);
  const rightEntries = snapshotEntries(right);
  if (leftEntries.size !== rightEntries.size) return false;
  return [...leftEntries].every(([id, entry]) =>
    snapshotEntriesEqual(entry, rightEntries.get(id)),
  );
}

/** Applies local stable-ID changes relative to base on top of remote state. */
export function mergeAnnotationSnapshots(
  base: AnnotationSnapshot,
  local: AnnotationSnapshot,
  remote: AnnotationSnapshot,
): AnnotationSnapshot {
  const baseEntries = snapshotEntries(base);
  const localEntries = snapshotEntries(local);
  const mergedEntries = snapshotEntries(remote);
  const locallyObservedIds = new Set([
    ...baseEntries.keys(),
    ...localEntries.keys(),
  ]);

  for (const id of locallyObservedIds) {
    const baseEntry = baseEntries.get(id);
    const localEntry = localEntries.get(id);
    if (snapshotEntriesEqual(baseEntry, localEntry)) continue;
    if (localEntry) mergedEntries.set(id, localEntry);
    else mergedEntries.delete(id);
  }

  return assertBoundedAnnotationSnapshot({
    annotations: [...mergedEntries.values()].flatMap((entry) =>
      entry.kind === "annotation" ? [entry.annotation] : [],
    ),
    deleted_annotation_ids: [...mergedEntries].flatMap(([id, entry]) =>
      entry.kind === "deleted" ? [id] : [],
    ),
    version: 1,
  });
}

export class AnnotationAutosaveCoordinator {
  private context: AnnotationAutosaveContext;
  private readonly clock: AnnotationAutosaveClock;
  private readonly documentStates = new Map<
    string,
    AnnotationAutosaveDocumentState
  >();
  private readonly openDocumentIds = new Set<string>();
  private readonly annotationCache = new Map<string, CachedAnnotations>();
  private readonly hydratedSessions = new Map<string, string>();
  private readonly viewerReadyIds = new Set<string>();
  private readonly hydrationAttempts = new Map<string, HydrationAttempt>();
  private readonly hydrationSuppression = new Set<string>();
  private readonly mutationGenerations = new Map<string, number>();
  private readonly conflictReplayIds = new Set<string>();
  private readonly autosaveSettlements = new Map<string, Promise<void>>();
  private readonly hydrationSettlements = new Map<string, Promise<void>>();
  private readonly lastSaveErrors = new Map<string, unknown>();
  private readonly reportFailure: (failure: AnnotationAutosaveFailure) => void;
  private readonly readAnnotations: AnnotationAutosaveReadPort;
  private readonly saveAnnotations: AnnotationAutosaveSavePort;
  private disposed = false;

  constructor({
    clock = browserClock,
    context,
    initialOpenDocumentIds = [],
    readAnnotations,
    reportFailure,
    saveAnnotations,
  }: {
    clock?: AnnotationAutosaveClock;
    context: AnnotationAutosaveContext;
    initialOpenDocumentIds?: readonly string[];
    readAnnotations: AnnotationAutosaveReadPort;
    reportFailure: (failure: AnnotationAutosaveFailure) => void;
    saveAnnotations: AnnotationAutosaveSavePort;
  }) {
    this.clock = clock;
    this.context = context;
    this.readAnnotations = readAnnotations;
    this.reportFailure = reportFailure;
    this.saveAnnotations = saveAnnotations;
    initialOpenDocumentIds.forEach((id) => this.openDocumentIds.add(id));
  }

  readonly handleAnnotationEvent = (
    event: PdfAnnotationEvent,
    fallbackDocumentId?: string | null,
  ): void => {
    const viewerDocumentId = event.documentId ?? fallbackDocumentId;
    if (!viewerDocumentId) return;
    if (event.type === "loaded") {
      this.viewerReadyIds.add(viewerDocumentId);
      void this.hydrateDocument(viewerDocumentId);
      return;
    }
    if (this.hydrationSuppression.has(viewerDocumentId)) return;
    const custom = event.annotation?.custom ?? event.annotation?.object?.custom;
    if (custom?.transient) return;
    this.mutationGenerations.set(
      viewerDocumentId,
      (this.mutationGenerations.get(viewerDocumentId) ?? 0) + 1,
    );
    this.markDirty(viewerDocumentId);
  };

  readonly markDirty = (viewerDocumentId: string): void => {
    if (this.disposed || !this.openDocumentIds.has(viewerDocumentId)) return;
    const handle = this.context.annotationAutosavePort.getAutosaveHandle();
    if (!handle) return;
    const state = this.documentState(viewerDocumentId);
    const timer = autosaveDebounceTimer(state);
    if (timer !== null) this.clock.cancel(timer);
    this.commitDocumentState(
      viewerDocumentId,
      markAutosaveDirty(clearAutosaveDebounce(state)),
    );
    this.scheduleIfEligible(viewerDocumentId);
  };

  readonly flushDocument = async (viewerDocumentId: string): Promise<void> => {
    if (this.disposed || !this.openDocumentIds.has(viewerDocumentId)) return;
    if (
      !isAutosaveStateTracked(this.documentState(viewerDocumentId)) &&
      !this.autosaveSettlements.has(viewerDocumentId)
    ) {
      return;
    }

    const hydration = this.hydrationSettlements.get(viewerDocumentId);
    if (hydration) await hydration;
    const backendDocumentId =
      this.context.viewerIdentity.backendDocumentIdForViewerId(
        viewerDocumentId,
      );
    if (!backendDocumentId) {
      if (isAutosaveStateTracked(this.documentState(viewerDocumentId))) {
        const error = new Error(
          "Annotations cannot be saved before upload completes.",
        );
        this.reportFailure({ error, type: "save-failed", viewerDocumentId });
        throw error;
      }
      return;
    }
    const session = this.sessionKey(this.context.apiUrl, backendDocumentId);
    if (this.hydratedSessions.get(viewerDocumentId) !== session) {
      await this.hydrateDocument(viewerDocumentId);
    }
    if (this.hydratedSessions.get(viewerDocumentId) !== session) {
      throw new Error("Annotations could not be loaded before closing.");
    }

    this.clearDebounce(viewerDocumentId);
    if (
      !this.autosaveSettlements.has(viewerDocumentId) &&
      this.documentState(viewerDocumentId).phase === "failed"
    ) {
      this.commitDocumentState(viewerDocumentId, { phase: "retryable-dirty" });
    }

    while (!this.disposed && this.openDocumentIds.has(viewerDocumentId)) {
      const pendingHydration =
        this.hydrationSettlements.get(viewerDocumentId);
      if (pendingHydration) {
        await pendingHydration;
        if (this.hydratedSessions.get(viewerDocumentId) !== session) {
          throw new Error("Annotations could not be loaded before closing.");
        }
      }
      const active = this.autosaveSettlements.get(viewerDocumentId);
      if (active) {
        await active;
      } else if (shouldScheduleAutosave(this.documentState(viewerDocumentId))) {
        await this.runAutosave(viewerDocumentId);
      } else {
        return;
      }
      const state = this.documentState(viewerDocumentId);
      if (state.phase === "failed") {
        throw (
          this.lastSaveErrors.get(viewerDocumentId) ??
          new Error("Annotation save failed before closing.")
        );
      }
      this.clearDebounce(viewerDocumentId);
    }
  };

  reconcileContext(context: AnnotationAutosaveContext): void {
    if (this.disposed) return;
    const previousApiUrl = this.context.apiUrl;
    this.context = context;
    for (const [viewerDocumentId, state] of [...this.documentStates]) {
      const attempt = autosaveAttempt(state);
      const backendDocumentId =
        context.viewerIdentity.backendDocumentIdForViewerId(viewerDocumentId);
      if (
        attempt &&
        (attempt.apiUrl !== context.apiUrl ||
          attempt.backendDocumentId !== backendDocumentId)
      ) {
        this.commitDocumentState(
          viewerDocumentId,
          retireAutosaveAttempt(state, attempt),
        );
        attempt.controller.abort();
      } else if (!backendDocumentId) {
        this.clearDebounce(viewerDocumentId);
      }
      this.scheduleIfEligible(viewerDocumentId);
    }
    for (const [viewerDocumentId, attempt] of this.hydrationAttempts) {
      const currentBackendDocumentId =
        context.viewerIdentity.backendDocumentIdForViewerId(viewerDocumentId);
      if (
        previousApiUrl !== context.apiUrl ||
        attempt.apiUrl !== context.apiUrl ||
        attempt.backendDocumentId !== currentBackendDocumentId
      ) {
        this.hydrationAttempts.delete(viewerDocumentId);
        this.hydrationSettlements.delete(viewerDocumentId);
        attempt.controller.abort();
      }
    }
    if (previousApiUrl !== context.apiUrl) {
      this.hydratedSessions.clear();
      this.conflictReplayIds.clear();
    } else {
      for (const viewerDocumentId of this.viewerReadyIds) {
        const backendDocumentId =
          context.viewerIdentity.backendDocumentIdForViewerId(viewerDocumentId);
        if (
          !backendDocumentId ||
          this.hydratedSessions.get(viewerDocumentId) !==
            this.sessionKey(context.apiUrl, backendDocumentId)
        ) {
          this.conflictReplayIds.delete(viewerDocumentId);
        }
      }
    }
    for (const viewerDocumentId of this.viewerReadyIds)
      void this.hydrateDocument(viewerDocumentId);
  }

  reconcileOpenDocuments(openIds: readonly string[]): void {
    if (this.disposed) return;
    const next = new Set(openIds);
    for (const viewerDocumentId of this.openDocumentIds) {
      if (next.has(viewerDocumentId)) continue;
      const state = this.documentStates.get(viewerDocumentId);
      if (state) {
        const timer = autosaveDebounceTimer(state);
        if (timer !== null) this.clock.cancel(timer);
        autosaveAttempt(state)?.controller.abort();
      }
      this.documentStates.delete(viewerDocumentId);
      this.hydratedSessions.delete(viewerDocumentId);
      this.viewerReadyIds.delete(viewerDocumentId);
      this.hydrationSuppression.delete(viewerDocumentId);
      this.mutationGenerations.delete(viewerDocumentId);
      this.conflictReplayIds.delete(viewerDocumentId);
      this.lastSaveErrors.delete(viewerDocumentId);
      const hydration = this.hydrationAttempts.get(viewerDocumentId);
      this.hydrationAttempts.delete(viewerDocumentId);
      this.hydrationSettlements.delete(viewerDocumentId);
      hydration?.controller.abort();
      this.context.annotationAutosavePort
        .getAutosaveHandle()
        ?.resetDocument(viewerDocumentId);
    }
    this.openDocumentIds.clear();
    openIds.forEach((id) => this.openDocumentIds.add(id));
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    for (const [viewerDocumentId, state] of this.documentStates) {
      const timer = autosaveDebounceTimer(state);
      if (timer !== null) this.clock.cancel(timer);
      autosaveAttempt(state)?.controller.abort();
      this.context.annotationAutosavePort
        .getAutosaveHandle()
        ?.resetDocument(viewerDocumentId);
    }
    this.hydrationAttempts.forEach((attempt) => attempt.controller.abort());
    this.documentStates.clear();
    this.hydrationAttempts.clear();
    this.hydratedSessions.clear();
    this.viewerReadyIds.clear();
    this.hydrationSuppression.clear();
    this.mutationGenerations.clear();
    this.conflictReplayIds.clear();
    this.autosaveSettlements.clear();
    this.hydrationSettlements.clear();
    this.lastSaveErrors.clear();
    this.openDocumentIds.clear();
  }

  private cacheKey(apiUrl: string, backendDocumentId: string): string {
    return `${apiUrl}\n${backendDocumentId}`;
  }

  private sessionKey(apiUrl: string, backendDocumentId: string): string {
    return this.cacheKey(apiUrl, backendDocumentId);
  }

  private hydrateDocument(
    viewerDocumentId: string,
    force = false,
  ): Promise<void> {
    const existing = this.hydrationSettlements.get(viewerDocumentId);
    if (existing) return existing;
    const settlement = this.performHydration(viewerDocumentId, force).finally(
      () => {
        if (this.hydrationSettlements.get(viewerDocumentId) === settlement) {
          this.hydrationSettlements.delete(viewerDocumentId);
        }
      },
    );
    this.hydrationSettlements.set(viewerDocumentId, settlement);
    return settlement;
  }

  private async performHydration(
    viewerDocumentId: string,
    force = false,
  ): Promise<void> {
    if (
      this.disposed ||
      !this.openDocumentIds.has(viewerDocumentId) ||
      !this.viewerReadyIds.has(viewerDocumentId)
    )
      return;
    const handle = this.context.annotationAutosavePort.getAutosaveHandle();
    const backendDocumentId =
      this.context.viewerIdentity.backendDocumentIdForViewerId(
        viewerDocumentId,
      );
    if (!handle || !backendDocumentId) return;
    const apiUrl = this.context.apiUrl;
    const session = this.sessionKey(apiUrl, backendDocumentId);
    if (!force && this.hydratedSessions.get(viewerDocumentId) === session)
      return;
    const existingAttempt = this.hydrationAttempts.get(viewerDocumentId);
    if (existingAttempt) return;
    const attempt: HydrationAttempt = {
      apiUrl,
      backendDocumentId,
      controller: new AbortController(),
    };
    this.hydrationAttempts.set(viewerDocumentId, attempt);
    const cacheKey = this.cacheKey(apiUrl, backendDocumentId);
    const cached = this.annotationCache.get(cacheKey);
    const mutationGeneration =
      this.mutationGenerations.get(viewerDocumentId) ?? 0;
    try {
      await handle.captureSourceAnnotations(viewerDocumentId);
      let result = await this.readAnnotations({
        apiUrl,
        backendDocumentId,
        ...(force ? {} : cached ? { etag: cached.etag } : {}),
        signal: attempt.controller.signal,
      });
      if (result.status === "not-modified" && !cached) {
        result = await this.readAnnotations({
          apiUrl,
          backendDocumentId,
          signal: attempt.controller.signal,
        });
      }
      if (!this.hydrationIsCurrent(viewerDocumentId, attempt)) return;
      const canonical =
        result.status === "not-modified"
          ? cached
          : {
              etag: result.etag,
              revision: result.value.revision,
              snapshot: result.value.snapshot,
            };
      if (!canonical)
        throw new Error(
          "Annotation cache was unavailable for a not-modified response.",
        );
      const hasLocalEdits =
        (this.mutationGenerations.get(viewerDocumentId) ?? 0) !==
        mutationGeneration;
      const snapshot = hasLocalEdits
        ? mergeAnnotationSnapshots(
            emptyAnnotationSnapshot(),
            await handle.serializeSnapshot(viewerDocumentId),
            canonical.snapshot,
          )
        : canonical.snapshot;
      this.hydrationSuppression.add(viewerDocumentId);
      try {
        await handle.applySnapshot(viewerDocumentId, snapshot);
      } finally {
        this.hydrationSuppression.delete(viewerDocumentId);
      }
      if (!this.hydrationIsCurrent(viewerDocumentId, attempt)) return;
      this.annotationCache.set(cacheKey, canonical);
      this.hydratedSessions.set(viewerDocumentId, session);
      this.scheduleIfEligible(viewerDocumentId);
    } catch (error) {
      if (this.hydrationIsCurrent(viewerDocumentId, attempt)) {
        this.reportFailure({
          error,
          type: "hydration-failed",
          viewerDocumentId,
        });
      }
    } finally {
      if (this.hydrationAttempts.get(viewerDocumentId) === attempt) {
        this.hydrationAttempts.delete(viewerDocumentId);
      }
    }
  }

  private hydrationIsCurrent(
    viewerDocumentId: string,
    attempt: HydrationAttempt,
  ): boolean {
    return (
      !this.disposed &&
      this.openDocumentIds.has(viewerDocumentId) &&
      this.hydrationAttempts.get(viewerDocumentId) === attempt &&
      this.context.apiUrl === attempt.apiUrl &&
      this.context.viewerIdentity.viewerDocumentMatchesBackendDocumentId(
        viewerDocumentId,
        attempt.backendDocumentId,
      )
    );
  }

  private documentState(
    viewerDocumentId: string,
  ): AnnotationAutosaveDocumentState {
    return this.documentStates.get(viewerDocumentId) ?? cleanAutosaveState();
  }

  private commitDocumentState(
    viewerDocumentId: string,
    state: AnnotationAutosaveDocumentState,
  ): void {
    if (isAutosaveStateTracked(state))
      this.documentStates.set(viewerDocumentId, state);
    else this.documentStates.delete(viewerDocumentId);
  }

  private clearDebounce(viewerDocumentId: string): void {
    const state = this.documentState(viewerDocumentId);
    const timer = autosaveDebounceTimer(state);
    if (timer === null) return;
    this.clock.cancel(timer);
    this.commitDocumentState(viewerDocumentId, clearAutosaveDebounce(state));
  }

  private scheduleIfEligible(viewerDocumentId: string): void {
    if (this.disposed || !this.openDocumentIds.has(viewerDocumentId)) return;
    const state = this.documentState(viewerDocumentId);
    if (
      !shouldScheduleAutosave(state) ||
      !this.context.annotationAutosavePort.getAutosaveHandle()
    )
      return;
    const backendDocumentId =
      this.context.viewerIdentity.backendDocumentIdForViewerId(
        viewerDocumentId,
      );
    if (!backendDocumentId) return;
    const session = this.sessionKey(this.context.apiUrl, backendDocumentId);
    if (this.hydratedSessions.get(viewerDocumentId) !== session) {
      void this.hydrateDocument(viewerDocumentId);
      return;
    }
    const timer = this.clock.schedule(() => {
      const current = this.documentState(viewerDocumentId);
      if (autosaveDebounceTimer(current) !== timer) return;
      this.commitDocumentState(
        viewerDocumentId,
        clearAutosaveDebounce(current),
      );
      void this.runAutosave(viewerDocumentId);
    }, ANNOTATION_AUTOSAVE_DELAY_MS);
    this.commitDocumentState(
      viewerDocumentId,
      markAutosaveDebouncing(state, timer),
    );
  }

  private attemptIsCurrent(
    viewerDocumentId: string,
    attempt: AnnotationAutosaveAttempt,
  ): boolean {
    return (
      !this.disposed &&
      this.openDocumentIds.has(viewerDocumentId) &&
      isCurrentAutosaveAttempt(this.documentState(viewerDocumentId), attempt) &&
      this.context.apiUrl === attempt.apiUrl &&
      this.context.viewerIdentity.viewerDocumentMatchesBackendDocumentId(
        viewerDocumentId,
        attempt.backendDocumentId,
      )
    );
  }

  private runAutosave(viewerDocumentId: string): Promise<void> {
    const existing = this.autosaveSettlements.get(viewerDocumentId);
    if (existing) return existing;
    const settlement = this.performAutosave(viewerDocumentId).finally(() => {
      if (this.autosaveSettlements.get(viewerDocumentId) === settlement) {
        this.autosaveSettlements.delete(viewerDocumentId);
      }
    });
    this.autosaveSettlements.set(viewerDocumentId, settlement);
    return settlement;
  }

  private async performAutosave(viewerDocumentId: string): Promise<void> {
    const state = this.documentState(viewerDocumentId);
    if (!shouldScheduleAutosave(state)) return;
    const handle = this.context.annotationAutosavePort.getAutosaveHandle();
    const backendDocumentId =
      this.context.viewerIdentity.backendDocumentIdForViewerId(
        viewerDocumentId,
      );
    if (!handle || !backendDocumentId) return;
    const cacheKey = this.cacheKey(this.context.apiUrl, backendDocumentId);
    const cached = this.annotationCache.get(cacheKey);
    if (!cached) {
      void this.hydrateDocument(viewerDocumentId);
      return;
    }
    const attempt: AnnotationAutosaveAttempt = {
      apiUrl: this.context.apiUrl,
      backendDocumentId,
      controller: new AbortController(),
    };
    const savingState = startAutosaveAttempt(state, attempt);
    if (!isCurrentAutosaveAttempt(savingState, attempt)) return;
    this.commitDocumentState(viewerDocumentId, savingState);
    let savedCurrentAttempt = false;
    let canceledOrStale = false;
    let conflictOutcome: ConflictReloadOutcome | null = null;
    const isConflictReplay = this.conflictReplayIds.has(viewerDocumentId);
    try {
      const snapshot = await handle.serializeSnapshot(viewerDocumentId);
      if (!this.attemptIsCurrent(viewerDocumentId, attempt))
        throw new Error("Annotation autosave became stale.");
      const saved = await this.saveAnnotations({
        apiUrl: attempt.apiUrl,
        backendDocumentId,
        expectedRevision: cached.revision,
        signal: attempt.controller.signal,
        snapshot,
      });
      if (!this.attemptIsCurrent(viewerDocumentId, attempt))
        throw new Error("Annotation autosave became stale.");
      this.annotationCache.set(cacheKey, {
        etag: saved.etag,
        revision: saved.revision,
        snapshot,
      });
      this.conflictReplayIds.delete(viewerDocumentId);
      this.lastSaveErrors.delete(viewerDocumentId);
      savedCurrentAttempt = true;
    } catch (error) {
      if (!this.attemptIsCurrent(viewerDocumentId, attempt)) {
        canceledOrStale = true;
      } else if (error instanceof AnnotationRevisionConflictError) {
        conflictOutcome = await this.reloadAfterConflict(
          viewerDocumentId,
          attempt,
          error,
          cached.snapshot,
          isConflictReplay,
        );
        if (conflictOutcome === "failed") {
          this.lastSaveErrors.set(viewerDocumentId, error);
        }
      } else {
        this.lastSaveErrors.set(viewerDocumentId, error);
        this.reportFailure({ error, type: "save-failed", viewerDocumentId });
      }
    } finally {
      const current = this.documentState(viewerDocumentId);
      if (!isCurrentAutosaveAttempt(current, attempt)) return;
      if (conflictOutcome === "replay-ready") {
        this.commitDocumentState(viewerDocumentId, {
          phase: "retryable-dirty",
        });
        this.scheduleIfEligible(viewerDocumentId);
        return;
      }
      if (conflictOutcome === "resolved") {
        this.commitDocumentState(viewerDocumentId, cleanAutosaveState());
        return;
      }
      if (conflictOutcome === "failed") {
        this.commitDocumentState(viewerDocumentId, { phase: "failed" });
        return;
      }
      this.commitDocumentState(
        viewerDocumentId,
        completeAutosaveAttempt(current, attempt, {
          canceledOrStale,
          savedCurrentAttempt,
        }),
      );
      this.scheduleIfEligible(viewerDocumentId);
    }
  }

  private async reloadAfterConflict(
    viewerDocumentId: string,
    attempt: AnnotationAutosaveAttempt,
    error: AnnotationRevisionConflictError,
    baseSnapshot: AnnotationSnapshot,
    isConflictReplay: boolean,
  ): Promise<ConflictReloadOutcome> {
    const handle = this.context.annotationAutosavePort.getAutosaveHandle();
    if (!handle) return "failed";
    try {
      const result = await this.readAnnotations({
        apiUrl: attempt.apiUrl,
        backendDocumentId: attempt.backendDocumentId,
        signal: attempt.controller.signal,
      });
      if (
        result.status !== "ok" ||
        !this.attemptIsCurrent(viewerDocumentId, attempt)
      )
        return "stale";
      const localSnapshot = await handle.serializeSnapshot(viewerDocumentId);
      const mergedSnapshot = mergeAnnotationSnapshots(
        baseSnapshot,
        localSnapshot,
        result.value.snapshot,
      );
      this.hydrationSuppression.add(viewerDocumentId);
      try {
        await handle.applySnapshot(viewerDocumentId, mergedSnapshot);
      } finally {
        this.hydrationSuppression.delete(viewerDocumentId);
      }
      if (!this.attemptIsCurrent(viewerDocumentId, attempt)) return "stale";
      this.annotationCache.set(
        this.cacheKey(attempt.apiUrl, attempt.backendDocumentId),
        {
          etag: result.etag,
          revision: result.value.revision,
          snapshot: result.value.snapshot,
        },
      );
      this.reportFailure({
        error,
        type: "revision-conflict",
        viewerDocumentId,
      });
      if (annotationSnapshotsEqual(mergedSnapshot, result.value.snapshot)) {
        this.conflictReplayIds.delete(viewerDocumentId);
        return "resolved";
      }
      if (isConflictReplay) {
        this.conflictReplayIds.delete(viewerDocumentId);
        return "failed";
      }
      this.conflictReplayIds.add(viewerDocumentId);
      return "replay-ready";
    } catch (reloadError) {
      if (this.attemptIsCurrent(viewerDocumentId, attempt)) {
        this.reportFailure({
          error: reloadError,
          type: "save-failed",
          viewerDocumentId,
        });
      }
      this.conflictReplayIds.delete(viewerDocumentId);
      return this.attemptIsCurrent(viewerDocumentId, attempt)
        ? "failed"
        : "stale";
    }
  }
}
