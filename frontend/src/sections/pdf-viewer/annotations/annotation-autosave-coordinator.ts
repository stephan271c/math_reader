import type {
  AnnotationAutosaveAdapterPort,
  AnnotationAutosaveHandle,
  PdfAnnotationEvent,
} from "@/sections/pdf-viewer/adapter/types";
import type { WithTransientHighlightsSuspended } from "@/sections/pdf-viewer/highlights/transient-highlight-controller";
import type { ViewerDocumentIdentityResolver } from "@/sections/pdf-viewer/pdf-viewer-document-identity";
import {
  autosaveAttempt,
  isCurrentAutosaveAttempt,
  autosaveDebounceTimer,
  isAutosaveStateTracked,
  shouldScheduleAutosave,
  cleanAutosaveState,
  clearAutosaveDebounce,
  completeAutosaveAttempt,
  markAutosaveDebouncing,
  markAutosaveDirty,
  retireAutosaveAttempt,
  startAutosaveAttempt,
  type AnnotationAutosaveAttempt,
  type AnnotationAutosaveDocumentState,
} from "./annotation-autosave-lifecycle";

const ANNOTATION_AUTOSAVE_DELAY_MS = 900;

export type AnnotationAutosaveContext = Readonly<{
  annotationAutosavePort: AnnotationAutosaveAdapterPort;
  apiUrl: string;
  viewerIdentity: ViewerDocumentIdentityResolver;
  withTransientHighlightsSuspended: WithTransientHighlightsSuspended;
}>;

export type AnnotationAutosaveFailure = Readonly<{
  error: unknown;
  type: "save-failed";
  viewerDocumentId: string;
}>;

export type AnnotationAutosaveUploadPort = (input: {
  apiUrl: string;
  backendDocumentId: string;
  file: File;
  signal: AbortSignal;
}) => Promise<unknown>;

export type AnnotationAutosaveClock = Readonly<{
  cancel: (timer: number) => void;
  schedule: (callback: () => void, delayMs: number) => number;
}>;

const browserClock: AnnotationAutosaveClock = {
  cancel: (timer) => window.clearTimeout(timer),
  schedule: (callback, delayMs) => window.setTimeout(callback, delayMs),
};

class StaleAutosaveError extends Error {
  constructor() {
    super("Annotation autosave became stale.");
    this.name = "StaleAutosaveError";
  }
}

export class AnnotationAutosaveCoordinator {
  private context: AnnotationAutosaveContext;
  private readonly clock: AnnotationAutosaveClock;
  private readonly documentStates = new Map<
    string,
    AnnotationAutosaveDocumentState
  >();
  private readonly openDocumentIds = new Set<string>();
  private readonly reportFailure: (failure: AnnotationAutosaveFailure) => void;
  private readonly uploadAnnotatedPdf: AnnotationAutosaveUploadPort;
  private disposed = false;

  constructor({
    clock = browserClock,
    context,
    initialOpenDocumentIds = [],
    reportFailure,
    uploadAnnotatedPdf,
  }: {
    clock?: AnnotationAutosaveClock;
    context: AnnotationAutosaveContext;
    initialOpenDocumentIds?: readonly string[];
    reportFailure: (failure: AnnotationAutosaveFailure) => void;
    uploadAnnotatedPdf: AnnotationAutosaveUploadPort;
  }) {
    this.clock = clock;
    this.context = context;
    this.reportFailure = reportFailure;
    this.uploadAnnotatedPdf = uploadAnnotatedPdf;
    for (const documentId of initialOpenDocumentIds) {
      this.openDocumentIds.add(documentId);
    }
  }

  readonly handleAnnotationEvent = (
    event: PdfAnnotationEvent,
    fallbackDocumentId?: string | null,
  ): void => {
    if (event.type === "loaded") return;
    const custom = event.annotation?.custom ?? event.annotation?.object?.custom;
    if (custom?.transient) return;
    const viewerDocumentId = event.documentId ?? fallbackDocumentId;
    if (!viewerDocumentId) return;
    this.markDirty(viewerDocumentId);
  };

  readonly markDirty = (viewerDocumentId: string): void => {
    if (
      this.disposed ||
      !this.openDocumentIds.has(viewerDocumentId) ||
      !this.context.annotationAutosavePort.getAutosaveHandle()
    ) {
      return;
    }

    const state = this.documentState(viewerDocumentId);
    const timer = autosaveDebounceTimer(state);
    if (timer !== null) {
      this.clock.cancel(timer);
    }
    const dirtyState = markAutosaveDirty(clearAutosaveDebounce(state));
    this.commitDocumentState(viewerDocumentId, dirtyState);
    this.scheduleIfEligible(viewerDocumentId);
  };

  reconcileContext(context: AnnotationAutosaveContext): void {
    if (this.disposed) return;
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
  }

  reconcileOpenDocuments(openIds: readonly string[]): void {
    if (this.disposed) return;
    const nextOpenDocumentIds = new Set(openIds);
    for (const [viewerDocumentId, state] of [...this.documentStates]) {
      if (nextOpenDocumentIds.has(viewerDocumentId)) continue;
      this.documentStates.delete(viewerDocumentId);
      const timer = autosaveDebounceTimer(state);
      if (timer !== null) this.clock.cancel(timer);
      autosaveAttempt(state)?.controller.abort();
    }
    this.openDocumentIds.clear();
    for (const viewerDocumentId of nextOpenDocumentIds) {
      this.openDocumentIds.add(viewerDocumentId);
    }
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    const ownedStates = [...this.documentStates.values()];
    this.documentStates.clear();
    this.openDocumentIds.clear();
    for (const state of ownedStates) {
      const timer = autosaveDebounceTimer(state);
      if (timer !== null) this.clock.cancel(timer);
      autosaveAttempt(state)?.controller.abort();
    }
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
    if (isAutosaveStateTracked(state)) {
      this.documentStates.set(viewerDocumentId, state);
    } else {
      this.documentStates.delete(viewerDocumentId);
    }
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
    if (!shouldScheduleAutosave(state)) return;
    if (!this.context.annotationAutosavePort.getAutosaveHandle()) return;
    if (
      !this.context.viewerIdentity.backendDocumentIdForViewerId(
        viewerDocumentId,
      )
    ) {
      return;
    }

    const timer = this.clock.schedule(() => {
      const currentState = this.documentState(viewerDocumentId);
      if (autosaveDebounceTimer(currentState) !== timer) return;
      this.commitDocumentState(
        viewerDocumentId,
        clearAutosaveDebounce(currentState),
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

  private async runAutosave(viewerDocumentId: string): Promise<void> {
    const state = this.documentState(viewerDocumentId);
    if (!shouldScheduleAutosave(state)) return;
    const autosaveHandle =
      this.context.annotationAutosavePort.getAutosaveHandle();
    const backendDocumentId =
      this.context.viewerIdentity.backendDocumentIdForViewerId(
        viewerDocumentId,
      );
    if (!autosaveHandle || !backendDocumentId) return;

    const attempt: AnnotationAutosaveAttempt = {
      apiUrl: this.context.apiUrl,
      backendDocumentId,
      controller: new AbortController(),
    };
    const savingState = startAutosaveAttempt(state, attempt);
    if (!isCurrentAutosaveAttempt(savingState, attempt)) return;
    this.commitDocumentState(viewerDocumentId, savingState);

    const suspension = this.context.withTransientHighlightsSuspended;
    let ranSuspendedWork = false;
    let savedCurrentAttempt = false;
    let canceledOrStale = false;
    const isCurrent = () => this.attemptIsCurrent(viewerDocumentId, attempt);

    try {
      this.throwIfNotCurrent(isCurrent);
      await suspension({
        isCurrent,
        run: async () => {
          ranSuspendedWork = true;
          const file = await this.exportAnnotatedPdf({
            attempt,
            autosaveHandle,
            isCurrent,
            viewerDocumentId,
          });
          this.throwIfNotCurrent(isCurrent);
          await this.uploadAnnotatedPdf({
            apiUrl: attempt.apiUrl,
            backendDocumentId: attempt.backendDocumentId,
            file,
            signal: attempt.controller.signal,
          });
          this.throwIfNotCurrent(isCurrent);
          savedCurrentAttempt = true;
        },
        viewerDocumentId,
      });
      if (!ranSuspendedWork) {
        this.throwIfNotCurrent(isCurrent);
        throw new Error("Transient highlights could not be suspended.");
      }
      this.throwIfNotCurrent(isCurrent);
    } catch (error) {
      if (!isCurrent()) {
        canceledOrStale = true;
      } else {
        this.reportFailure({ error, type: "save-failed", viewerDocumentId });
      }
    } finally {
      const currentState = this.documentState(viewerDocumentId);
      if (!isCurrentAutosaveAttempt(currentState, attempt)) return;
      const nextState = completeAutosaveAttempt(currentState, attempt, {
        canceledOrStale,
        savedCurrentAttempt,
      });
      this.commitDocumentState(viewerDocumentId, nextState);
      this.scheduleIfEligible(viewerDocumentId);
    }
  }

  private async exportAnnotatedPdf({
    attempt,
    autosaveHandle,
    isCurrent,
    viewerDocumentId,
  }: {
    attempt: AnnotationAutosaveAttempt;
    autosaveHandle: AnnotationAutosaveHandle;
    isCurrent: () => boolean;
    viewerDocumentId: string;
  }): Promise<File> {
    this.throwIfNotCurrent(isCurrent);
    await autosaveHandle.commitAnnotations(viewerDocumentId);
    this.throwIfNotCurrent(isCurrent);
    const buffer = await autosaveHandle.exportAnnotatedPdf(viewerDocumentId);
    this.throwIfNotCurrent(isCurrent);
    return new File(
      [new Blob([buffer], { type: "application/pdf" })],
      `${attempt.backendDocumentId}-annotated.pdf`,
      { type: "application/pdf" },
    );
  }

  private throwIfNotCurrent(isCurrent: () => boolean): void {
    if (!isCurrent()) throw new StaleAutosaveError();
  }
}
