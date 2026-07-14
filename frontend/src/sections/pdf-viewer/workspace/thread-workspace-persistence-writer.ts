import type {
  ChatThreadWorkspaceStateUpdateForApi,
  UpdateChatThreadWorkspaceStateResponseForApi,
} from "@/lib/api/chat";
import {
  cloneThreadWorkspacePayload,
  threadWorkspacePayloadSignature,
} from "@/lib/workspace/thread-state";

export const THREAD_WORKSPACE_PATCH_DEBOUNCE_MS = 400;

export type ThreadWorkspacePersistenceScope = Readonly<{
  apiUrl: string;
  hydrationScopeKey: string;
  projectId: string;
  threadId: string;
}>;

export type ThreadWorkspacePatchErrorResolution = Readonly<{
  disableThreadPatchForScope?: boolean;
  recoverable: boolean;
}>;

export type ThreadWorkspaceOrdinaryFailure = Readonly<{
  error: unknown;
  payload: ChatThreadWorkspaceStateUpdateForApi;
  scope: ThreadWorkspacePersistenceScope;
  type: "ordinary";
}>;

export type ThreadWorkspacePersistenceClock = Readonly<{
  cancel: (timer: number) => void;
  schedule: (callback: () => void, delayMs: number) => number;
}>;

export type ThreadWorkspacePersistencePorts = Readonly<{
  clock: ThreadWorkspacePersistenceClock;
  installCache: (input: {
    scope: ThreadWorkspacePersistenceScope;
    workspaceState: UpdateChatThreadWorkspaceStateResponseForApi;
  }) => void;
  logError: (message: string, error: unknown) => void;
  patch: (input: {
    payload: ChatThreadWorkspaceStateUpdateForApi;
    scope: ThreadWorkspacePersistenceScope;
    signal: AbortSignal;
  }) => Promise<UpdateChatThreadWorkspaceStateResponseForApi>;
  reportOrdinaryFailure: (failure: ThreadWorkspaceOrdinaryFailure) => void;
  resolveRecoverableError: (input: {
    error: unknown;
    isCurrent: () => boolean;
    payload: ChatThreadWorkspaceStateUpdateForApi;
    scope: ThreadWorkspacePersistenceScope;
  }) =>
    | Promise<ThreadWorkspacePatchErrorResolution>
    | ThreadWorkspacePatchErrorResolution;
}>;

type OfferedPayload = Readonly<{
  payload: ChatThreadWorkspaceStateUpdateForApi;
  signature: string;
}>;

type FailureSuppression = Readonly<{
  classification: "ordinary" | "recoverable";
  signature: string;
}>;

type ActiveAttempt = Readonly<{
  controller: AbortController;
  offered: OfferedPayload;
  scope: ThreadWorkspacePersistenceScope;
}>;

function sameScope(
  left: ThreadWorkspacePersistenceScope,
  right: ThreadWorkspacePersistenceScope,
): boolean {
  return (
    left.apiUrl === right.apiUrl &&
    left.projectId === right.projectId &&
    left.threadId === right.threadId &&
    left.hydrationScopeKey === right.hydrationScopeKey
  );
}

function cloneScope(
  scope: ThreadWorkspacePersistenceScope,
): ThreadWorkspacePersistenceScope {
  return { ...scope };
}

function offeredPayload(
  payload: ChatThreadWorkspaceStateUpdateForApi,
): OfferedPayload {
  const clonedPayload = cloneThreadWorkspacePayload(payload);
  return {
    payload: clonedPayload,
    signature: threadWorkspacePayloadSignature(clonedPayload),
  };
}

export class ThreadWorkspacePersistenceWriter {
  private activeAttempt: ActiveAttempt | null = null;
  private debounceTimer: number | null = null;
  private disabledForScope = false;
  private disposed = false;
  private lastOfferedPayload: OfferedPayload | null = null;
  private lastSentSignature: string | null = null;
  private latestQueuedPayload: OfferedPayload | null = null;
  private ports: ThreadWorkspacePersistencePorts;
  private scope: ThreadWorkspacePersistenceScope | null = null;
  private suppressedFailure: FailureSuppression | null = null;

  constructor(ports: ThreadWorkspacePersistencePorts) {
    this.ports = ports;
  }

  readonly updatePorts = (ports: ThreadWorkspacePersistencePorts): void => {
    this.ports = ports;
  };

  readonly reactivate = (): void => {
    if (!this.disposed) return;
    this.disposed = false;
  };

  readonly setScope = (
    scope: ThreadWorkspacePersistenceScope | null,
    seededPayload?: ChatThreadWorkspaceStateUpdateForApi,
  ): void => {
    if (this.disposed) return;
    if (scope && this.scope && sameScope(scope, this.scope)) {
      if (
        seededPayload &&
        !this.activeAttempt &&
        this.debounceTimer === null &&
        !this.lastOfferedPayload &&
        !this.lastSentSignature &&
        !this.suppressedFailure
      ) {
        this.lastSentSignature = threadWorkspacePayloadSignature(seededPayload);
      }
      return;
    }
    if (!scope && !this.scope) return;

    const retiredAttempt = this.activeAttempt;
    this.clearDebounce();
    this.activeAttempt = null;
    this.latestQueuedPayload = null;
    this.lastOfferedPayload = null;
    this.lastSentSignature = null;
    this.suppressedFailure = null;
    this.disabledForScope = false;
    this.scope = scope ? cloneScope(scope) : null;
    if (this.scope && seededPayload) {
      this.lastSentSignature = threadWorkspacePayloadSignature(seededPayload);
    }

    retiredAttempt?.controller.abort();
  };

  readonly offerPayload = (
    payload: ChatThreadWorkspaceStateUpdateForApi,
  ): void => {
    if (this.disposed || !this.scope || this.disabledForScope) return;

    const offered = offeredPayload(payload);
    if (
      this.suppressedFailure &&
      this.suppressedFailure.signature !== offered.signature
    ) {
      this.suppressedFailure = null;
    }
    this.lastOfferedPayload = offered;

    const activeAttempt = this.activeAttempt;
    if (activeAttempt) {
      if (activeAttempt.offered.signature === offered.signature) {
        this.latestQueuedPayload = null;
      } else if (this.latestQueuedPayload?.signature !== offered.signature) {
        this.latestQueuedPayload = offered;
      }
      return;
    }

    if (this.debounceTimer !== null) {
      if (this.latestQueuedPayload?.signature === offered.signature) return;
      this.clearDebounce();
    }
    if (!this.isEligibleWhileIdle(offered.signature)) return;
    this.schedule(offered);
  };

  readonly dispose = (): void => {
    if (this.disposed) return;
    const retiredAttempt = this.activeAttempt;
    this.disposed = true;
    this.clearDebounce();
    this.activeAttempt = null;
    this.latestQueuedPayload = null;
    this.lastOfferedPayload = null;
    this.lastSentSignature = null;
    this.suppressedFailure = null;
    this.disabledForScope = false;
    this.scope = null;
    retiredAttempt?.controller.abort();
  };

  private clearDebounce(): void {
    if (this.debounceTimer !== null) {
      this.ports.clock.cancel(this.debounceTimer);
    }
    this.debounceTimer = null;
    if (!this.activeAttempt) this.latestQueuedPayload = null;
  }

  private isEligibleWhileIdle(signature: string): boolean {
    return (
      !this.disabledForScope &&
      signature !== this.lastSentSignature &&
      signature !== this.suppressedFailure?.signature
    );
  }

  private schedule(offered: OfferedPayload): void {
    if (!this.scope || !this.isEligibleWhileIdle(offered.signature)) return;
    this.latestQueuedPayload = offered;
    const admittedScope = this.scope;
    const timer = this.ports.clock.schedule(() => {
      if (
        this.disposed ||
        this.scope !== admittedScope ||
        this.debounceTimer !== timer ||
        this.latestQueuedPayload !== offered
      ) {
        return;
      }
      this.debounceTimer = null;
      this.latestQueuedPayload = null;
      this.startAttempt(admittedScope, offered);
    }, THREAD_WORKSPACE_PATCH_DEBOUNCE_MS);
    this.debounceTimer = timer;
  }

  private startAttempt(
    scope: ThreadWorkspacePersistenceScope,
    offered: OfferedPayload,
  ): void {
    if (
      this.disposed ||
      this.scope !== scope ||
      this.activeAttempt ||
      !this.isEligibleWhileIdle(offered.signature)
    ) {
      return;
    }

    const attempt: ActiveAttempt = {
      controller: new AbortController(),
      offered,
      scope,
    };
    this.activeAttempt = attempt;
    void this.runAttempt(attempt);
  }

  private isCurrent(attempt: ActiveAttempt): boolean {
    return (
      !this.disposed &&
      this.scope === attempt.scope &&
      this.activeAttempt === attempt &&
      !attempt.controller.signal.aborted
    );
  }

  private async runAttempt(attempt: ActiveAttempt): Promise<void> {
    try {
      const workspaceState = await this.ports.patch({
        payload: attempt.offered.payload,
        scope: attempt.scope,
        signal: attempt.controller.signal,
      });
      if (!this.isCurrent(attempt)) return;
      try {
        this.ports.installCache({ scope: attempt.scope, workspaceState });
      } catch (error) {
        this.ports.logError(
          "Failed to install thread workspace cache state",
          error,
        );
      }
      if (!this.isCurrent(attempt)) return;
      this.lastSentSignature = attempt.offered.signature;
      this.suppressedFailure = null;
    } catch (error) {
      if (!this.isCurrent(attempt)) return;
      await this.settleFailure(attempt, error);
    } finally {
      this.finishAttempt(attempt);
    }
  }

  private async settleFailure(
    attempt: ActiveAttempt,
    error: unknown,
  ): Promise<void> {
    let resolution: ThreadWorkspacePatchErrorResolution;
    try {
      resolution = await this.ports.resolveRecoverableError({
        error,
        isCurrent: () => this.isCurrent(attempt),
        payload: attempt.offered.payload,
        scope: attempt.scope,
      });
    } catch (resolutionError) {
      if (!this.isCurrent(attempt)) return;
      this.ports.logError(
        "Failed to reconcile rejected thread workspace",
        resolutionError,
      );
      resolution = { recoverable: false };
    }
    if (!this.isCurrent(attempt)) return;

    if (resolution.recoverable) {
      this.suppressedFailure = {
        classification: "recoverable",
        signature: attempt.offered.signature,
      };
      if (resolution.disableThreadPatchForScope) {
        this.disabledForScope = true;
      }
      return;
    }

    this.suppressedFailure = {
      classification: "ordinary",
      signature: attempt.offered.signature,
    };
    try {
      this.ports.reportOrdinaryFailure({
        error,
        payload: attempt.offered.payload,
        scope: attempt.scope,
        type: "ordinary",
      });
    } catch (reportError) {
      this.ports.logError(
        "Failed to report thread workspace persistence failure",
        reportError,
      );
    }
  }

  private finishAttempt(attempt: ActiveAttempt): void {
    if (this.activeAttempt !== attempt) return;
    this.activeAttempt = null;
    const queued = this.latestQueuedPayload;
    this.latestQueuedPayload = null;
    if (
      !queued ||
      this.disposed ||
      this.scope !== attempt.scope ||
      !this.isEligibleWhileIdle(queued.signature)
    ) {
      return;
    }
    this.schedule(queued);
  }
}
