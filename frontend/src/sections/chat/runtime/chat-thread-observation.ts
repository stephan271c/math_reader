import type { CanonicalThreadId } from "@/lib/chat/canonical-thread-id";

export type ChatThreadActivity = "idle" | "running";

export type ChatThreadObservation = Readonly<{
  activity: ChatThreadActivity;
  canonicalRevision: number;
  threadId: CanonicalThreadId;
}>;

export type ObservationConnection = "connected" | "reconnecting";

export type ChatThreadObservationStateSnapshot = Readonly<{
  connection: ObservationConnection;
  observation: ChatThreadObservation | null;
  sequence: number;
}>;

export type ObservationScheduler = Readonly<{
  schedule: (callback: () => void, delayMs: number) => () => void;
}>;

type ObservationScope = Readonly<{
  threadId: CanonicalThreadId;
}>;

type ObservationStateOptions = Readonly<{
  fetch?: typeof globalThis.fetch;
  reconnectDelayMs?: (attempt: number) => number;
  scheduler?: ObservationScheduler;
}>;

const browserScheduler: ObservationScheduler = {
  schedule(callback, delayMs) {
    const timeout = globalThis.setTimeout(callback, delayMs);
    // Node test runners only exit once the event loop drains. These reconnect
    // timers are fire-and-forget background work that must not keep a finished
    // process alive; unref them when running under Node. Browser timers return
    // a number and are unaffected.
    (timeout as { unref?: () => void } | undefined)?.unref?.();
    return () => globalThis.clearTimeout(timeout);
  },
};

const DEFAULT_SNAPSHOT: ChatThreadObservationStateSnapshot = {
  connection: "reconnecting",
  observation: null,
  sequence: 0,
};

function defaultReconnectDelayMs(attempt: number): number {
  return Math.min(250 * 2 ** Math.min(attempt, 4), 4_000);
}

function sameScope(left: ObservationScope, right: ObservationScope): boolean {
  return left.threadId === right.threadId;
}

function parseObservation(
  value: unknown,
  expectedThreadId: CanonicalThreadId,
): ChatThreadObservation {
  if (!value || typeof value !== "object") {
    throw new Error("Chat observation is not an object.");
  }
  const record = value as Record<string, unknown>;
  const revision = record.canonical_revision;
  const activity = record.activity;
  if (
    !Number.isSafeInteger(revision) ||
    (revision as number) < 0 ||
    (activity !== "idle" && activity !== "running")
  ) {
    throw new Error("Chat observation did not match the selected thread.");
  }
  return {
    activity,
    canonicalRevision: revision as number,
    threadId: expectedThreadId,
  };
}

function observationEvents(
  source: ReadableStream<Uint8Array>,
  signal: AbortSignal,
): AsyncIterable<unknown> {
  const reader = source.getReader();
  const decoder = new TextDecoder();
  return {
    async *[Symbol.asyncIterator]() {
      let buffer = "";
      const abort = () => void reader.cancel(signal.reason);
      signal.addEventListener("abort", abort, { once: true });
      try {
        while (!signal.aborted) {
          const result = await reader.read();
          if (result.done) break;
          buffer += decoder.decode(result.value, { stream: true });
          let boundary = buffer.indexOf("\n\n");
          while (boundary >= 0) {
            const event = buffer.slice(0, boundary).replaceAll("\r\n", "\n");
            buffer = buffer.slice(boundary + 2);
            const data = event
              .split("\n")
              .filter((line) => line.startsWith("data:"))
              .map((line) => line.slice(5).trimStart())
              .join("\n");
            if (data) yield JSON.parse(data) as unknown;
            boundary = buffer.indexOf("\n\n");
          }
        }
      } finally {
        signal.removeEventListener("abort", abort);
        try {
          reader.releaseLock();
        } catch {
          // An aborted reader may already have released its lock.
        }
      }
    },
  };
}

/**
 * Disposable current-state subscriber for one canonical thread. It keeps only
 * the latest replacement snapshot and connection presentation; no run history
 * or durable event cursor exists in the browser.
 */
export class ChatThreadObservationState {
  readonly #apiUrl: string;
  readonly #fetch: typeof globalThis.fetch;
  readonly #acceptedObservationListeners = new Set<
    (observation: ChatThreadObservation) => void
  >();
  readonly #listeners = new Set<() => void>();
  readonly #reconnectDelayMs: (attempt: number) => number;
  readonly #scheduler: ObservationScheduler;
  #cancelScheduledReconnect: (() => void) | null = null;
  #controller: AbortController | null = null;
  #disposed = false;
  #reconnectAttempt = 0;
  #scope: ObservationScope | null = null;
  #snapshot = DEFAULT_SNAPSHOT;
  #newestCanonicalRevision = -1;
  #submissionNeedsFreshSnapshot = false;

  constructor(apiUrl: string, options: ObservationStateOptions = {}) {
    this.#apiUrl = apiUrl;
    this.#fetch =
      options.fetch ?? ((input, init) => globalThis.fetch(input, init));
    this.#reconnectDelayMs =
      options.reconnectDelayMs ?? defaultReconnectDelayMs;
    this.#scheduler = options.scheduler ?? browserScheduler;
  }

  readonly getSnapshot = (): ChatThreadObservationStateSnapshot =>
    this.#snapshot;

  readonly subscribe = (listener: () => void): (() => void) => {
    this.#listeners.add(listener);
    return () => this.#listeners.delete(listener);
  };

  readonly subscribeAcceptedObservations = (
    listener: (observation: ChatThreadObservation) => void,
  ): (() => void) => {
    this.#acceptedObservationListeners.add(listener);
    return () => this.#acceptedObservationListeners.delete(listener);
  };

  connect(scope: ObservationScope): void {
    if (this.#scope && sameScope(this.#scope, scope) && !this.#disposed) return;
    this.disconnect();
    this.#disposed = false;
    this.#scope = scope;
    this.#replacePresentation({
      connection: "reconnecting",
      observation: null,
    });
    this.#open();
  }

  disconnect(): void {
    this.#disposed = true;
    this.#controller?.abort();
    this.#controller = null;
    this.#cancelScheduledReconnect?.();
    this.#cancelScheduledReconnect = null;
    this.#scope = null;
    this.#reconnectAttempt = 0;
    this.#newestCanonicalRevision = -1;
    this.#submissionNeedsFreshSnapshot = false;
  }

  markSubmissionStarted(threadId: CanonicalThreadId): void {
    if (this.#scope?.threadId !== threadId) return;
    this.#submissionNeedsFreshSnapshot = true;
    // The already-delivered snapshot predates this request. Hide only that
    // value. Freshness comes from receiving the next complete backend sample,
    // not predicting its revision at submission time; that sample remains
    // authoritative even when it is idle at the same canonical revision.
    this.#replacePresentation({
      connection: this.#snapshot.connection,
      observation: null,
    });
  }

  newestCanonicalRevision(threadId: CanonicalThreadId): number {
    return this.#scope?.threadId === threadId
      ? this.#newestCanonicalRevision
      : -1;
  }

  async waitForObservation(
    threadId: CanonicalThreadId,
    signal: AbortSignal,
  ): Promise<ChatThreadObservation | null> {
    const current = this.#snapshot.observation;
    if (current?.threadId === threadId) return current;
    if (this.#scope?.threadId !== threadId || signal.aborted) return null;
    return new Promise((resolve) => {
      const settle = () => {
        const next = this.#snapshot.observation;
        if (!next || next.threadId !== threadId) return;
        cleanup();
        resolve(next);
      };
      const abort = () => {
        cleanup();
        resolve(null);
      };
      const cleanup = () => {
        this.#listeners.delete(settle);
        signal.removeEventListener("abort", abort);
      };
      this.#listeners.add(settle);
      signal.addEventListener("abort", abort, { once: true });
      settle();
    });
  }

  #emit(): void {
    for (const listener of this.#listeners) listener();
  }

  #replacePresentation(
    value: Omit<ChatThreadObservationStateSnapshot, "sequence">,
  ): void {
    const previous = this.#snapshot;
    if (
      previous.connection === value.connection &&
      previous.observation?.activity === value.observation?.activity &&
      previous.observation?.canonicalRevision ===
        value.observation?.canonicalRevision &&
      previous.observation?.threadId === value.observation?.threadId
    ) {
      return;
    }
    this.#snapshot = {
      ...value,
      sequence: previous.sequence,
    };
    this.#emit();
  }

  #replaceObservation(observation: ChatThreadObservation): void {
    const previous = this.#snapshot;
    if (
      !this.#submissionNeedsFreshSnapshot &&
      previous.observation?.activity === observation.activity &&
      previous.observation.canonicalRevision ===
        observation.canonicalRevision &&
      previous.observation.threadId === observation.threadId
    ) {
      this.#replacePresentation({
        connection: "connected",
        observation: previous.observation,
      });
      return;
    }
    this.#submissionNeedsFreshSnapshot = false;
    this.#snapshot = {
      connection: "connected",
      observation,
      sequence: previous.sequence + 1,
    };
    this.#emit();
  }

  #accept(observation: ChatThreadObservation): void {
    if (observation.canonicalRevision < this.#newestCanonicalRevision) {
      return;
    }
    this.#newestCanonicalRevision = observation.canonicalRevision;
    this.#replaceObservation(observation);
    for (const listener of this.#acceptedObservationListeners) {
      listener(observation);
    }
  }

  #open(): void {
    const scope = this.#scope;
    if (!scope || this.#disposed) return;
    const controller = new AbortController();
    this.#controller = controller;
    void this.#read(scope, controller).finally(() => {
      if (this.#controller === controller) this.#controller = null;
      if (this.#disposed || this.#scope !== scope) return;
      this.#replacePresentation({
        connection: "reconnecting",
        observation: this.#snapshot.observation,
      });
      const delay = this.#reconnectDelayMs(this.#reconnectAttempt++);
      this.#cancelScheduledReconnect = this.#scheduler.schedule(() => {
        this.#cancelScheduledReconnect = null;
        this.#open();
      }, delay);
    });
  }

  async #read(
    scope: ObservationScope,
    controller: AbortController,
  ): Promise<void> {
    try {
      const response = await this.#fetch(
        `${this.#apiUrl}/api/v1/chat/threads/${scope.threadId}/observation`,
        {
          headers: { Accept: "text/event-stream" },
          signal: controller.signal,
        },
      );
      if (!response.ok || !response.body) {
        throw new Error(`Chat observation failed with ${response.status}.`);
      }
      this.#reconnectAttempt = 0;
      for await (const value of observationEvents(
        response.body,
        controller.signal,
      )) {
        this.#accept(parseObservation(value, scope.threadId));
      }
    } catch (error) {
      if (!controller.signal.aborted) {
        // Reconnection is presentation-only. The last complete current-state
        // snapshot remains authoritative until its replacement arrives.
        void error;
      }
    }
  }
}
