import type { ResumableClientStorage } from "@assistant-ui/react-ai-sdk";

import type { CanonicalThreadId } from "@/lib/chat/canonical-thread-id";

const RESUMABLE_STORAGE_PREFIX = "math-reader:chat-stream";
const TERMINAL_UI_MESSAGE_STREAM_RECORD = "data: [DONE]\n\n";
const TERMINAL_UI_MESSAGE_STREAM_BYTES = new TextEncoder().encode(
  TERMINAL_UI_MESSAGE_STREAM_RECORD,
);

export type ResumableChatScope = Readonly<{
  apiUrl: string;
  threadId: CanonicalThreadId;
}>;

export type ResumableChatStreamIdentity = Readonly<{
  scope: ResumableChatScope;
  streamId: string;
}>;

export type CanonicalHydrationOutcome = "ready" | "failed";

export type CanonicalHydrationBarrier = Readonly<{
  release: (outcome: CanonicalHydrationOutcome) => void;
  wait: () => Promise<CanonicalHydrationOutcome>;
}>;

export type ThreadResumableStorage = ResumableClientStorage &
  Readonly<{
    armRefreshRecovery: () => void;
    beginStreamIdCapture: (scope: ResumableChatScope) => void;
    getActiveStream: () => ResumableChatStreamIdentity | null;
    getActiveStreamId: () => string | null;
    getSubmissionScope: () => ResumableChatScope | null;
    hasRefreshRecoveryCandidate: () => boolean;
    settleNaturalCompletion: (identity: ResumableChatStreamIdentity) => void;
    settleStreamIdCapture: () => void;
    waitForActiveStream: (
      signal: AbortSignal,
    ) => Promise<ResumableChatStreamIdentity | null>;
  }>;

type StreamStorageOwner = Readonly<{
  key: string;
  scope: ResumableChatScope;
}>;

type StreamCaptureState =
  | Readonly<{ state: "idle" }>
  | Readonly<{ state: "capturing"; owner: StreamStorageOwner }>
  | Readonly<{ state: "headerless"; owner: StreamStorageOwner }>
  | Readonly<{
      state: "active";
      owner: StreamStorageOwner;
      identity: ResumableChatStreamIdentity;
    }>;

function sessionStorageOrNull(): Storage | null {
  if (typeof window === "undefined") return null;
  try {
    return window.sessionStorage;
  } catch {
    return null;
  }
}

export function resumableChatStorageKey(scope: ResumableChatScope): string {
  const apiOrigin = new URL(scope.apiUrl).origin;
  return `${RESUMABLE_STORAGE_PREFIX}:${encodeURIComponent(apiOrigin)}:${scope.threadId}`;
}

export function createThreadResumableStorage(
  getScope: () => ResumableChatScope | null,
): ThreadResumableStorage {
  const memoryByKey = new Map<string, string>();
  let captureState: StreamCaptureState = { state: "idle" };
  let refreshCandidate: ResumableChatStreamIdentity | null = null;
  let refreshRecoveryArmed = false;
  const streamWaiters = new Set<
    (identity: ResumableChatStreamIdentity | null) => void
  >();

  const ownerForScope = (scope: ResumableChatScope): StreamStorageOwner => ({
    key: resumableChatStorageKey(scope),
    scope,
  });

  const settleStreamWaiters = (
    identity: ResumableChatStreamIdentity | null,
  ) => {
    for (const resolve of streamWaiters) resolve(identity);
    streamWaiters.clear();
  };

  const clearCapture = () => {
    const owner = captureState.state === "idle" ? null : captureState.owner;
    refreshCandidate = null;
    captureState = { state: "idle" };
    settleStreamWaiters(null);
    if (!owner) return;
    memoryByKey.delete(owner.key);
    const storage = sessionStorageOrNull();
    if (!storage) return;
    try {
      storage.removeItem(owner.key);
    } catch {
      // The mounted runtime's in-memory identity is already cleared.
    }
  };

  const readOwner = (
    owner: StreamStorageOwner,
  ): ResumableChatStreamIdentity | null => {
    let streamId: string | null = null;
    const storage = sessionStorageOrNull();
    if (storage) {
      try {
        streamId = storage.getItem(owner.key);
        if (streamId !== null) memoryByKey.set(owner.key, streamId);
      } catch {
        // The mounted runtime may still have this identity in memory.
      }
    }
    streamId ??= memoryByKey.get(owner.key) ?? null;
    return streamId ? { scope: owner.scope, streamId } : null;
  };

  const readCurrent = (): ResumableChatStreamIdentity | null => {
    if (captureState.state === "active") return captureState.identity;
    if (captureState.state !== "idle") return null;
    const scope = getScope();
    if (!scope) return null;
    const owner = ownerForScope(scope);
    const identity = readOwner(owner);
    if (identity) captureState = { state: "active", owner, identity };
    return identity;
  };

  return {
    armRefreshRecovery() {
      refreshCandidate = readCurrent();
      refreshRecoveryArmed = true;
    },
    beginStreamIdCapture(scope) {
      if (captureState.state !== "idle") {
        throw new Error("A resumable stream ID capture is already active.");
      }
      captureState = { state: "capturing", owner: ownerForScope(scope) };
    },
    getActiveStream() {
      return readCurrent();
    },
    getActiveStreamId() {
      return readCurrent()?.streamId ?? null;
    },
    getSubmissionScope() {
      return captureState.state === "idle" ? null : captureState.owner.scope;
    },
    hasRefreshRecoveryCandidate() {
      return refreshCandidate !== null;
    },
    getStreamId() {
      return (
        (refreshRecoveryArmed ? refreshCandidate : readCurrent())?.streamId ??
        null
      );
    },
    setStreamId(streamId) {
      if (captureState.state !== "capturing") {
        throw new Error(
          "Resumable stream ID arrived without a submission scope.",
        );
      }
      const owner = captureState.owner;
      const identity = { scope: owner.scope, streamId };
      captureState = { state: "active", owner, identity };
      memoryByKey.set(owner.key, streamId);
      settleStreamWaiters(identity);
      const storage = sessionStorageOrNull();
      if (!storage) return;
      try {
        storage.setItem(owner.key, streamId);
      } catch {
        // Refresh recovery is unavailable, but explicit Stop still uses memory.
      }
    },
    clear() {
      clearCapture();
    },
    settleNaturalCompletion(identity) {
      if (
        captureState.state !== "active" ||
        captureState.owner.key !== resumableChatStorageKey(identity.scope) ||
        captureState.identity.streamId !== identity.streamId ||
        captureState.identity.scope.apiUrl !== identity.scope.apiUrl ||
        captureState.identity.scope.threadId !== identity.scope.threadId
      ) {
        return;
      }
      clearCapture();
    },
    settleStreamIdCapture() {
      if (captureState.state === "capturing") {
        captureState = {
          state: "headerless",
          owner: captureState.owner,
        };
      }
      settleStreamWaiters(null);
    },
    waitForActiveStream(signal) {
      const current = readCurrent();
      if (current || captureState.state !== "capturing" || signal.aborted) {
        return Promise.resolve(current);
      }
      return new Promise((resolve) => {
        const settle = (identity: ResumableChatStreamIdentity | null) => {
          signal.removeEventListener("abort", handleAbort);
          streamWaiters.delete(settle);
          resolve(identity);
        };
        const handleAbort = () => settle(null);
        streamWaiters.add(settle);
        signal.addEventListener("abort", handleAbort, { once: true });
      });
    },
  };
}

export function observeTerminalUiMessageStream(
  source: ReadableStream<Uint8Array>,
  options: Readonly<{
    onObservationEnd?: () => void;
    onTerminal: () => void;
    signal?: AbortSignal | null;
  }>,
): ReadableStream<Uint8Array> {
  const reader = source.getReader();
  let consumerCancelled = false;
  let matchedBytes = 0;
  let naturalCompletionObserved = false;
  let readInFlight: Promise<ReadableStreamReadResult<Uint8Array>> | null = null;
  let readerReleased = false;
  let sourceCancellation: Promise<void> | null = null;

  const releaseReader = () => {
    if (readerReleased) return;
    readerReleased = true;
    options.signal?.removeEventListener("abort", handleOwnerAbort);
    reader.releaseLock();
    options.onObservationEnd?.();
  };

  const observe = (chunk: Uint8Array) => {
    if (naturalCompletionObserved) return;
    for (const byte of chunk) {
      if (byte === TERMINAL_UI_MESSAGE_STREAM_BYTES[matchedBytes]) {
        matchedBytes += 1;
      } else {
        matchedBytes = byte === TERMINAL_UI_MESSAGE_STREAM_BYTES[0] ? 1 : 0;
      }
      if (matchedBytes === TERMINAL_UI_MESSAGE_STREAM_BYTES.length) {
        naturalCompletionObserved = true;
        options.onTerminal();
        return;
      }
    }
  };

  const readNext = (): Promise<ReadableStreamReadResult<Uint8Array>> => {
    if (readInFlight) return readInFlight;
    const current = reader.read().then(
      (result) => {
        readInFlight = null;
        if (result.done) releaseReader();
        else observe(result.value);
        return result;
      },
      (error: unknown) => {
        readInFlight = null;
        releaseReader();
        throw error;
      },
    );
    readInFlight = current;
    return current;
  };

  const cancelSource = (reason?: unknown): Promise<void> => {
    if (sourceCancellation) return sourceCancellation;
    if (readerReleased) return Promise.resolve();
    sourceCancellation = reader
      .cancel(reason)
      .catch(() => {
        // Cancellation only releases this disposable HTTP response reader.
      })
      .finally(releaseReader);
    return sourceCancellation;
  };

  function handleOwnerAbort() {
    void cancelSource(options.signal?.reason);
  }

  options.signal?.addEventListener("abort", handleOwnerAbort, { once: true });
  if (options.signal?.aborted) handleOwnerAbort();

  const drainForTerminal = async () => {
    try {
      while (!naturalCompletionObserved) {
        if ((await readNext()).done) return;
      }
      await cancelSource();
    } catch {
      // EOF and transport failure without [DONE] are not natural completion.
    }
  };

  return new ReadableStream<Uint8Array>(
    {
      async pull(controller) {
        try {
          const result = await readNext();
          if (consumerCancelled) return;
          if (result.done) {
            controller.close();
            return;
          }
          controller.enqueue(result.value);
          if (naturalCompletionObserved) {
            controller.close();
            await cancelSource();
          }
        } catch (error) {
          if (!consumerCancelled) controller.error(error);
        }
      },
      cancel(reason) {
        consumerCancelled = true;
        const isParserError =
          reason instanceof Error && reason.name !== "AbortError";
        return !options.signal?.aborted && isParserError
          ? drainForTerminal()
          : cancelSource(reason);
      },
    },
    // Prevent an unlocked response body from reaching [DONE] before the
    // transport has captured its response-header stream identity.
    { highWaterMark: 0 },
  );
}

export function createCanonicalHydrationBarrier(): CanonicalHydrationBarrier {
  let settled = false;
  let releasePromise!: (outcome: CanonicalHydrationOutcome) => void;
  const promise = new Promise<CanonicalHydrationOutcome>((resolve) => {
    releasePromise = resolve;
  });
  return {
    release(outcome) {
      if (settled) return;
      settled = true;
      releasePromise(outcome);
    },
    wait: () => promise,
  };
}
