import type {
  ChatThreadObservation,
  ChatThreadObservationStateSnapshot,
} from "./chat-thread-observation";
import type { ResumableChatStreamIdentity } from "./resumable-chat";

const MAX_RETAINED_STREAM_BYTES = 4 * 1024 * 1024;
const TERMINAL_RECORD = new TextEncoder().encode("data: [DONE]\n\n");

export type RetainedStreamConnection = "connected" | "reconnecting";

export type RetainedStreamScheduler = Readonly<{
  wait: (delayMs: number, signal: AbortSignal) => Promise<void>;
}>;

type RetainedStreamContinuationOptions = Readonly<{
  fetch: typeof globalThis.fetch;
  identity: ResumableChatStreamIdentity;
  observation: Readonly<{
    getSnapshot: () => ChatThreadObservationStateSnapshot;
    waitForObservation: (
      threadId: ResumableChatStreamIdentity["scope"]["threadId"],
      signal: AbortSignal,
    ) => Promise<ChatThreadObservation | null>;
  }>;
  onCapabilityRetired: () => void;
  onConnectionChange?: (connection: RetainedStreamConnection) => void;
  ownerSignal?: AbortSignal | null;
  reconnectDelayMs?: (attempt: number) => number;
  scheduler?: RetainedStreamScheduler;
}>;

const browserScheduler: RetainedStreamScheduler = {
  wait(delayMs, signal) {
    if (signal.aborted) return Promise.reject(signal.reason);
    return new Promise((resolve, reject) => {
      const timeout = globalThis.setTimeout(() => {
        signal.removeEventListener("abort", abort);
        resolve();
      }, delayMs);
      const abort = () => {
        globalThis.clearTimeout(timeout);
        reject(signal.reason);
      };
      signal.addEventListener("abort", abort, { once: true });
    });
  },
};

function defaultReconnectDelayMs(attempt: number): number {
  return Math.min(200 * 2 ** Math.min(attempt, 4), 3_200);
}

function streamUrl(identity: ResumableChatStreamIdentity): string {
  return `${identity.scope.apiUrl}/api/v1/chat/threads/${identity.scope.threadId}/streams/${encodeURIComponent(identity.streamId)}`;
}

function matchingTerminalByteCount(
  chunk: Uint8Array,
  matchedBytes: number,
): Readonly<{ matchedBytes: number; terminal: boolean }> {
  let nextMatched = matchedBytes;
  for (const byte of chunk) {
    if (byte === TERMINAL_RECORD[nextMatched]) {
      nextMatched += 1;
    } else {
      nextMatched = byte === TERMINAL_RECORD[0] ? 1 : 0;
    }
    if (nextMatched === TERMINAL_RECORD.length) {
      return { matchedBytes: nextMatched, terminal: true };
    }
  }
  return { matchedBytes: nextMatched, terminal: false };
}

type ActiveReader = Readonly<{
  reader: ReadableStreamDefaultReader<Uint8Array>;
  replay: boolean;
}>;

/**
 * Presents the initial response and byte-zero replay readers as one body to a
 * single AI SDK parser. Only raw delivered bytes and reconnect plumbing live
 * here; backend observation remains the lifecycle authority.
 */
export function continueRetainedStream(
  initial: ReadableStream<Uint8Array>,
  options: RetainedStreamContinuationOptions,
): ReadableStream<Uint8Array> {
  const owner = new AbortController();
  const scheduler = options.scheduler ?? browserScheduler;
  const reconnectDelayMs = options.reconnectDelayMs ?? defaultReconnectDelayMs;
  let active: ActiveReader | null = {
    reader: initial.getReader(),
    replay: false,
  };
  let attempt = 0;
  let deliveredBytes = 0;
  let matchedTerminalBytes = 0;
  let terminalDelivered = false;
  let cancelled = false;
  let pendingChunk: Uint8Array | null = null;

  const releaseActive = async (reason?: unknown) => {
    const current = active;
    active = null;
    if (!current) return;
    try {
      await current.reader.cancel(reason);
    } catch {
      // A failed network reader is already detached.
    }
    try {
      current.reader.releaseLock();
    } catch {
      // Cancellation may already have released the lock.
    }
  };
  const abortFromOwner = () => {
    const reason = options.ownerSignal?.reason;
    owner.abort(reason);
    void releaseActive(reason);
  };
  options.ownerSignal?.addEventListener("abort", abortFromOwner, {
    once: true,
  });
  if (options.ownerSignal?.aborted) abortFromOwner();

  const cleanup = () => {
    options.ownerSignal?.removeEventListener("abort", abortFromOwner);
  };

  const activity = async () => {
    return (
      options.observation.getSnapshot().observation ??
      (await options.observation.waitForObservation(
        options.identity.scope.threadId,
        owner.signal,
      ))
    );
  };

  const openReplay = async (): Promise<boolean> => {
    options.onConnectionChange?.("reconnecting");
    while (!owner.signal.aborted) {
      const latest = await activity();
      if (!latest || latest.activity === "idle") return false;
      try {
        const response = await options.fetch(streamUrl(options.identity), {
          headers: { Accept: "text/event-stream" },
          signal: owner.signal,
        });
        if (response.status === 204) {
          options.onCapabilityRetired();
          return false;
        }
        if (!response.ok || !response.body) {
          throw new Error(`Stream replay failed with ${response.status}.`);
        }

        let candidate: ReadableStreamDefaultReader<Uint8Array> | null =
          response.body.getReader();
        try {
          let remainingPrefix = deliveredBytes;
          while (remainingPrefix > 0) {
            const result = await candidate.read();
            if (result.done) {
              throw new Error(
                "Stream replay ended before the delivered prefix.",
              );
            }
            if (result.value.byteLength <= remainingPrefix) {
              remainingPrefix -= result.value.byteLength;
              continue;
            }
            pendingChunk = result.value.slice(remainingPrefix);
            remainingPrefix = 0;
          }
          active = { reader: candidate, replay: true };
          candidate = null;
          attempt = 0;
          options.onConnectionChange?.("connected");
          return true;
        } finally {
          if (candidate) {
            try {
              await candidate.cancel();
            } catch {
              // A failed replay candidate is already detached.
            }
            try {
              candidate.releaseLock();
            } catch {
              // Cancellation may already have released the lock.
            }
          }
        }
      } catch (error) {
        if (owner.signal.aborted) return false;
        void error;
        try {
          await scheduler.wait(reconnectDelayMs(attempt++), owner.signal);
        } catch {
          return false;
        }
      }
    }
    return false;
  };

  const nextChunk = async (): Promise<Uint8Array | null> => {
    while (!owner.signal.aborted) {
      if (pendingChunk) {
        const chunk = pendingChunk;
        pendingChunk = null;
        return chunk;
      }
      if (!active && !(await openReplay())) return null;
      if (pendingChunk) {
        const chunk = pendingChunk;
        pendingChunk = null;
        return chunk;
      }
      try {
        const result = await active!.reader.read();
        if (!result.done) return result.value;
      } catch (error) {
        void error;
      }
      await releaseActive();
      if (terminalDelivered) return null;
      const latest = await activity();
      if (!latest || latest.activity === "idle") return null;
    }
    return null;
  };

  return new ReadableStream<Uint8Array>(
    {
      async pull(controller) {
        try {
          const chunk = await nextChunk();
          if (cancelled) return;
          if (!chunk) {
            cleanup();
            controller.close();
            return;
          }
          if (deliveredBytes + chunk.byteLength > MAX_RETAINED_STREAM_BYTES) {
            throw new Error("Retained chat stream exceeded its byte bound.");
          }
          controller.enqueue(chunk);
          deliveredBytes += chunk.byteLength;
          const terminal = matchingTerminalByteCount(
            chunk,
            matchedTerminalBytes,
          );
          matchedTerminalBytes = terminal.matchedBytes;
          terminalDelivered ||= terminal.terminal;
        } catch (error) {
          if (!cancelled) {
            cleanup();
            controller.error(error);
          }
        }
      },
      async cancel(reason) {
        cancelled = true;
        owner.abort(reason);
        cleanup();
        await releaseActive(reason);
      },
    },
    { highWaterMark: 0 },
  );
}
