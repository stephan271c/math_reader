import type {
  ChatThreadObservation,
  ChatThreadObservationStateSnapshot,
} from "./chat-thread-observation";
import type { ResumableChatStreamIdentity } from "./resumable-chat";

const MAX_RETAINED_STREAM_BYTES = 4 * 1024 * 1024;
const TERMINAL_RECORDS = [
  new TextEncoder().encode("data: [DONE]\n\n"),
  new TextEncoder().encode("data: [DONE]\r\n\r\n"),
] as const;

export type RetainedStreamConnection = "connected" | "reconnecting";

export type RetainedStreamScheduler = Readonly<{
  wait: (delayMs: number, signal: AbortSignal) => Promise<void>;
}>;

type RetainedStreamContinuationOptions = Readonly<{
  apiUrl: string;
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
      // Background reconnect waits must not keep a finished Node test process
      // alive; unref under Node. Browser timers return a number and are unaffected.
      (timeout as { unref?: () => void } | undefined)?.unref?.();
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

function streamUrl(
  apiUrl: string,
  identity: ResumableChatStreamIdentity,
  cursor: number,
): string {
  return `${apiUrl}/api/v1/chat/threads/${identity.scope.threadId}/streams/${encodeURIComponent(identity.streamId)}?cursor=${cursor}`;
}

function matchingTerminalByteCount(
  chunk: Uint8Array,
  matchedBytes: readonly [number, number],
): Readonly<{
  matchedBytes: readonly [number, number];
  terminal: boolean;
}> {
  const nextMatched = [...matchedBytes] as [number, number];
  for (const byte of chunk) {
    for (const [index, terminalRecord] of TERMINAL_RECORDS.entries()) {
      const matched = nextMatched[index]!;
      nextMatched[index] =
        byte === terminalRecord[matched]
          ? matched + 1
          : byte === terminalRecord[0]
            ? 1
            : 0;
      if (nextMatched[index] === terminalRecord.length) {
        return { matchedBytes: nextMatched, terminal: true };
      }
    }
  }
  return { matchedBytes: nextMatched, terminal: false };
}

class RetainedStreamContinuationRejected extends Error {}
class RetainedStreamByteBoundExceeded extends Error {}

function appendBytes(
  left: Uint8Array<ArrayBufferLike>,
  right: Uint8Array<ArrayBufferLike>,
): Uint8Array<ArrayBuffer> {
  const joined = new Uint8Array(left.byteLength + right.byteLength);
  joined.set(left);
  joined.set(right, left.byteLength);
  return joined;
}

function lastSseRecordBoundary(bytes: Uint8Array): number {
  let boundary = 0;
  for (let index = 1; index < bytes.byteLength; index += 1) {
    if (bytes[index - 1] === 10 && bytes[index] === 10) {
      boundary = index + 1;
      continue;
    }
    if (
      index >= 3 &&
      bytes[index - 3] === 13 &&
      bytes[index - 2] === 10 &&
      bytes[index - 1] === 13 &&
      bytes[index] === 10
    ) {
      boundary = index + 1;
    }
  }
  return boundary;
}

/**
 * Presents the initial response and cursor-resumed readers as one body to a
 * single AI SDK parser. The confirmed byte cursor advances only after a chunk
 * is accepted by that body; backend observation remains lifecycle authority.
 */
export function continueRetainedStream(
  initial: ReadableStream<Uint8Array>,
  options: RetainedStreamContinuationOptions,
): ReadableStream<Uint8Array> {
  const owner = new AbortController();
  const scheduler = options.scheduler ?? browserScheduler;
  const reconnectDelayMs = options.reconnectDelayMs ?? defaultReconnectDelayMs;
  let active: ReadableStreamDefaultReader<Uint8Array> | null =
    initial.getReader();
  let attempt = 0;
  let confirmedCursor = 0;
  let matchedTerminalBytes: readonly [number, number] = [0, 0];
  let terminalDelivered = false;
  let cancelled = false;
  let unconfirmedBytes = new Uint8Array();

  const releaseActive = async (reason?: unknown) => {
    const current = active;
    active = null;
    if (!current) return;
    try {
      await current.cancel(reason);
    } catch {
      // A failed network reader is already detached.
    }
    try {
      current.releaseLock();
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

  const openContinuation = async (): Promise<boolean> => {
    options.onConnectionChange?.("reconnecting");
    while (!owner.signal.aborted) {
      const latest = await activity();
      if (!latest || latest.activity === "idle") return false;
      try {
        const response = await options.fetch(
          streamUrl(options.apiUrl, options.identity, confirmedCursor),
          {
            headers: { Accept: "text/event-stream" },
            signal: owner.signal,
          },
        );
        if (response.status === 204) {
          options.onCapabilityRetired();
          return false;
        }
        if (response.status >= 400 && response.status < 500) {
          throw new RetainedStreamContinuationRejected(
            `Stream continuation was rejected with ${response.status}.`,
          );
        }
        if (!response.ok || !response.body) {
          throw new Error(
            `Stream continuation failed with ${response.status}.`,
          );
        }
        active = response.body.getReader();
        attempt = 0;
        options.onConnectionChange?.("connected");
        return true;
      } catch (error) {
        if (owner.signal.aborted) return false;
        if (error instanceof RetainedStreamContinuationRejected) throw error;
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
      if (!active && !(await openContinuation())) return null;
      try {
        const result = await active!.read();
        if (!result.done) {
          unconfirmedBytes = appendBytes(unconfirmedBytes, result.value);
          if (
            confirmedCursor + unconfirmedBytes.byteLength >
            MAX_RETAINED_STREAM_BYTES
          ) {
            throw new RetainedStreamByteBoundExceeded(
              "Retained chat stream exceeded its byte bound.",
            );
          }
          const boundary = lastSseRecordBoundary(unconfirmedBytes);
          if (boundary === 0) continue;
          const confirmed = unconfirmedBytes.slice(0, boundary);
          unconfirmedBytes = unconfirmedBytes.slice(boundary);
          return confirmed;
        }
      } catch (error) {
        if (error instanceof RetainedStreamByteBoundExceeded) throw error;
      }
      // A partial record was never exposed to the parser, so the next reader
      // safely requests the last complete-record cursor and replaces it.
      unconfirmedBytes = new Uint8Array();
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
          if (confirmedCursor + chunk.byteLength > MAX_RETAINED_STREAM_BYTES) {
            throw new RetainedStreamByteBoundExceeded(
              "Retained chat stream exceeded its byte bound.",
            );
          }
          controller.enqueue(chunk);
          confirmedCursor += chunk.byteLength;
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
