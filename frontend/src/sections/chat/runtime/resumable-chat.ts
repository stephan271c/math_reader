import type { ResumableClientStorage } from "@assistant-ui/react-ai-sdk";

import type { CanonicalThreadId } from "@/lib/chat/canonical-thread-id";

const RESUMABLE_STORAGE_PREFIX = "math-reader:chat-stream";
const TERMINAL_UI_MESSAGE_TYPES = new Set(["finish", "error"]);

export type ResumableChatScope = Readonly<{
  apiUrl: string;
  threadId: CanonicalThreadId;
}>;

export type CanonicalHydrationOutcome = "ready" | "failed";

export type CanonicalHydrationBarrier = Readonly<{
  release: (outcome: CanonicalHydrationOutcome) => void;
  wait: () => Promise<CanonicalHydrationOutcome>;
}>;

export type ThreadResumableStorage = ResumableClientStorage &
  Readonly<{
    armRefreshRecovery: () => void;
    beginStreamIdCapture: () => void;
    getActiveStreamId: () => string | null;
    hasRefreshRecoveryCandidate: () => boolean;
    settleStreamIdCapture: () => void;
    waitForActiveStreamId: (signal: AbortSignal) => Promise<string | null>;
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
  let refreshCandidate: string | null = null;
  let refreshRecoveryArmed = false;
  let streamIdCapturePending = false;
  const streamIdWaiters = new Set<(streamId: string | null) => void>();

  const settleStreamIdWaiters = (streamId: string | null) => {
    streamIdCapturePending = false;
    for (const resolve of streamIdWaiters) resolve(streamId);
    streamIdWaiters.clear();
  };

  const readCurrent = (): string | null => {
    const scope = getScope();
    if (!scope) return null;
    const key = resumableChatStorageKey(scope);
    const storage = sessionStorageOrNull();
    if (storage) {
      try {
        const stored = storage.getItem(key);
        if (stored !== null) {
          memoryByKey.set(key, stored);
          return stored;
        }
      } catch {
        // The mounted runtime still has its in-memory identity.
      }
    }
    return memoryByKey.get(key) ?? null;
  };

  return {
    armRefreshRecovery() {
      refreshCandidate = readCurrent();
      refreshRecoveryArmed = true;
    },
    beginStreamIdCapture() {
      streamIdCapturePending = true;
    },
    getActiveStreamId() {
      return readCurrent();
    },
    hasRefreshRecoveryCandidate() {
      return refreshCandidate !== null;
    },
    getStreamId() {
      return refreshRecoveryArmed ? refreshCandidate : readCurrent();
    },
    setStreamId(streamId) {
      const scope = getScope();
      if (!scope) {
        settleStreamIdWaiters(null);
        return;
      }
      const key = resumableChatStorageKey(scope);
      memoryByKey.set(key, streamId);
      settleStreamIdWaiters(streamId);
      const storage = sessionStorageOrNull();
      if (!storage) return;
      try {
        storage.setItem(key, streamId);
      } catch {
        // Refresh recovery is unavailable, but explicit Stop still uses memory.
      }
    },
    clear() {
      const scope = getScope();
      refreshCandidate = null;
      settleStreamIdWaiters(null);
      if (!scope) return;
      const key = resumableChatStorageKey(scope);
      memoryByKey.delete(key);
      const storage = sessionStorageOrNull();
      if (!storage) return;
      try {
        storage.removeItem(key);
      } catch {
        // The mounted runtime's in-memory identity is already cleared.
      }
    },
    settleStreamIdCapture() {
      settleStreamIdWaiters(null);
    },
    waitForActiveStreamId(signal) {
      const current = readCurrent();
      if (current || !streamIdCapturePending || signal.aborted) {
        return Promise.resolve(current);
      }
      return new Promise((resolve) => {
        const settle = (streamId: string | null) => {
          signal.removeEventListener("abort", handleAbort);
          streamIdWaiters.delete(settle);
          resolve(streamId);
        };
        const handleAbort = () => settle(null);
        streamIdWaiters.add(settle);
        signal.addEventListener("abort", handleAbort, { once: true });
      });
    },
  };
}

export function isTerminalUiMessageStreamEvent(
  _chunk: Uint8Array,
  accumulator: string,
): boolean {
  const records = accumulator.split(/\r?\n\r?\n/);
  records.pop();
  return records.some((record) => {
    const data = record
      .split(/\r?\n/)
      .filter((line) => line.startsWith("data:"))
      .map((line) => line.slice(5).trimStart())
      .join("\n");
    if (!data) return false;
    try {
      const event: unknown = JSON.parse(data);
      return (
        typeof event === "object" &&
        event !== null &&
        "type" in event &&
        typeof event.type === "string" &&
        TERMINAL_UI_MESSAGE_TYPES.has(event.type)
      );
    } catch {
      return false;
    }
  });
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
