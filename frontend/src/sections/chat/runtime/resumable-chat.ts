import type { ResumableClientStorage } from "@assistant-ui/react-ai-sdk";

import type { CanonicalThreadId } from "@/lib/chat/canonical-thread-id";

const RESUMABLE_STORAGE_PREFIX = "math-reader:chat-stream";
const TERMINAL_UI_MESSAGE_TYPES = new Set(["finish", "error"]);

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

export function isTerminalUiMessageStreamEvent(
  chunk: Uint8Array,
  accumulator: string,
): boolean {
  if (!chunk.includes(10)) return false;
  if (!accumulator.includes("finish") && !accumulator.includes("error")) {
    return false;
  }
  let currentChunkLineFeeds = 0;
  for (const byte of chunk) {
    if (byte === 10) currentChunkLineFeeds += 1;
  }
  let firstCurrentLineFeed = accumulator.length;
  for (let index = 0; index < currentChunkLineFeeds; index += 1) {
    firstCurrentLineFeed = accumulator.lastIndexOf(
      "\n",
      firstCurrentLineFeed - 1,
    );
  }

  const separator = /\r?\n\r?\n/g;
  let recordStart = 0;
  for (const match of accumulator.matchAll(separator)) {
    const separatorText = match[0];
    const recordEnd = match.index;
    const completedAt = recordEnd + separatorText.length;
    const record = accumulator.slice(recordStart, recordEnd);
    recordStart = completedAt;
    if (
      completedAt <= firstCurrentLineFeed ||
      (!record.includes("finish") && !record.includes("error"))
    ) {
      continue;
    }

    const dataLines: string[] = [];
    for (const line of record.split(/\r?\n/)) {
      if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trimStart());
      }
    }
    if (dataLines.length === 0) continue;

    try {
      const event: unknown = JSON.parse(dataLines.join("\n"));
      if (
        typeof event === "object" &&
        event !== null &&
        "type" in event &&
        typeof event.type === "string" &&
        TERMINAL_UI_MESSAGE_TYPES.has(event.type)
      ) {
        return true;
      }
    } catch {
      // Malformed provider records are not terminal.
    }
  }
  return false;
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
