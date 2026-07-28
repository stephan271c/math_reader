import type { ResumableClientStorage } from "@assistant-ui/react-ai-sdk";

import type { CanonicalThreadId } from "@/lib/chat/canonical-thread-id";

const RESUMABLE_STORAGE_PREFIX = "math-reader:chat-stream";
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
    armMountResume: () => void;
    beginStreamIdCapture: (scope: ResumableChatScope) => void;
    getActiveStream: () => ResumableChatStreamIdentity | null;
    getActiveStreamId: () => string | null;
    getSubmissionScope: () => ResumableChatScope | null;
  }>;

type StreamStorageOwner = Readonly<{
  key: string;
  scope: ResumableChatScope;
}>;

type StreamCaptureState =
  | Readonly<{ state: "idle" }>
  | Readonly<{ state: "capturing"; owner: StreamStorageOwner }>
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
  let mountResumeArmed = false;
  let mountResumeCandidate: ResumableChatStreamIdentity | null = null;

  const ownerForScope = (scope: ResumableChatScope): StreamStorageOwner => ({
    key: resumableChatStorageKey(scope),
    scope,
  });

  const clearCapture = () => {
    const owner = captureState.state === "idle" ? null : captureState.owner;
    mountResumeCandidate = null;
    captureState = { state: "idle" };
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
    armMountResume() {
      mountResumeCandidate = readCurrent();
      mountResumeArmed = true;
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
    getStreamId() {
      return (
        (mountResumeArmed ? mountResumeCandidate : readCurrent())?.streamId ??
        null
      );
    },
    setStreamId(streamId) {
      if (
        captureState.state === "active" &&
        captureState.identity.streamId === streamId
      ) {
        return;
      }
      if (captureState.state !== "capturing") {
        throw new Error(
          "Resumable stream ID arrived without a submission scope.",
        );
      }
      const owner = captureState.owner;
      const identity = { scope: owner.scope, streamId };
      captureState = { state: "active", owner, identity };
      memoryByKey.set(owner.key, streamId);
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
  };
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
