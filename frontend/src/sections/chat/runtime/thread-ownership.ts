import type { ThreadWorkspacePayload } from "@/lib/workspace/thread-state";
import type { CanonicalThreadId } from "@/lib/chat/canonical-thread-id";

export type ThreadRouteOwner = Readonly<{
  apiUrl: string;
  projectId: string;
}>;

export type ThreadNavigationIntent = Readonly<{
  generation: number;
  visibleThreadId: CanonicalThreadId | null;
}>;

export type ThreadInitialization = Readonly<{
  candidateRemoteId: CanonicalThreadId;
  navigationIntent: ThreadNavigationIntent;
  state: "initializing";
  title: string;
}>;

export type ThreadOwnershipLifecycle =
  | Readonly<{ state: "draft" }>
  | ThreadInitialization
  | Readonly<{
      canonicalThreadId: CanonicalThreadId;
      pendingNavigationIntent: ThreadNavigationIntent | null;
      state: "ready";
      // Hydrated remote threads have no locally acknowledged workspace snapshot.
      workspaceState: ThreadWorkspacePayload | null;
    }>;

export type ThreadOwnership = ThreadRouteOwner &
  Readonly<{
    lifecycle: ThreadOwnershipLifecycle;
    localThreadId: string;
  }>;

export function sameThreadOwner(
  left: ThreadRouteOwner,
  right: ThreadRouteOwner,
) {
  return left.apiUrl === right.apiUrl && left.projectId === right.projectId;
}

export function claimThreadOwnership(
  localThreadId: string,
  owner: ThreadRouteOwner,
  canonicalId: CanonicalThreadId | null,
  current?: ThreadOwnership,
): ThreadOwnership {
  if (current?.lifecycle.state === "ready") {
    if (
      !sameThreadOwner(current, owner) ||
      (canonicalId !== null &&
        current.lifecycle.canonicalThreadId !== canonicalId)
    ) {
      throw new Error("Canonical chat thread ownership cannot be changed.");
    }
    return current;
  }
  if (
    current?.lifecycle.state === "initializing" &&
    !sameThreadOwner(current, owner)
  ) {
    throw new Error("Initializing chat thread ownership cannot be changed.");
  }
  if (current?.lifecycle.state === "initializing" && canonicalId !== null) {
    throw new Error(
      "Initializing chat threads must complete through their candidate ID.",
    );
  }
  return {
    apiUrl: owner.apiUrl,
    lifecycle:
      canonicalId === null
        ? (current?.lifecycle ?? { state: "draft" })
        : {
            canonicalThreadId: canonicalId,
            pendingNavigationIntent: null,
            state: "ready",
            workspaceState: null,
          },
    localThreadId,
    projectId: owner.projectId,
  };
}

export function beginThreadInitialization(
  ownership: ThreadOwnership,
  candidateRemoteId: CanonicalThreadId,
  navigationIntent: ThreadNavigationIntent,
  title: string,
): ThreadOwnership {
  if (ownership.lifecycle.state === "ready") {
    throw new Error("Canonical chat threads cannot be initialized again.");
  }
  return {
    ...ownership,
    lifecycle: {
      candidateRemoteId:
        ownership.lifecycle.state === "initializing"
          ? ownership.lifecycle.candidateRemoteId
          : candidateRemoteId,
      navigationIntent:
        ownership.lifecycle.state === "initializing"
          ? ownership.lifecycle.navigationIntent
          : navigationIntent,
      state: "initializing",
      title,
    },
  };
}

export function completeThreadInitialization(
  ownership: ThreadOwnership,
  canonicalId: CanonicalThreadId,
  workspaceState: ThreadWorkspacePayload,
): ThreadOwnership {
  if (ownership.lifecycle.state !== "initializing") {
    throw new Error("Only an initializing chat thread can become ready.");
  }
  if (ownership.lifecycle.candidateRemoteId !== canonicalId) {
    throw new Error("Chat thread initialization returned an unexpected ID.");
  }
  return {
    ...ownership,
    lifecycle: {
      canonicalThreadId: canonicalId,
      pendingNavigationIntent: ownership.lifecycle.navigationIntent,
      state: "ready",
      workspaceState,
    },
  };
}

export function consumeThreadNavigationIntent(
  ownership: ThreadOwnership,
): ThreadOwnership {
  if (ownership.lifecycle.state !== "ready") {
    throw new Error("Only a ready chat thread can consume navigation.");
  }
  return {
    ...ownership,
    lifecycle: {
      ...ownership.lifecycle,
      pendingNavigationIntent: null,
    },
  };
}
