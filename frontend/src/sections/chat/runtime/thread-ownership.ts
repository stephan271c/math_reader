import {
  cloneThreadWorkspacePayload,
  type ThreadWorkspacePayload,
} from "@/lib/workspace/thread-state";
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
  creationToken: string;
  navigationIntent: ThreadNavigationIntent;
  state: "initializing";
  title: string;
  workspaceState: ThreadWorkspacePayload | null;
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

type ThreadOwnershipDirectoryOptions = Readonly<{
  onCanonicalLookup?: () => void;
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
      "Initializing chat threads must complete through the creation transition.",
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
  creationToken: string,
  navigationIntent: ThreadNavigationIntent,
  title: string,
): ThreadOwnership {
  if (ownership.lifecycle.state === "ready") {
    throw new Error("Canonical chat threads cannot be initialized again.");
  }
  return {
    ...ownership,
    lifecycle: {
      creationToken:
        ownership.lifecycle.state === "initializing"
          ? ownership.lifecycle.creationToken
          : creationToken,
      navigationIntent:
        ownership.lifecycle.state === "initializing"
          ? ownership.lifecycle.navigationIntent
          : navigationIntent,
      state: "initializing",
      title:
        ownership.lifecycle.state === "initializing"
          ? ownership.lifecycle.title
          : title,
      workspaceState:
        ownership.lifecycle.state === "initializing"
          ? ownership.lifecycle.workspaceState
          : null,
    },
  };
}

export function captureThreadInitializationWorkspace(
  ownership: ThreadOwnership,
  workspaceState: ThreadWorkspacePayload,
): ThreadOwnership {
  if (ownership.lifecycle.state !== "initializing") {
    throw new Error("Only an initializing chat thread can capture workspace.");
  }
  if (ownership.lifecycle.workspaceState !== null) return ownership;
  return {
    ...ownership,
    lifecycle: {
      ...ownership.lifecycle,
      workspaceState: cloneThreadWorkspacePayload(workspaceState),
    },
  };
}

export function completeThreadInitialization(
  ownership: ThreadOwnership,
  canonicalId: CanonicalThreadId,
): ThreadOwnership {
  if (ownership.lifecycle.state !== "initializing") {
    throw new Error("Only an initializing chat thread can become ready.");
  }
  if (ownership.lifecycle.workspaceState === null) {
    throw new Error("Chat thread initialization has no captured workspace.");
  }
  return {
    ...ownership,
    lifecycle: {
      canonicalThreadId: canonicalId,
      pendingNavigationIntent: ownership.lifecycle.navigationIntent,
      state: "ready",
      workspaceState: ownership.lifecycle.workspaceState,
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

export class ThreadOwnershipDirectory {
  readonly #byLocalThreadId = new Map<string, ThreadOwnership>();
  readonly #byCanonicalThreadId = new Map<
    string,
    Map<string, Map<CanonicalThreadId, ThreadOwnership>>
  >();
  readonly #onCanonicalLookup: (() => void) | undefined;

  constructor(options: ThreadOwnershipDirectoryOptions = {}) {
    this.#onCanonicalLookup = options.onCanonicalLookup;
  }

  get size(): number {
    return this.#byLocalThreadId.size;
  }

  get(localThreadId: string): ThreadOwnership | undefined {
    return this.#byLocalThreadId.get(localThreadId);
  }

  getCanonical(
    owner: ThreadRouteOwner,
    canonicalId: CanonicalThreadId,
  ): ThreadOwnership | null {
    this.#onCanonicalLookup?.();
    return (
      this.#byCanonicalThreadId
        .get(owner.apiUrl)
        ?.get(owner.projectId)
        ?.get(canonicalId) ?? null
    );
  }

  findCanonical(canonicalId: CanonicalThreadId): ThreadOwnership | null {
    let match: ThreadOwnership | null = null;
    for (const ownership of this.#byLocalThreadId.values()) {
      if (
        ownership.lifecycle.state !== "ready" ||
        ownership.lifecycle.canonicalThreadId !== canonicalId
      ) {
        continue;
      }
      if (match) return null;
      match = ownership;
    }
    return match;
  }

  claim(
    localThreadId: string,
    owner: ThreadRouteOwner,
    canonicalId: CanonicalThreadId | null,
  ): ThreadOwnership {
    const localOwnership = this.get(localThreadId);
    const canonicalOwnership = canonicalId
      ? this.getCanonical(owner, canonicalId)
      : null;
    if (
      localOwnership &&
      canonicalOwnership &&
      localOwnership !== canonicalOwnership
    ) {
      throw new Error(
        "Canonical chat thread already has an incompatible local owner.",
      );
    }
    if (!localOwnership && canonicalOwnership) {
      if (localThreadId === canonicalId) {
        return canonicalOwnership;
      }
      throw new Error(
        "Canonical chat thread already has an incompatible local owner.",
      );
    }

    const ownership = claimThreadOwnership(
      localThreadId,
      owner,
      canonicalId,
      localOwnership,
    );
    if (ownership === localOwnership) return ownership;
    this.set(ownership);
    return ownership;
  }

  set(ownership: ThreadOwnership): this;
  set(localThreadId: string, ownership: ThreadOwnership): this;
  set(
    localThreadIdOrOwnership: string | ThreadOwnership,
    providedOwnership?: ThreadOwnership,
  ): this {
    const ownership =
      typeof localThreadIdOrOwnership === "string"
        ? providedOwnership
        : localThreadIdOrOwnership;
    if (!ownership) {
      throw new Error("Thread ownership is required.");
    }
    if (
      typeof localThreadIdOrOwnership === "string" &&
      localThreadIdOrOwnership !== ownership.localThreadId
    ) {
      throw new Error(
        "Thread ownership local identity does not match its key.",
      );
    }
    const current = this.#byLocalThreadId.get(ownership.localThreadId);
    if (
      current?.lifecycle.state === "ready" &&
      (!sameThreadOwner(current, ownership) ||
        ownership.lifecycle.state !== "ready" ||
        current.lifecycle.canonicalThreadId !==
          ownership.lifecycle.canonicalThreadId)
    ) {
      throw new Error("Canonical chat thread ownership cannot be changed.");
    }
    const nextCanonicalOwner =
      ownership.lifecycle.state === "ready"
        ? this.getCanonical(ownership, ownership.lifecycle.canonicalThreadId)
        : null;
    if (
      nextCanonicalOwner &&
      nextCanonicalOwner.localThreadId !== ownership.localThreadId
    ) {
      throw new Error(
        "Canonical chat thread already has an incompatible local owner.",
      );
    }

    if (current?.lifecycle.state === "ready") {
      this.#deleteCanonicalIndex(current);
    }
    this.#byLocalThreadId.set(ownership.localThreadId, ownership);
    if (ownership.lifecycle.state === "ready") {
      this.#canonicalProjectIndex(ownership, true).set(
        ownership.lifecycle.canonicalThreadId,
        ownership,
      );
    }
    return this;
  }

  delete(localThreadId: string): boolean {
    const ownership = this.#byLocalThreadId.get(localThreadId);
    if (!ownership) return false;
    if (ownership.lifecycle.state === "ready") {
      this.#deleteCanonicalIndex(ownership);
    }
    return this.#byLocalThreadId.delete(localThreadId);
  }

  clear(): void {
    this.#byLocalThreadId.clear();
    this.#byCanonicalThreadId.clear();
  }

  #canonicalProjectIndex(
    owner: ThreadRouteOwner,
    create: true,
  ): Map<CanonicalThreadId, ThreadOwnership>;
  #canonicalProjectIndex(
    owner: ThreadRouteOwner,
    create: false,
  ): Map<CanonicalThreadId, ThreadOwnership> | undefined;
  #canonicalProjectIndex(
    owner: ThreadRouteOwner,
    create: boolean,
  ): Map<CanonicalThreadId, ThreadOwnership> | undefined {
    let projects = this.#byCanonicalThreadId.get(owner.apiUrl);
    if (!projects && create) {
      projects = new Map();
      this.#byCanonicalThreadId.set(owner.apiUrl, projects);
    }
    let threads = projects?.get(owner.projectId);
    if (!threads && create) {
      threads = new Map();
      projects?.set(owner.projectId, threads);
    }
    return threads;
  }

  #deleteCanonicalIndex(ownership: ThreadOwnership): void {
    if (ownership.lifecycle.state !== "ready") return;
    const projects = this.#byCanonicalThreadId.get(ownership.apiUrl);
    const threads = this.#canonicalProjectIndex(ownership, false);
    if (threads?.get(ownership.lifecycle.canonicalThreadId) === ownership) {
      threads.delete(ownership.lifecycle.canonicalThreadId);
    }
    if (threads?.size === 0) {
      projects?.delete(ownership.projectId);
    }
    if (projects?.size === 0) {
      this.#byCanonicalThreadId.delete(ownership.apiUrl);
    }
  }
}
