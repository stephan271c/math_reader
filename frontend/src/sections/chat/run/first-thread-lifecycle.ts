import {
  sameChatRunScope,
  type ActiveThreadChatRun,
  type ChatRunResultOwnership,
  type ChatRunScope,
  type ThreadChatRunScope,
  type ChatRunReleaseReason,
} from "@/sections/chat/run/chat-run-lifecycle";

export type NoThreadChatRunScope = ChatRunScope & { threadId: null };

declare const firstThreadOwnerBrand: unique symbol;
declare const firstThreadLifecycleBrand: unique symbol;

export type FirstThreadOwner = {
  readonly [firstThreadOwnerBrand]: true;
};

type CreatingFirstThreadOwner = {
  createController: AbortController;
  draftScope: NoThreadChatRunScope;
  owner: FirstThreadOwner;
  phase: "creating";
  requestId: string;
  submittedText: string;
};

type PromotedFirstThreadOwner = {
  anchorScope: ThreadChatRunScope | null;
  draftScope: NoThreadChatRunScope;
  owner: FirstThreadOwner;
  phase: "promoted";
  requestId: string;
  run: ActiveThreadChatRun | null;
  submittedText: string;
  threadScope: ThreadChatRunScope;
};

type ReleasedFirstThreadOwner = {
  anchorScope: ThreadChatRunScope | null;
  draftScope: NoThreadChatRunScope;
  owner: FirstThreadOwner;
  phase: "released";
  requestId: string;
  threadScope: ThreadChatRunScope | null;
};

type FirstThreadOwnerState =
  | CreatingFirstThreadOwner
  | PromotedFirstThreadOwner
  | ReleasedFirstThreadOwner;

type FirstThreadLifecycleState = {
  current: FirstThreadOwnerState | null;
  nextRequestId: number;
};

export type FirstThreadLifecycle = {
  readonly [firstThreadLifecycleBrand]: true;
};

const firstThreadOwnerRequestIds = new WeakMap<FirstThreadOwner, string>();

export function createFirstThreadLifecycle(): FirstThreadLifecycle {
  return toLifecycle({
    current: null,
    nextRequestId: 0,
  });
}

export function startFirstThreadOwner(
  lifecycle: FirstThreadLifecycle,
  {
    createController,
    draftScope,
    submittedText,
  }: {
    createController: AbortController;
    draftScope: NoThreadChatRunScope;
    submittedText: string;
  },
): { lifecycle: FirstThreadLifecycle; owner: FirstThreadOwner } {
  const currentLifecycle = lifecycleState(lifecycle);
  const requestId = String(currentLifecycle.nextRequestId + 1);
  const owner = createOwnerToken(requestId);
  const current: FirstThreadOwnerState = {
    createController,
    draftScope,
    owner,
    phase: "creating",
    requestId,
    submittedText,
  };
  return {
    lifecycle: toLifecycle({
      current,
      nextRequestId: currentLifecycle.nextRequestId + 1,
    }),
    owner,
  };
}

export function firstThreadOwnerRequestId(owner: FirstThreadOwner): string {
  const requestId = firstThreadOwnerRequestIds.get(owner);
  if (!requestId) {
    throw new Error("Unknown first-thread owner");
  }
  return requestId;
}

export function currentFirstThreadOwner(
  lifecycle: FirstThreadLifecycle,
): FirstThreadOwner | null {
  return lifecycleState(lifecycle).current?.owner ?? null;
}

export function currentFirstThreadOwnerForRequest(
  lifecycle: FirstThreadLifecycle,
  requestId: string,
): FirstThreadOwner | null {
  const current = lifecycleState(lifecycle).current;
  return current?.requestId === requestId ? current.owner : null;
}

export function firstThreadOwnerHasActiveRequest(
  lifecycle: FirstThreadLifecycle,
  owner: FirstThreadOwner,
): boolean {
  const current = lifecycleState(lifecycle).current;
  return firstThreadOwnersMatch(current, owner) && current.phase !== "released";
}

export function firstThreadOwnerSubmittedText(
  lifecycle: FirstThreadLifecycle,
  owner: FirstThreadOwner,
): string | null {
  const current = lifecycleState(lifecycle).current;
  return firstThreadOwnersMatch(current, owner) && current.phase !== "released"
    ? current.submittedText
    : null;
}

export function firstThreadOwnerRun(
  lifecycle: FirstThreadLifecycle,
  owner: FirstThreadOwner,
): ActiveThreadChatRun | null {
  const current = lifecycleState(lifecycle).current;
  return firstThreadOwnersMatch(current, owner) && current.phase === "promoted"
    ? current.run
    : null;
}

export function firstThreadCreationCanContinue(
  lifecycle: FirstThreadLifecycle,
  owner: FirstThreadOwner,
  visibleScope: ChatRunScope,
): boolean {
  const current = lifecycleState(lifecycle).current;
  return (
    firstThreadOwnersMatch(current, owner) &&
    current.phase === "creating" &&
    !current.createController.signal.aborted &&
    sameChatRunScope(visibleScope, current.draftScope)
  );
}

export function firstThreadDraftCanBePublished(
  lifecycle: FirstThreadLifecycle,
  owner: FirstThreadOwner,
  visibleScope: ChatRunScope,
): boolean {
  const current = lifecycleState(lifecycle).current;
  return (
    firstThreadOwnersMatch(current, owner) &&
    current.phase !== "released" &&
    sameChatRunScope(visibleScope, current.draftScope)
  );
}

export function promoteFirstThreadOwner(
  lifecycle: FirstThreadLifecycle,
  owner: FirstThreadOwner,
  {
    run,
    threadScope,
  }: {
    run: ActiveThreadChatRun;
    threadScope: ThreadChatRunScope;
  },
): { lifecycle: FirstThreadLifecycle; owner: FirstThreadOwner | null } {
  const current = lifecycleState(lifecycle).current;
  if (!firstThreadOwnersMatch(current, owner) || current.phase !== "creating") {
    return { lifecycle, owner: null };
  }

  const promotedOwner: FirstThreadOwnerState = {
    anchorScope: threadScope,
    draftScope: current.draftScope,
    owner: current.owner,
    phase: "promoted",
    requestId: current.requestId,
    run,
    submittedText: current.submittedText,
    threadScope,
  };
  return {
    lifecycle: toLifecycle({
      ...lifecycleState(lifecycle),
      current: promotedOwner,
    }),
    owner: promotedOwner.owner,
  };
}

export function releaseFirstThreadRun(
  lifecycle: FirstThreadLifecycle,
  owner: FirstThreadOwner,
  reason: ChatRunReleaseReason,
): FirstThreadLifecycle {
  const current = lifecycleState(lifecycle).current;
  if (!firstThreadOwnersMatch(current, owner) || current.phase !== "promoted") {
    return lifecycle;
  }

  const keepAnchor = reason === "finish" || reason === "failure";
  return toLifecycle({
    ...lifecycleState(lifecycle),
    current: {
      ...current,
      anchorScope: keepAnchor ? current.anchorScope : null,
      run: null,
    },
  });
}

export function releaseFirstThreadOwner(
  lifecycle: FirstThreadLifecycle,
  owner: FirstThreadOwner,
  { retireAnchor }: { retireAnchor: boolean },
): {
  controllerToAbort: AbortController | null;
  lifecycle: FirstThreadLifecycle;
  released: boolean;
} {
  const current = lifecycleState(lifecycle).current;
  if (!firstThreadOwnersMatch(current, owner)) {
    return { controllerToAbort: null, lifecycle, released: false };
  }

  const anchorScope =
    !retireAnchor && current.phase !== "creating" ? current.anchorScope : null;
  const anchorRetired =
    retireAnchor && current.phase !== "creating" && current.anchorScope !== null;

  return {
    controllerToAbort:
      current.phase === "creating" ? current.createController : null,
    lifecycle: toLifecycle({
      ...lifecycleState(lifecycle),
      current: {
        anchorScope,
        draftScope: current.draftScope,
        owner: current.owner,
        phase: "released",
        requestId: current.requestId,
        threadScope: current.phase === "creating" ? null : current.threadScope,
      },
    }),
    released: current.phase !== "released" || anchorRetired,
  };
}

export function retireFirstThreadAnchor(
  lifecycle: FirstThreadLifecycle,
  owner: FirstThreadOwner,
): FirstThreadLifecycle {
  const current = lifecycleState(lifecycle).current;
  if (!firstThreadOwnersMatch(current, owner)) {
    return lifecycle;
  }
  if (current.phase === "creating" || current.anchorScope === null) {
    return lifecycle;
  }
  return toLifecycle({
    ...lifecycleState(lifecycle),
    current: {
      ...current,
      anchorScope: null,
    },
  });
}

export function activeFirstThreadAnchor(
  lifecycle: FirstThreadLifecycle,
): { owner: FirstThreadOwner; scope: ThreadChatRunScope } | null {
  const current = lifecycleState(lifecycle).current;
  if (
    !current ||
    current.phase === "creating" ||
    current.anchorScope === null
  ) {
    return null;
  }
  return {
    owner: current.owner,
    scope: current.anchorScope,
  };
}

export function createFirstThreadAnchorOwnership(
  lifecycleRef: { current: FirstThreadLifecycle },
  owner: FirstThreadOwner,
  scope: ThreadChatRunScope,
): ChatRunResultOwnership {
  return {
    canApplyResult: () =>
      firstThreadAnchorCanApply(lifecycleRef.current, owner, scope),
    scope,
  };
}

export function firstThreadAnchorCanApply(
  lifecycle: FirstThreadLifecycle,
  owner: FirstThreadOwner,
  scope: ThreadChatRunScope,
): boolean {
  const current = lifecycleState(lifecycle).current;
  return (
    firstThreadOwnersMatch(current, owner) &&
    current.phase !== "creating" &&
    current.anchorScope !== null &&
    sameChatRunScope(current.anchorScope, scope)
  );
}

function firstThreadOwnersMatch(
  current: FirstThreadOwnerState | null,
  owner: FirstThreadOwner,
): current is FirstThreadOwnerState {
  return current?.owner === owner;
}

function createOwnerToken(requestId: string): FirstThreadOwner {
  const owner = {} as FirstThreadOwner;
  firstThreadOwnerRequestIds.set(owner, requestId);
  return owner;
}

function lifecycleState(
  lifecycle: FirstThreadLifecycle,
): FirstThreadLifecycleState {
  return lifecycle as unknown as FirstThreadLifecycleState;
}

function toLifecycle(
  lifecycle: FirstThreadLifecycleState,
): FirstThreadLifecycle {
  return lifecycle as unknown as FirstThreadLifecycle;
}
