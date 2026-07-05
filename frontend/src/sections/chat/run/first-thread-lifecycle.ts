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
  nextRequestId: number;
  owners: FirstThreadOwnerState[];
};

export type FirstThreadLifecycle = {
  readonly [firstThreadLifecycleBrand]: true;
};

const firstThreadOwnerRequestIds = new WeakMap<FirstThreadOwner, string>();

export function createFirstThreadLifecycle(): FirstThreadLifecycle {
  return toLifecycle({
    nextRequestId: 0,
    owners: [],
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
  const nextOwner: FirstThreadOwnerState = {
    createController,
    draftScope,
    owner,
    phase: "creating",
    requestId,
    submittedText,
  };
  return {
    lifecycle: toLifecycle({
      nextRequestId: currentLifecycle.nextRequestId + 1,
      owners: [...currentLifecycle.owners, nextOwner],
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
  const owners = lifecycleState(lifecycle).owners;
  for (let index = owners.length - 1; index >= 0; index -= 1) {
    if (owners[index].phase !== "released") {
      return owners[index].owner;
    }
  }
  return null;
}

export function currentFirstThreadOwnerForRequest(
  lifecycle: FirstThreadLifecycle,
  requestId: string,
): FirstThreadOwner | null {
  return (
    lifecycleState(lifecycle).owners.find(
      (ownerState) =>
        ownerState.requestId === requestId && ownerState.phase !== "released",
    )?.owner ?? null
  );
}

export function firstThreadOwnerHasActiveRequest(
  lifecycle: FirstThreadLifecycle,
  owner: FirstThreadOwner,
): boolean {
  const current = findFirstThreadOwner(lifecycle, owner);
  return current !== null && current.phase !== "released";
}

export function firstThreadOwnerSubmittedText(
  lifecycle: FirstThreadLifecycle,
  owner: FirstThreadOwner,
): string | null {
  const current = findFirstThreadOwner(lifecycle, owner);
  return current && current.phase !== "released" ? current.submittedText : null;
}

export function firstThreadOwnerRun(
  lifecycle: FirstThreadLifecycle,
  owner: FirstThreadOwner,
): ActiveThreadChatRun | null {
  const current = findFirstThreadOwner(lifecycle, owner);
  return current && current.phase === "promoted" ? current.run : null;
}

export function firstThreadRunForScope(
  lifecycle: FirstThreadLifecycle,
  scope: ChatRunScope,
): { owner: FirstThreadOwner; run: ActiveThreadChatRun } | null {
  const owners = lifecycleState(lifecycle).owners;
  for (let index = owners.length - 1; index >= 0; index -= 1) {
    const current = owners[index];
    if (
      current.phase === "promoted" &&
      current.run !== null &&
      sameChatRunScope(current.threadScope, scope)
    ) {
      return {
        owner: current.owner,
        run: current.run,
      };
    }
  }
  return null;
}

export function firstThreadCreationCanContinue(
  lifecycle: FirstThreadLifecycle,
  owner: FirstThreadOwner,
  _visibleScope?: ChatRunScope,
): boolean {
  const current = findFirstThreadOwner(lifecycle, owner);
  return (
    current !== null &&
    current.phase === "creating" &&
    !current.createController.signal.aborted
  );
}

export function firstThreadDraftCanBePublished(
  lifecycle: FirstThreadLifecycle,
  owner: FirstThreadOwner,
  visibleScope: ChatRunScope,
): boolean {
  const current = findFirstThreadOwner(lifecycle, owner);
  return (
    current !== null &&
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
  const current = findFirstThreadOwner(lifecycle, owner);
  if (!current || current.phase !== "creating") {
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
      owners: replaceFirstThreadOwner(
        lifecycleState(lifecycle).owners,
        owner,
        promotedOwner,
      ),
    }),
    owner: promotedOwner.owner,
  };
}

export function releaseFirstThreadRun(
  lifecycle: FirstThreadLifecycle,
  owner: FirstThreadOwner,
  reason: ChatRunReleaseReason,
): FirstThreadLifecycle {
  const current = findFirstThreadOwner(lifecycle, owner);
  if (!current || current.phase !== "promoted") {
    return lifecycle;
  }

  const keepAnchor = reason === "finish" || reason === "failure";
  const nextOwner = {
    ...current,
    anchorScope: keepAnchor ? current.anchorScope : null,
    run: null,
  };
  return toLifecycle({
    ...lifecycleState(lifecycle),
    owners: replaceFirstThreadOwner(
      lifecycleState(lifecycle).owners,
      owner,
      nextOwner,
    ),
  });
}

export function failFirstThreadRun(
  lifecycle: FirstThreadLifecycle,
  owner: FirstThreadOwner,
  error: Error,
): FirstThreadLifecycle {
  const current = findFirstThreadOwner(lifecycle, owner);
  if (!current || current.phase !== "promoted" || current.run === null) {
    return lifecycle;
  }

  const failedRun: ActiveThreadChatRun = {
    ...current.run,
    error,
    releaseState: {
      ...current.run.releaseState,
      released: true,
    },
  };
  return toLifecycle({
    ...lifecycleState(lifecycle),
    owners: replaceFirstThreadOwner(lifecycleState(lifecycle).owners, owner, {
      ...current,
      run: failedRun,
    }),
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
  const current = findFirstThreadOwner(lifecycle, owner);
  if (!current) {
    return { controllerToAbort: null, lifecycle, released: false };
  }

  const anchorScope =
    !retireAnchor && current.phase !== "creating" ? current.anchorScope : null;
  const anchorRetired =
    retireAnchor &&
    current.phase !== "creating" &&
    current.anchorScope !== null;

  const releasedOwner: FirstThreadOwnerState = {
    anchorScope,
    draftScope: current.draftScope,
    owner: current.owner,
    phase: "released",
    requestId: current.requestId,
    threadScope: current.phase === "creating" ? null : current.threadScope,
  };

  return {
    controllerToAbort:
      current.phase === "creating" ? current.createController : null,
    lifecycle: toLifecycle({
      ...lifecycleState(lifecycle),
      owners: replaceFirstThreadOwner(
        lifecycleState(lifecycle).owners,
        owner,
        releasedOwner,
      ),
    }),
    released: current.phase !== "released" || anchorRetired,
  };
}

export function retireFirstThreadAnchor(
  lifecycle: FirstThreadLifecycle,
  owner: FirstThreadOwner,
): FirstThreadLifecycle {
  const current = findFirstThreadOwner(lifecycle, owner);
  if (!current) {
    return lifecycle;
  }
  if (current.phase === "creating" || current.anchorScope === null) {
    return lifecycle;
  }
  const nextOwner = {
    ...current,
    anchorScope: null,
  };
  return toLifecycle({
    ...lifecycleState(lifecycle),
    owners: replaceFirstThreadOwner(
      lifecycleState(lifecycle).owners,
      owner,
      nextOwner,
    ),
  });
}

export function activeFirstThreadAnchor(
  lifecycle: FirstThreadLifecycle,
): { owner: FirstThreadOwner; scope: ThreadChatRunScope } | null {
  const owners = lifecycleState(lifecycle).owners;
  for (let index = owners.length - 1; index >= 0; index -= 1) {
    const current = owners[index];
    if (current.phase !== "creating" && current.anchorScope !== null) {
      return {
        owner: current.owner,
        scope: current.anchorScope,
      };
    }
  }
  return null;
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
  const current = findFirstThreadOwner(lifecycle, owner);
  return (
    current !== null &&
    current.phase !== "creating" &&
    current.anchorScope !== null &&
    sameChatRunScope(current.anchorScope, scope)
  );
}

function firstThreadOwnersMatch(
  current: FirstThreadOwnerState,
  owner: FirstThreadOwner,
): current is FirstThreadOwnerState {
  return current.owner === owner;
}

function findFirstThreadOwner(
  lifecycle: FirstThreadLifecycle,
  owner: FirstThreadOwner,
): FirstThreadOwnerState | null {
  return (
    lifecycleState(lifecycle).owners.find((current) =>
      firstThreadOwnersMatch(current, owner),
    ) ?? null
  );
}

function replaceFirstThreadOwner(
  owners: FirstThreadOwnerState[],
  owner: FirstThreadOwner,
  nextOwner: FirstThreadOwnerState,
): FirstThreadOwnerState[] {
  return owners.map((current) =>
    firstThreadOwnersMatch(current, owner) ? nextOwner : current,
  );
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
