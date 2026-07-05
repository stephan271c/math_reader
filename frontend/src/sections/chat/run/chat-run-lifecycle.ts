export type ChatRunScope = {
  apiUrl: string;
  projectId: string;
  threadId: string | null;
};

export type ThreadChatRunScope = ChatRunScope & { threadId: string };

export type ChatRunScopeRef = {
  current: ChatRunScope;
};

export type ChatRunResultOwnership = {
  scope: ThreadChatRunScope;
  canApplyResult: () => boolean;
};

export type ChatRunStreamOwnership = ChatRunResultOwnership & {
  signal: AbortSignal;
};

export type ActiveChatRunStreamOwnership = ChatRunStreamOwnership & {
  run: ActiveThreadChatRun;
};

export type ChatRunReleaseReason =
  | "abort"
  | "failure"
  | "finish"
  | "scope-cleanup"
  | "supersede"
  | "user-stop";

type ChatRunReleaseState = {
  failureDismissed: boolean;
  released: boolean;
};

export type ActiveThreadChatRun = {
  scope: ThreadChatRunScope;
  controller: AbortController;
  error: Error | null;
  onFailureDismissed?: () => void;
  onRelease?: (reason: ChatRunReleaseReason) => void;
  onUserStop?: () => void;
  releaseState: ChatRunReleaseState;
};

export type StartChatRunOptions = Pick<
  ActiveThreadChatRun,
  "onFailureDismissed" | "onRelease" | "onUserStop"
>;

export type AbortChatRunOptions = {
  userStop?: boolean;
};

export function sameChatRunScope(
  left: ChatRunScope,
  right: ChatRunScope,
): boolean {
  return (
    left.apiUrl === right.apiUrl &&
    left.projectId === right.projectId &&
    left.threadId === right.threadId
  );
}

export function createVisibleChatRunResultOwnership(
  scope: ThreadChatRunScope,
  visibleScopeRef: ChatRunScopeRef,
): ChatRunResultOwnership {
  return {
    canApplyResult: () => sameChatRunScope(visibleScopeRef.current, scope),
    scope,
  };
}
