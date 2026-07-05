export type ChatRunScope = {
  apiUrl: string;
  projectId: string;
  threadId: string | null;
};

export type ThreadChatRunScope = ChatRunScope & { threadId: string };

export type ChatRunScopeRef = {
  current: ChatRunScope;
};

export type ChatRunId = string;

export type ChatRunStatus = "streaming" | "failed" | "completed" | "aborted";

export type ChatRunResultOwnership = {
  scope: ThreadChatRunScope;
  canApplyResult: () => boolean;
  dispose?: () => void;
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
  resultRetired: boolean;
};

export type ActiveThreadChatRun = {
  blocksSameThreadSubmit: boolean;
  controller: AbortController;
  error: Error | null;
  humanMessageId: string | null;
  id: ChatRunId;
  onFailureDismissed?: () => void;
  onRelease?: (reason: ChatRunReleaseReason) => void;
  onUserStop?: () => void;
  releaseState: ChatRunReleaseState;
  scope: ThreadChatRunScope;
  status: ChatRunStatus;
};

export type StartChatRunOptions = Pick<
  ActiveThreadChatRun,
  "onFailureDismissed" | "onRelease" | "onUserStop"
> & {
  blocksSameThreadSubmit?: boolean;
  humanMessageId?: string | null;
};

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

export function chatRunScopeKey(scope: ThreadChatRunScope): string {
  return `${scope.apiUrl}\u0000${scope.projectId}\u0000${scope.threadId}`;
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
