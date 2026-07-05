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

export type ChatRunLifecycle =
  | "streaming"
  | "failed"
  | "completed"
  | "aborted"
  | "retired";

export type ChatRunResultOwnership = {
  scope: ThreadChatRunScope;
  canApplyResult: () => boolean;
  dispose?: () => void;
};

export type ChatRunStreamOwnership = ChatRunResultOwnership & {
  signal: AbortSignal;
};

export type ChatRunReleaseReason =
  | "abort"
  | "failure"
  | "finish"
  | "scope-cleanup"
  | "supersede"
  | "user-stop";

export type ChatRunAdmission = Readonly<{
  assistantMessageId?: string;
  humanMessageId?: string;
  runId: ChatRunId;
  scope: ThreadChatRunScope;
}>;

export type VisibleChatRunState = Readonly<{
  assistantMessageId?: string;
  blocksSameThreadSubmit: boolean;
  error: Error | null;
  humanMessageId?: string;
  lifecycle: ChatRunLifecycle;
  runId: ChatRunId;
  scope: ThreadChatRunScope;
}>;

export type ChatRunRetirement = Readonly<
  Omit<VisibleChatRunState, "blocksSameThreadSubmit" | "error"> & {
    lifecycle: "retired";
  }
>;

export type StartChatRunOptions = {
  assistantMessageId?: string | null;
  blocksSameThreadSubmit?: boolean;
  humanMessageId?: string | null;
  onFailureDismissed?: () => void;
  onRelease?: (reason: ChatRunReleaseReason) => void;
  onUserStop?: () => void;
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
