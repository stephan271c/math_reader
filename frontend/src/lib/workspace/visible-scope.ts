import { v4 as uuidv4 } from "uuid";

export type VisibleWorkspaceScope = Readonly<{
  apiUrl: string;
  projectId: string;
  threadId: string | null;
}>;

type ExistingThreadWorkspaceScope = Readonly<
  Omit<VisibleWorkspaceScope, "threadId"> & { threadId: string }
>;

type NewThreadSourceScope = Readonly<
  Omit<VisibleWorkspaceScope, "threadId"> & { threadId: null }
>;

export type ChatSubmissionTarget =
  | Readonly<{
      kind: "existing-thread";
      scope: ExistingThreadWorkspaceScope;
    }>
  | Readonly<{
      kind: "new-thread";
      newThreadId: string;
      sourceScope: NewThreadSourceScope;
    }>;

export function createChatSubmissionTarget(
  scope: VisibleWorkspaceScope,
): ChatSubmissionTarget {
  if (scope.threadId === null) {
    return {
      kind: "new-thread",
      newThreadId: uuidv4(),
      sourceScope: { ...scope, threadId: null },
    };
  }
  return {
    kind: "existing-thread",
    scope: { ...scope, threadId: scope.threadId },
  };
}

export function chatSubmissionSourceScope(
  target: ChatSubmissionTarget,
): VisibleWorkspaceScope {
  switch (target.kind) {
    case "existing-thread":
      return target.scope;
    case "new-thread":
      return target.sourceScope;
  }
}

export function chatSubmissionCommandScope(
  target: ChatSubmissionTarget,
): ExistingThreadWorkspaceScope {
  switch (target.kind) {
    case "existing-thread":
      return target.scope;
    case "new-thread":
      return { ...target.sourceScope, threadId: target.newThreadId };
  }
}

export function sameVisibleWorkspaceScope(
  left: VisibleWorkspaceScope,
  right: VisibleWorkspaceScope,
): boolean {
  return (
    left.apiUrl === right.apiUrl &&
    left.projectId === right.projectId &&
    left.threadId === right.threadId
  );
}

export function visibleWorkspaceScopeBelongsToCommand(
  current: VisibleWorkspaceScope,
  source: VisibleWorkspaceScope,
  createdThreadId: string | null,
): boolean {
  return (
    current.apiUrl === source.apiUrl &&
    current.projectId === source.projectId &&
    (current.threadId === source.threadId ||
      (createdThreadId !== null && current.threadId === createdThreadId))
  );
}
