export type VisibleWorkspaceScope = Readonly<{
  apiUrl: string;
  projectId: string;
  threadId: string | null;
}>;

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
