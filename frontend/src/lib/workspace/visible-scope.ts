export type VisibleWorkspaceScope = Readonly<{
  projectId: string;
  threadId: string | null;
}>;

export function sameVisibleWorkspaceScope(
  left: VisibleWorkspaceScope,
  right: VisibleWorkspaceScope,
): boolean {
  return left.projectId === right.projectId && left.threadId === right.threadId;
}
