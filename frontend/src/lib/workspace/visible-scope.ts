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
