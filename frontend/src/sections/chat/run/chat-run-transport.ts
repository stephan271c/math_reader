export type ChatRunScope = Readonly<{
  apiUrl: string;
  projectId: string;
  threadId: string | null;
}>;

export type ThreadChatRunScope = ChatRunScope & { threadId: string };

export type ChatRunHandle = Readonly<{
  canApplyResult: () => boolean;
  scope: ThreadChatRunScope;
  signal: AbortSignal;
}>;

export type StartChatRunOptions = Readonly<{
  onUserStop?: () => void;
}>;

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
