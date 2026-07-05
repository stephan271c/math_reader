import type { ThreadChatRunScope } from "@/sections/chat/run/chat-run-lifecycle";

// Compatibility publisher for legacy tests. Production retirement flows call
// ChatRunRegistry commands directly.
export type ChatRunRetirementEvent =
  | {
      apiUrl: string;
      projectId: string;
      threadId: string;
      type: "thread";
    }
  | {
      apiUrl: string;
      projectId: string;
      type: "project";
    };

type ChatRunRetirementListener = (event: ChatRunRetirementEvent) => void;

const listeners = new Set<ChatRunRetirementListener>();

export function subscribeChatRunRetirement(
  listener: ChatRunRetirementListener,
): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

function publishChatRunRetirement(event: ChatRunRetirementEvent): void {
  for (const listener of listeners) {
    listener(event);
  }
}

export function retireChatRunsForThread(scope: ThreadChatRunScope): void {
  publishChatRunRetirement({
    apiUrl: scope.apiUrl,
    projectId: scope.projectId,
    threadId: scope.threadId,
    type: "thread",
  });
}

export function retireChatRunsForProject(scope: {
  apiUrl: string;
  projectId: string;
}): void {
  publishChatRunRetirement({
    apiUrl: scope.apiUrl,
    projectId: scope.projectId,
    type: "project",
  });
}
