import type { QueryClient } from "@tanstack/react-query";

import { createProjectChatThreadForApi } from "@/lib/chat-api";
import type { ChatThread, Message } from "@/lib/chat-types";
import { setThreadMessages } from "@/lib/chat-message-cache";
import { upsertProjectThread } from "@/lib/thread-list-cache";

export async function createFirstChatThread({
  apiUrl,
  isCurrentScope,
  pendingMessages,
  projectId,
  queryClient,
  signal,
  title,
}: {
  apiUrl: string;
  isCurrentScope: () => boolean;
  pendingMessages: Message[];
  projectId: string;
  queryClient: QueryClient;
  signal: AbortSignal;
  title: string;
}): Promise<ChatThread | null> {
  const thread = await createProjectChatThreadForApi(
    apiUrl,
    projectId,
    title,
    signal,
  );
  if (!isCurrentScope()) {
    return null;
  }
  upsertProjectThread(queryClient, { apiUrl, projectId }, thread);
  setThreadMessages(queryClient, apiUrl, thread.id, pendingMessages);
  return thread;
}
